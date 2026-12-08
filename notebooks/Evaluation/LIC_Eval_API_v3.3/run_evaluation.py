import sys, json, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import torch
import config
from dataset_loader import load_dataset
from model_registry import select_models
from lic_eval import evaluate_dataset
from lic_eval.adapters.student_b import StudentBAdapter
from lic_eval.adapters.jpeg import JPEGAdapter

WORK = Path(sys.argv[1])
REPO = WORK / 'student_b'
torch.set_num_threads(config.CPU_THREADS)
images_dir, images = load_dataset(WORK)
selected = select_models(WORK, REPO)
qualities = config.JPEG_QUALITIES if config.ENABLE_JPEG else []
if len(set(qualities)) != len(qualities) or any(type(q) is not int or not 1 <= q <= 95 for q in qualities):
    raise ValueError('JPEG qualities must be unique integers 1–95')
ca_qualities = config.COMPRESSAI_QUALITIES if config.ENABLE_COMPRESSAI else []
if len(set(ca_qualities)) != len(ca_qualities) or any(type(q) is not int or not 1 <= q <= 8 for q in ca_qualities):
    raise ValueError('CompressAI qualities must be unique integers 1–8')
ca_models = {}
if ca_qualities:
    from compressai.zoo import bmshj2018_hyperprior
    for q in ca_qualities:
        model = bmshj2018_hyperprior(quality=q, pretrained=True).eval()
        ca_models[q] = model
if not selected and not qualities and not ca_qualities:
    raise ValueError('No codecs selected')

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

# Hash input images, checkpoint bytes, source and settings to prevent stale reuse.
manifest = {
    'images': [{'name': p.name, 'sha256': sha(p)} for p in images],
    'checkpoints': [{'name': n, 'sha256': sha(p)} for n,p in selected],
    'jpeg_qualities': qualities,
    'compressai_qualities': ca_qualities,
    'compressai_weights': {str(q): hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for t in m.state_dict().values())).hexdigest() for q,m in ca_models.items()},
    'repeats': config.REPEATS, 'warmup': config.WARMUP,
    'cpu_threads': config.CPU_THREADS,
    'save_bitstreams': config.SAVE_BITSTREAMS,
    'save_reconstructed': config.SAVE_RECONSTRUCTED,
    'source': {str(p.relative_to(Path(__file__).parent)): sha(p) for p in sorted(Path(__file__).parent.rglob('*.py'))},
    'student_b_revision': subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
    'student_b_source': {str(p.relative_to(REPO)): sha(p) for p in sorted((REPO/'src').rglob('*.py'))},
    'environment': subprocess.check_output([sys.executable,'-c','import importlib.metadata as m; print(sorted((d.metadata["Name"],d.version) for d in m.distributions()))'],text=True).strip(),
}
# Config source hash is intentionally excluded: toggling resume/output path does not alter results.
manifest['source'].pop('config.py', None)
manifest['source'].pop('lic_eval/plots.py', None)
manifest['source'].pop('test_v3.py', None)
key = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:20]
name = config.DATASET_NAME if config.IMAGE_MODE == 'folder' else config.IMAGE_MODE
if not name or Path(name).name != name or name in ('.','..'):
    raise ValueError('Invalid dataset name')
root = Path(config.RESULTS_ROOT) / name
output = root / (key if config.RESUME_EVALUATION else key+'-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
output.mkdir(parents=True,exist_ok=True)
mp = output/'manifest.json'
if mp.exists() and json.loads(mp.read_text()) != manifest:
    raise ValueError('Manifest mismatch')
mp.write_text(json.dumps(manifest,indent=2))
(output/'dataset_location.json').write_text(json.dumps({'directory': str(images_dir.resolve())}))
(WORK/'last_results_v3.txt').write_text(str(output))
print('Results directory:', output, flush=True)
experiments = [(n, p, None) for n,p in selected] + [(f'jpeg-q{q}',None,q) for q in qualities] + [(f'compressai-q{q}',None,q) for q in ca_qualities]
for index,(name,checkpoint,quality) in enumerate(experiments,1):
    print(f'Experiment {index}/{len(experiments)}: {name}',flush=True)
    if name.startswith("compressai-"):
        from lic_eval.adapters.compressai import CompressAIAdapter
        adapter = CompressAIAdapter(ca_models[quality], name=name)
    else:
        adapter = StudentBAdapter(checkpoint,REPO) if checkpoint is not None else JPEGAdapter(quality)
    adapter.name = name
    if checkpoint is not None:
        print('Checkpoint:',checkpoint,'Settings:',adapter.settings,flush=True)
    evaluate_dataset(images,adapter,output/name,config.REPEATS,config.WARMUP,
                     resume=config.RESUME_EVALUATION,save_bitstreams=config.SAVE_BITSTREAMS,
                     save_reconstructed=config.SAVE_RECONSTRUCTED)
    del adapter
print('EVALUATION PASS:', output,flush=True)
