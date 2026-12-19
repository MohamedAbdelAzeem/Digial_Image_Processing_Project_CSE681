import argparse, sys, json, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import torch
from filelock import FileLock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from evaluation import config, evaluate_dataset
from evaluation.dataset_loader import load_dataset
from evaluation.model_registry import select_models
from evaluation.adapters.student_b import StudentBAdapter
from evaluation.adapters.jpeg import JPEGAdapter

parser = argparse.ArgumentParser(description='Evaluate checkpoints and JPEG on the same images.')
parser.add_argument('--image-mode', choices=['folder', 'kodak', 'custom', 'smoke'], default=config.IMAGE_MODE)
parser.add_argument('--image-dir', type=Path, default=Path(config.IMAGE_FOLDER))
parser.add_argument('--dataset-name', default=config.DATASET_NAME)
parser.add_argument('--max-images', type=int, default=config.MAX_IMAGES)
models = parser.add_mutually_exclusive_group()
models.add_argument('--checkpoint', type=Path, action='append', help='checkpoint path; may be repeated')
models.add_argument('--model-id', type=int, nargs='+', help='original model IDs 1-5')
models.add_argument('--models', choices=['ALL', 'RANDOM'])
parser.add_argument('--jpeg-quality', type=int, nargs='+', default=config.JPEG_QUALITIES)
parser.add_argument('--no-jpeg', action='store_true')
parser.add_argument('--compressai-quality', type=int, nargs='+', default=[], help='download pretrained models')
parser.add_argument('--repeats', type=int, default=config.REPEATS)
parser.add_argument('--warmup', type=int, default=config.WARMUP)
parser.add_argument('--cpu-threads', type=int, default=config.CPU_THREADS)
parser.add_argument('--output-root', type=Path, default=Path(config.RESULTS_ROOT))
parser.add_argument('--no-resume', action='store_true')
parser.add_argument('--no-bitstreams', action='store_true')
parser.add_argument('--no-reconstructions', action='store_true')
parser.add_argument('--plot', action='store_true')
parser.add_argument('--lock-file', type=Path, help=argparse.SUPPRESS)
args = parser.parse_args()
if args.repeats < 1 or args.warmup < 0 or args.cpu_threads < 1:
    parser.error('repeats and cpu-threads must be positive; warmup must be non-negative')
if args.max_images is not None and args.max_images < 1:
    parser.error('max-images must be positive')
evaluation_lock = None
if args.lock_file is not None:
    args.lock_file.parent.mkdir(parents=True, exist_ok=True)
    evaluation_lock = FileLock(str(args.lock_file.resolve()))
    print('Waiting for any previous evaluation to finish...', flush=True)
    evaluation_lock.acquire()
config.IMAGE_MODE = args.image_mode
config.IMAGE_FOLDER = str(args.image_dir.resolve())
config.DATASET_NAME = args.dataset_name
config.MAX_IMAGES = args.max_images
config.ENABLE_LEARNED = bool(args.checkpoint or args.model_id or args.models)
config.MODEL_RUN = ([path.resolve() for path in args.checkpoint] if args.checkpoint
                    else args.model_id if args.model_id else args.models)
config.ENABLE_JPEG = not args.no_jpeg
config.JPEG_QUALITIES = args.jpeg_quality
config.ENABLE_COMPRESSAI = bool(args.compressai_quality)
config.COMPRESSAI_QUALITIES = args.compressai_quality
config.REPEATS, config.WARMUP, config.CPU_THREADS = args.repeats, args.warmup, args.cpu_threads
config.RESUME_EVALUATION = not args.no_resume
config.SAVE_BITSTREAMS = not args.no_bitstreams
config.SAVE_RECONSTRUCTED = not args.no_reconstructions
config.RESULTS_ROOT = str(args.output_root.resolve())
WORK = args.output_root.resolve()
WORK.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(config.CPU_THREADS)
images_dir, images = load_dataset(REPO)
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
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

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
    'source': {p.relative_to(REPO).as_posix(): sha(p) for p in sorted((REPO/'src').rglob('*.py'))},
    'student_b_revision': subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
    'student_b_source': {p.relative_to(REPO).as_posix(): sha(p) for p in sorted((REPO/'src').rglob('*.py'))
                         if 'evaluation' not in p.relative_to(REPO/'src').parts},
    'environment': subprocess.check_output([sys.executable,'-c','import importlib.metadata as m; print(sorted((d.metadata["Name"],d.version) for d in m.distributions()))'],text=True).strip(),
}
# Config source hash is intentionally excluded: toggling resume/output path does not alter results.
manifest['source']['scripts/evaluate.py'] = sha(Path(__file__))
manifest['source'].pop('src/evaluation/config.py', None)
manifest['source'].pop('src/evaluation/plots.py', None)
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
        from evaluation.adapters.compressai import CompressAIAdapter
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
if args.plot:
    from evaluation.plots import summarize_and_plot
    summarize_and_plot(output)
