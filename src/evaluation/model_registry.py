import sys, dataclasses
import torch
from pathlib import Path
from . import config

def select_models(WORK, REPO):
    if not config.ENABLE_LEARNED:
        return []
    sys.path.insert(0, str(REPO / "src"))
    if config.MODEL_RUN == 'RANDOM':
        from settings import ExperimentSettings
        from models.hyperprior import build_scale_hyperprior
        from training.checkpoint import CHECKPOINT_FORMAT_VERSION
        torch.manual_seed(42)
        settings = ExperimentSettings(seed=42, device='cpu')
        model = build_scale_hyperprior(settings).eval()
        path = WORK / 'random_weights.pt'
        if not path.exists():
            torch.save({'format_version': CHECKPOINT_FORMAT_VERSION, 'settings': dataclasses.asdict(settings), 'model': model.state_dict()}, path)
        del model
        selected = [('random', path)]
    elif config.MODEL_RUN == 'ALL':
        selected = [(p.parents[1].name, p) for p in sorted(REPO.glob('runs/*/checkpoints/best.pt'))]
    elif isinstance(config.MODEL_RUN, list) and config.MODEL_RUN and all(
        isinstance(path, Path) for path in config.MODEL_RUN
    ):
        selected = [(path.parent.parent.name if path.parent.name == 'checkpoints' else path.stem, path)
                    for path in config.MODEL_RUN]
    else:
        known = ['full_reduced_cpu-20261126-204048', 'full_reduced_cpu_2-20261127-041550', 'full_reduced_cpu_3-20261127-140847', 'full_reduced_cpu_4-20261127-211444', 'full_reduced_cpu_5-20261129-222818']
        ids = config.MODEL_RUN
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or any(type(i) is not int or not 1 <= i <= len(known) for i in ids):
            raise ValueError('MODEL_RUN must be ALL, RANDOM, or unique model IDs 1–5')
        selected = [(known[i-1], REPO / 'runs' / known[i-1] / 'checkpoints/best.pt') for i in ids]
    if not selected:
        raise ValueError("No checkpoints found")
    for _, p in selected:
        if not p.is_file():
            raise FileNotFoundError(p)
    if len({name for name, _ in selected}) != len(selected):
        raise ValueError('Selected checkpoint names must be unique')
    return selected
