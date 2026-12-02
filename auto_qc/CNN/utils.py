"""Run provenance, reproducible RNG and checkpoint helpers."""
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import platform
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def read_config(path):
    """Read JSON or YAML settings from a UTF-8 file."""
    with Path(path).open(encoding='utf-8') as handle:
        content = handle.read()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(content)


def write_json(path, value):
    """Write finite JSON through a temporary file, replacing the destination."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch and request deterministic cuDNN behaviour.

    Repeatability still depends on the software versions, device and operations;
    this does not promise identical results across different environments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state_copy(model):
    """Clone model parameters and buffers to CPU without retaining gradients."""
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def states_equal(first, second):
    """Compare saved model parameters directly."""
    return first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first)


def source_files():
    return sorted([*(ROOT / 'auto_qc').rglob('*.py'),
                   *(ROOT / 'data' / 'tools').rglob('*.py'), *(ROOT / 'data').glob('*.py')])


def code_version():
    """Return the Git revision, Python/platform details and package versions."""
    command = ['git', '-c', f'safe.directory={ROOT.as_posix()}', '-C', str(ROOT)]
    result = subprocess.run(command + ['rev-parse', 'HEAD'], capture_output=True, text=True)
    status = subprocess.run(command + ['status', '--porcelain'], capture_output=True, text=True)
    return {'commit': result.stdout.strip() or 'unknown', 'dirty': bool(status.stdout.strip()),
            'python': sys.version.split()[0], 'platform': platform.platform(),
            'dependencies': {name: importlib.metadata.version(name) for name in
                             ('torch', 'torchvision', 'numpy', 'pandas', 'Pillow', 'openpyxl',
                              'scikit-learn', 'matplotlib', 'PyYAML')}}


def class_weights(frame, specification):
    """Return five positive class weights, or None when weighting is disabled.

    frame must contain only training rows when estimating inverse frequencies.
    Explicit weights follow grade order 1-5; an absent training class prevents
    inverse-frequency estimation.
    """
    mode = specification['mode']
    if mode == 'none':
        return None
    if mode == 'explicit':
        weights = np.asarray(specification['values'], dtype=float)
    elif mode == 'inverse_frequency':
        if 'target_class_index' not in frame:
            raise ValueError('Inverse frequency requires hard training labels')
        counts = np.bincount(frame.target_class_index.to_numpy(dtype=int), minlength=5)
        if (counts == 0).any():
            raise ValueError('Cannot estimate inverse-frequency weights with an absent training class')
        weights = len(frame) / (5 * counts)
    else:
        raise ValueError(f'Unknown weight mode: {mode}')
    if weights.shape != (5,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Five positive finite weights required in grade order 1..5')
    return torch.tensor(weights, dtype=torch.float32)


def run_config_path(run_dir):
    """Find internal run metadata, including older runs saved before cleanup."""
    run_dir = Path(run_dir)
    metadata = run_dir / 'support' / 'run_metadata.json'
    if metadata.is_file():
        return metadata
    legacy = run_dir / 'config.yaml'
    return legacy if legacy.is_file() else run_dir / 'checkpoint.pth'


def load_checkpoint(run_dir, device='cpu'):
    """Restore a saved model in evaluation mode with its config and checkpoint.

    Build the architecture without external pretrained/source downloads and
    strictly load its state. Reject architecture/config mismatches; map the
    restored model to device. No training or output writing occurs here.
    """
    from .model import make_model
    from .configuration import load_run_config
    run_dir = Path(run_dir)
    saved = torch.load(run_dir / 'checkpoint.pth', map_location='cpu', weights_only=True)
    config = load_run_config(run_dir, saved)
    if saved.get('schema') != 'autoqc_cnn_v1' or saved.get('architecture') != config['model']:
        raise ValueError('Checkpoint architecture/configuration mismatch')
    model = make_model(config['model'], config['training']['seed'], load_source=False)
    model.load_state_dict(saved['model_state'], strict=True)
    return model.to(device).eval(), config, saved
