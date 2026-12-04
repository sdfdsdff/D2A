"""Configuration helpers; no machine learning dependencies required."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESETS = json.loads((ROOT / 'configs/presets.json').read_text(encoding='utf-8'))

def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path

def load_paths(path):
    return json.loads(resolve(path).read_text(encoding='utf-8'))

def require_files(paths):
    missing = [str(resolve(p)) for p in paths if not resolve(p).is_file()]
    if missing:
        raise FileNotFoundError('Required checkpoints are missing:\n' + '\n'.join(missing))

def percentages(total, clean_correct, adv_correct, flipped_correct):
    if total <= 0:
        raise ValueError('Cannot evaluate an empty dataset')
    return {'samples': total, 'clean_accuracy_pct': 100 * clean_correct / total,
            'adversarial_accuracy_pct': 100 * adv_correct / total,
            'asr_all_pct': 100 * (total - adv_correct) / total,
            'asr_clean_correct_pct': 100 * flipped_correct / clean_correct if clean_correct else None}
