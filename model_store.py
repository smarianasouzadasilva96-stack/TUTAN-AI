"""Versioned checkpoints; never resolves a half-written training snapshot."""
from pathlib import Path
import json

BASE = "EleutherAI/pythia-160m"
REVISION = "step0"
DATASET = "wikimedia/wikipedia"
LANG = "20231101.pt"
DATA_REVISION = "5428a5d9ebb8d68732fc1227ebc5e8d5cec28592"

def metadata(path):
    path = Path(path)
    try:
        data = json.loads((path / "vz_metadata.json").read_text(encoding="utf-8"))
        if (data.get("base") != BASE or data.get("revision") != REVISION
                or data.get("language_config") != LANG
                or int(data.get("steps", 0)) <= 0
                or not (path/"config.json").is_file()
                or not (path/"model.safetensors").is_file()):
            return None
        return data
    except (OSError, ValueError, TypeError, KeyError):
        return None

def latest_checkpoint(root, training=False):
    root = Path(root)
    candidates = []
    # Legacy flat directories and inference-only exports are supported.
    if metadata(root):
        candidates.append(root)
    for path in (root/"checkpoints").glob("step-*"):
        if path.is_dir() and (path/"complete.json").is_file() and metadata(path):
            candidates.append(path)
    if training:
        candidates = [p for p in candidates if (p/"training_state.pt").is_file()]
    return max(candidates, key=lambda p: int(metadata(p)["steps"]), default=None)

def completed_steps(root):
    path = latest_checkpoint(root, training=True)
    return int(metadata(path)["steps"]) if path else 0
