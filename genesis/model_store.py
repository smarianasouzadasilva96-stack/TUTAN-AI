"""Versioned checkpoints; never resolves a half-written training snapshot."""
from pathlib import Path
import json
import os

MODEL_BASES = ("EleutherAI/pythia-160m", "EleutherAI/pythia-1b")
BASE = os.environ.get("VZYN_BASE_MODEL", MODEL_BASES[0])
if BASE not in MODEL_BASES:
    raise ValueError("Modelo-base não suportado.")
MODEL_LABEL = "Genesis 1B" if BASE.endswith("1b") else "Genesis 160M"
EXPORT_FOLDER = "genesis-1b" if BASE.endswith("1b") else "genesis-v3"
REVISION = "step0"
DATASET = "Madras1/corpus-ptbr-v1"
LANG = "pt-BR"
DATA_REVISION = "main"

def metadata(path):
    path = Path(path)
    try:
        data = json.loads((path / "vz_metadata.json").read_text(encoding="utf-8"))
        if (data.get("base") != BASE or data.get("revision") != REVISION
                or data.get("language_config") not in (LANG, "20231101.pt")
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
