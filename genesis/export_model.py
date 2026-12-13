"""Export the selected PT checkpoint for inference; skip training optimizer state."""
import argparse
import zipfile
from pathlib import Path
from model_store import latest_checkpoint, EXPORT_FOLDER

def export(root, output):
    model = latest_checkpoint(root)
    if model is None:
        raise FileNotFoundError("Nenhum checkpoint PT completo.")
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix+".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED) as z:
        for f in sorted(model.iterdir()):
            if f.is_file() and f.name not in ("training_state.pt", "complete.json", "metrics.jsonl"):
                z.write(f, arcname=EXPORT_FOLDER+"/"+f.name)
    partial.replace(dest)
    return dest

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    print(export(a.root, a.output))
