"""Verify the published experiment sources and available frozen assets."""
from pathlib import Path
import hashlib
import json
ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__ == "__main__":
    manifest = json.loads((ROOT/"docs/source_manifest.json").read_text(encoding="utf-8"))
    for row in manifest:
        assert sha(ROOT/row["path"]) == row["sha256"], row["path"]
    lock = json.loads((ROOT/"experiments/scale_attribution/protocol.json").read_text(encoding="utf-8"))
    missing = []
    for name, h in {**lock["assets"], **lock["training_code"]}.items():
        path = ROOT/name
        if path.exists():
            assert sha(path) == h, name
        else:
            missing.append(name)
    print(json.dumps({"source_files_verified":len(manifest), "missing_training_assets":missing}, indent=2))
