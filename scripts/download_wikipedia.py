"""Download all six pinned Chinese Wikipedia shards with SHA-256 verification."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
ROOT = Path(__file__).resolve().parents[1]
REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="https://huggingface.co")
    args = p.parse_args()
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/"data/manifests/wiki_files.json").read_text(encoding="utf-8"))
    files = [x for x in manifest if x["path"].endswith(".parquet")]
    assert len(files) == 6
    for item in files:
        dst = raw / Path(item["path"]).name
        expected = item["lfs"]["oid"]
        if dst.exists():
            if sha(dst) != expected:
                raise ValueError(f"Existing shard differs: {dst}")
            continue
        partial = dst.with_suffix(dst.suffix + ".partial")
        url = f"{args.base_url.rstrip('/')}/datasets/wikimedia/wikipedia/resolve/{REV}/{item['path']}"
        subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--retry-all-errors",
            "--continue-at", "-", url, "--output", str(partial)], check=True)
        if sha(partial) != expected:
            raise ValueError(f"Downloaded shard differs: {dst.name}")
        partial.replace(dst)
        print(dst.name, expected, flush=True)

if __name__ == "__main__":
    main()
