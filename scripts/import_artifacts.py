"""Restore exact training inputs from the course report-materials archive."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import zipfile
ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1432fb6cb8af979d2347dc9ac518ecbc88f233ee8e17305aac517a4198ea22cd"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def mapping(name):
    parts = PurePosixPath(name).parts
    if not parts or ".." in parts or PurePosixPath(name).is_absolute():
        raise ValueError("Invalid archive member")
    top, tail = parts[0], PurePosixPath(*parts[1:]).as_posix()
    if top == "02_通用与AI具身主线" and tail.startswith("data/"):
        if tail.split("/")[1] in {"general", "domain", "qa", "recovery_extension"}:
            return ROOT / "experiments/general_to_embodied" / tail
    if top == "03_规模配对实验" and tail.startswith("frozen/"):
        return ROOT / "experiments/scale_attribution" / tail
    if top == "01_课程基线" and tail in {"data/processed/docs.jsonl", "data/tokenizer/bpe.json", "data/manifests/every-embodied.LICENSE"}:
        return ROOT / tail
    if top == "04_历史对照" and tail in {
        "course_v2/data_v2/domain.jsonl", "course_v2/data_v2/manifests/docs.nav2.org.LICENSE",
        "course_v2/data_v2/manifests/lerobot.LICENSE"}:
        return ROOT / "experiments" / tail
    return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    if sha(args.archive) != EXPECTED:
        parser.error("Archive SHA-256 does not match the recorded report package")
    restored = []
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            dst = mapping(member.filename)
            if dst is None:
                continue
            data = archive.read(member)
            h = hashlib.sha256(data).hexdigest()
            if dst.exists():
                if sha(dst) != h:
                    raise ValueError(f"Existing file differs: {dst.relative_to(ROOT)}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".part")
                with tmp.open("xb") as out:
                    out.write(data)
                tmp.replace(dst)
            restored.append({"path":dst.relative_to(ROOT).as_posix(),"sha256":h})
    print(json.dumps({"restored":len(restored),"files":restored}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
