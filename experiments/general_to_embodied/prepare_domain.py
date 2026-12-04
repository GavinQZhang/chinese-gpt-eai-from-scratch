"""Build version-pinned technical text splits for DAPT on the lab CPU."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import heapq
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import unicodedata
from urllib.parse import quote, unquote
from zlib import crc32


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEFAULT_CACHE = HERE / "data/domain_cache"
DEFAULT_OUTPUT = HERE / "data/domain"
GITHUB = "https://github.com/"
ARCHIVE = "https://codeload.github.com/"
GIT_API = "https://api.github.com/repos/"
RAW = "https://raw.githubusercontent.com/"
DEV_TEST = ("train", "dev", "test")

# Codeload URLs are immutable commit snapshots. Only prose in the listed roots is read.
SOURCES = {
    "d2l": (
        "ai", "d2l-ai/d2l-zh", "e6b18ccea71451a55fcd861d7b96fddf2587b09a",
        "CC-BY-SA-4.0", "zh", "https://d2l.ai/index.html",
    ),
    "self_llm": (
        "ai", "datawhalechina/self-llm", "4da223bd0a25eeedc247696b1de51deafb58563e",
        "Apache-2.0", "zh", None,
    ),
    "hf_course": (
        "ai", "huggingface/course", "8b893f0ede6c781045692a7f892f25a0c92b4805",
        "Apache-2.0", "zh", "https://huggingface.co/learn/llm-course/zh-CN/chapter1/1",
    ),
    "paddle": (
        "ai", "PaddlePaddle/docs", "5e1bc25e60487bd07cd93e4c6b61624e16f90634",
        "Apache-2.0", "zh", None,
    ),
    "paddlenlp": (
        "ai", "PaddlePaddle/PaddleNLP", "3f87dac9b719f75399f92f8bf634ae2ef0611832",
        "Apache-2.0", "zh", None,
    ),
    "mmdetection": (
        "ai", "open-mmlab/mmdetection", "cfd5d3a985b0249de009b67d04f37263e11cdf3d",
        "Apache-2.0", "zh", None,
    ),
    "mmengine": (
        "ai", "open-mmlab/mmengine", "f8a8b1b3b3051175a8babe5df9c753a981919087",
        "Apache-2.0", "zh", None,
    ),
    "ros2": (
        "embodied", "ros2/ros2_documentation", "d7c5d3b6d62b9dd071815d204d35bbc29c05dc8b",
        "CC-BY-4.0", "en", None,
    ),
    "moveit": (
        "embodied", "moveit/moveit2_tutorials", "9ada45f8d1edf8449bdc30ae35920b80c32b9caa",
        "BSD-3-Clause", "en", None,
    ),
    "isaaclab": (
        "embodied", "isaac-sim/IsaacLab", "d56d381a20f3e974b6fae6925b2ef438828de109",
        "BSD-3-Clause", "en", None,
    ),
}
SUBTREES = {
    "paddle": ("docs/guides", "docs/api_guides", "docs/practices"),
    "paddlenlp": ("docs/zh",),
    "mmdetection": ("docs/zh_cn",),
    "mmengine": ("docs/zh_cn",),
}
LEGACY = {
    "datawhalechina/every-embodied": (
        "e0e7fc032511155f26339163743f376d71431c55", "CC-BY-4.0", "zh",
    ),
    "daobook/ros2-docs": ("674705b9eff9f90fb6230eb477e90f8881bcf19a", "CC-BY-4.0", "zh"),
    "ros-navigation/docs.nav2.org": ("9ca9a28ae7019f254f4268c0e3a193821f3bc041", "Apache-2.0", "en"),
    "huggingface/lerobot": ("712d75a8ae62b1ddb9219992ad10c118241eb13a", "Apache-2.0", "en"),
}
LEGACY_NOTICES = {
    "datawhalechina/every-embodied": "data/manifests/every-embodied.LICENSE",
    "ros-navigation/docs.nav2.org": "experiments/course_v2/data_v2/manifests/docs.nav2.org.LICENSE",
    "huggingface/lerobot": "experiments/course_v2/data_v2/manifests/lerobot.LICENSE",
}
TEXT_EXT = {".md", ".mdx", ".rst", ".markdown"}
OMIT_STEMS = {"license", "contributing", "code_of_conduct", "changelog", "readme", "glossary", "bibliography", "acknowledgements"}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def clean_prose(text):
    """Keep explanatory prose and inline technical details, drop executable blocks and asset metadata."""
    text = unicodedata.normalize("NFKC", text.lstrip("\ufeff"))
    text = re.sub(r"(?s)<!--.*?-->", "", text)
    text = re.sub(r"(?s)\A---\s*\n.*?\n---\s*\n", "", text)
    text = re.sub(r"(?s)<(?:script|style|iframe)\b.*?</(?:script|style|iframe)>", "", text, flags=re.I)
    text = re.sub(r"!\[[^\]]*\]\([^)\n]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)\n]*\)", r"\1", text)
    text = re.sub(r"(?m)^\s*\[[^\]]+\]:\s*https?://\S+.*$", "", text)
    paragraphs, paragraph = [], []
    fence = None
    directive_indent = None

    def finish():
        if not paragraph:
            return
        joined = " ".join(paragraph)
        paragraph.clear()
        if len(normalize(joined)) >= 14:
            paragraphs.append(joined)

    for line in text.splitlines():
        stripped = line.strip()
        fenced = re.match(r"^(`{3,}|~{3,})", stripped)
        if fenced:
            fence = None if fence and fence == fenced[1][0] else (fence or fenced[1][0])
            finish()
            continue
        if fence is not None:
            continue
        if directive_indent is not None and stripped:
            indent = len(line) - len(line.lstrip())
            if indent > directive_indent:
                continue
            directive_indent = None
        if re.match(
            r"^\.\.\s+(?:code(?:-block)?|literalinclude|include|figure|image|math|toctree|youtube|raw|tabularcolumns)::",
            stripped,
        ):
            directive_indent = len(line) - len(line.lstrip())
            finish()
            continue
        if (
            not stripped or stripped.startswith(("<", ":class:", ".. ", "| ", "![", "http://", "https://"))
            or re.fullmatch(r"[=+~_*#<>`^:\s-]+", stripped)
            or re.match(r"^(?:import|export)\s+.+(?:\sfrom\s|[{=])", stripped)
        ):
            finish()
            continue
        stripped = re.sub(r"^#{1,6}\s+", "", stripped)
        stripped = re.sub(r"\{\s*#[^{}]*\}\s*$", "", stripped)
        stripped = re.sub(r"</?[A-Za-z][^>\n]*>", "", stripped)
        stripped = re.sub(r"[`*]", "", stripped).strip()
        if stripped:
            paragraph.append(stripped)
    finish()
    return "\n\n".join(paragraphs)


def eligible(alias, path):
    parts = path.parts
    if (
        path.suffix.lower() not in TEXT_EXT or path.stem.casefold() in OMIT_STEMS
        or any(part.casefold() in {"images", "assets", "licenses", "api", "_templates", "benchmarks", "assets"} for part in parts[:-1])
        or any(part.startswith((".", "_")) for part in parts)
    ):
        return False
    if alias == "d2l":
        return len(parts) >= 2 and parts[0].startswith("chapter_") and not path.stem.endswith(("_origin", "_en"))
    if alias == "hf_course":
        return len(parts) >= 4 and parts[:2] == ("chapters", "zh-CN") and parts[2].startswith("chapter")
    if alias == "self_llm":
        return len(parts) >= 2 and not path.stem.endswith(("_en", "_EN"))
    if alias in SUBTREES:
        return (
            len(parts) >= 3
            and any(path.as_posix().startswith(root + "/") for root in SUBTREES[alias])
            and not path.stem.lower().endswith(("_en", "-en"))
            and not any(part.lower() in {"en", "release_notes", "release_note"} for part in parts)
        )
    if alias == "ros2":
        return len(parts) >= 3 and parts[0] == "source" and parts[1] in {
            "Concepts", "Tutorials", "Ros-Framework", "ROS-Framework", "How-To-Guides", "Developer-Tools",
        }
    if alias == "moveit":
        return len(parts) >= 3 and parts[0] == "doc"
    if alias == "isaaclab":
        return len(parts) >= 4 and parts[:2] == ("docs", "source") and not path.stem.startswith(("changelog", "license"))
    raise KeyError(alias)


def chapter(alias, path):
    parts = path.parts
    if alias == "d2l":
        return parts[0]
    if alias == "hf_course":
        return parts[2]
    if alias in SUBTREES:
        return "/".join(parts[1:3]) if len(parts) >= 4 else parts[1] + "/" + path.stem
    if alias == "ros2":
        return "/".join(parts[1:3]) if len(parts) >= 4 else parts[1] + "/" + path.stem
    if alias == "isaaclab":
        return "/".join(parts[2:4]) if len(parts) >= 5 else parts[2] + "/" + path.stem
    if alias == "moveit":
        return "/".join(parts[1:3]) if len(parts) >= 4 else parts[1] + "/" + path.stem
    return parts[0]


def make_row(scope, source, revision, license_id, language, section, path, url, text, title=None):
    if len(normalize(text)) < 150:
        return None
    if language == "zh" and len(re.findall(r"[\u3400-\u9fff]", text)) < 80:
        return None
    return dict(
        id=digest(f"{source}@{revision}/{path}"), domain=scope, source=source, revision=revision,
        license=license_id, language=language, group=f"{source}/{section}", section=section,
        path=path, title=title or Path(path).stem, url=url, text=text,
    )


def notice_path(path):
    return len(path.parts) == 1 and path.stem.upper() in {"LICENSE", "NOTICE", "COPYING"}


def curl_bytes(url):
    return subprocess.check_output(
        ["curl", "-fLsS", "--retry", "2", "--connect-timeout", "10", "--max-time", "35", url],
    )


def download_blob(repo, revision, file):
    contents = curl_bytes(f"{RAW}{repo}/{revision}/{quote(file['path'])}")
    header = f"blob {len(contents)}\0".encode()
    if hashlib.sha1(header + contents).hexdigest() != file["sha"]:
        raise ValueError(f"Git blob verification failed for {repo}/{file['path']}")
    return contents


def git_tree(repo, revision, recursive=True):
    query = "?recursive=1" if recursive else ""
    tree = json.loads(curl_bytes(f"{GIT_API}{repo}/git/trees/{revision}{query}"))
    if tree.get("truncated", True):
        raise ValueError(f"Incomplete Git tree for {repo}@{revision}")
    return tree["tree"]


def selected_entries(alias, repo, revision):
    roots = SUBTREES.get(alias)
    if not roots:
        return git_tree(repo, revision)
    entries = git_tree(repo, revision, recursive=False)
    documents = [entry for entry in entries if notice_path(Path(entry["path"]))]
    tree_cache = {"": entries}
    for root in roots:
        parent = ""
        for component in root.split("/"):
            node = next(entry for entry in tree_cache[parent] if entry["path"] == component)
            parent = parent + "/" + component if parent else component
            if parent == root:
                for item in git_tree(repo, node["sha"]):
                    documents.append({**item, "path": root + "/" + item["path"]})
            elif parent not in tree_cache:
                tree_cache[parent] = git_tree(repo, node["sha"], recursive=False)
    return documents


def download(alias, metadata, cache, blob_pool):
    _, repo, revision, *_ = metadata
    full = cache / (alias + ".tar.gz")
    if full.is_file():
        return full
    path = cache / (alias + ".selected.tar.gz")
    if path.is_file():
        return path
    files = [
        file for file in selected_entries(alias, repo, revision)
        if file["type"] == "blob" and file["size"] <= 2_000_000
        and (notice_path(Path(file["path"])) or eligible(alias, Path(file["path"])))
    ]
    print(f"Fetch {len(files)} verified prose/license blobs from {repo}", flush=True)
    futures = [(file["path"], blob_pool.submit(download_blob, repo, revision, file)) for file in files]
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for name, future in futures:
                    contents = future.result()
                    entry = tarfile.TarInfo(f"{repo.split('/')[1]}-{revision}/{name}")
                    entry.size = len(contents)
                    archive.addfile(entry, io.BytesIO(contents))
    temporary.replace(path)
    return path


def read_archive(alias, metadata, archive):
    scope, repo, revision, license_id, language, _ = metadata
    print(f"Read {repo}@{revision[:12]} ({archive.stat().st_size:,} bytes)", flush=True)
    docs, notices = [], {}
    with tarfile.open(archive, "r|gz") as package:
        for entry in package:
            if not entry.isfile() or entry.size > 2_000_000:
                continue
            root, _, path = entry.name.partition("/")
            if not path:
                continue
            if not root.endswith(revision):
                raise ValueError(f"Archive revision mismatch for {repo}: {root}")
            name = Path(path)
            notice = notice_path(name)
            if not notice and not eligible(alias, name):
                continue
            with package.extractfile(entry) as handle:
                text = handle.read().decode("utf-8-sig", errors="replace")
            if notice:
                notices[path] = text
                continue
            row = make_row(
                scope, repo, revision, license_id, language, chapter(alias, name), path,
                f"{GITHUB}{repo}/blob/{revision}/{quote(path)}", clean_prose(text),
            )
            if row:
                docs.append(row)
    if not docs or not notices:
        raise ValueError(f"No accepted text or license notice in {repo}: {len(docs)} documents")
    return docs, notices


def read_legacy():
    archives = (
        PROJECT / "data/processed/docs.jsonl",
        PROJECT / "experiments/course_v2/data_v2/domain.jsonl",
    )
    docs = {}
    for archive in archives:
        with archive.open(encoding="utf-8") as handle:
            for line in handle:
                old = json.loads(line)
                repo = old.get("source")
                if repo not in LEGACY or repo == "daobook/ros2-docs":
                    continue
                # The official English ROS 2 corpus is used as one reporting family.
                # The older Chinese mirror may contain translations of the same material.
                revision, license_id, language = LEGACY[repo]
                url = old["url"]
                path = unquote(url.split(revision + "/", 1)[1])
                parts = Path(path).parts
                if repo == "datawhalechina/every-embodied":
                    section = parts[0]
                elif repo == "ros-navigation/docs.nav2.org":
                    section = "/".join(parts[1:-1]) if len(parts) >= 4 else "/".join(parts[1:])
                else:
                    section = str(Path(path).with_suffix("")).removeprefix("docs/source/").split("-")[0]
                row = make_row(
                    "embodied", repo, revision, license_id, language, section, path,
                    url, clean_prose(old["text"]), old.get("title"),
                )
                if row:
                    docs.setdefault(row["id"], row)
    return list(docs.values())


def group_splits(rows):
    """Assign whole source chapters, balancing by normalized text size within each source."""
    sizes = defaultdict(Counter)
    for row in rows:
        sizes[row["source"]][row["group"]] += len(row["text"])
    choices = {}
    for source, groups in sorted(sizes.items()):
        order = sorted(groups, key=lambda group: digest(f"chapter_split_v1/{source}/{group}"))
        if len(order) < 3:
            choices.update({group: "train" for group in order})
            continue
        remaining = order.copy()
        target = sum(groups.values()) * 0.10
        for split in ("dev", "test"):
            accepted = 0
            while len(remaining) > (2 if split == "dev" else 1):
                # A single very broad chapter cannot use the whole training budget.
                options = [group for group in remaining if groups[group] <= target * 2.0] or remaining
                group = min(options[:12], key=lambda name: abs(target - accepted - groups[name]))
                if accepted and abs(target - accepted - groups[group]) >= abs(target - accepted):
                    break
                accepted += groups[group]
                choices[group] = split
                remaining.remove(group)
        choices.update({group: "train" for group in remaining})
    return choices


def fingerprints(text):
    return {crc32(text[i:i + 5].encode()) for i in range(max(0, len(text) - 4))}


def remove_duplicates(rows):
    """Retain held-out text first, then remove duplicates that could enter any other split."""
    # Keep tests and developer probes stable if a duplicate from training exists.
    rows = sorted(rows, key=lambda row: (("test", "dev", "train").index(row["split"]), row["id"]))
    notices = Counter()
    doc_hashes, paragraph_hashes = set(), set()
    low_index = defaultdict(list)
    accepted = []
    for row in rows:
        whole = normalize(row["text"])
        doc_key = digest(whole)
        if doc_key in doc_hashes:
            notices["exact_document_removed"] += 1
            continue
        blocks = []
        for block in row["text"].split("\n\n"):
            norm = normalize(block)
            key = digest(norm)
            if len(norm) >= 48 and key in paragraph_hashes:
                notices["exact_paragraph_removed"] += 1
            else:
                blocks.append((block, norm, key))
        effective = "".join(norm for _, norm, _ in blocks)
        if len(effective) < 150:
            notices["short_after_paragraph_dedup"] += 1
            continue
        grams = fingerprints(effective)
        minima = heapq.nsmallest(64, grams)
        candidates = Counter(index for key in minima for index in low_index[key])
        near = False
        for index, count in candidates.items():
            if count < 8:
                continue
            prev = accepted[index][1]
            if min(len(grams), len(prev)) < 0.72 * max(len(grams), len(prev)):
                continue
            notices["near_comparisons"] += 1
            common = len(grams & prev)
            if common >= 0.72 * (len(grams) + len(prev) - common):
                near = True
                break
        if near:
            notices["near_documents_removed"] += 1
            continue
        row["text"] = "\n\n".join(block for block, _, _ in blocks)
        row["content_sha256"] = digest(row["text"])
        doc_hashes.add(doc_key)
        paragraph_hashes.update(key for _, norm, key in blocks if len(norm) >= 48)
        for key in minima:
            low_index[key].append(len(accepted))
        accepted.append((row, grams))
    return [row for row, _ in accepted], notices


def add_tokens(manifest, tokenizer_path, output):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for name, summary in manifest["splits"].items():
        with (output / f"{name}.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        encoded = tokenizer.encode_batch([row["text"] for row in rows], add_special_tokens=False)
        source_tokens, language_tokens = Counter(), Counter()
        for row, encoding in zip(rows, encoded):
            size = len(encoding.ids)
            source_tokens[row["source"]] += size
            language_tokens[row["language"]] += size
        summary["independent_content_tokens"] = sum(language_tokens.values())
        summary["language_content_tokens"] = dict(language_tokens)
        summary["source_content_tokens"] = dict(source_tokens)
        summary["tokens_with_one_eos_per_document"] = summary["independent_content_tokens"] + len(rows)
    manifest["tokenizer"] = {"sha256": file_digest(tokenizer_path), "vocab_size": tokenizer.get_vocab_size()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", type=Path, default=HERE / "data/tokenizer.json")
    parser.add_argument("--tokens-only", action="store_true", help="Update counts against a supplied final tokenizer")
    parser.add_argument("--sources", nargs="+", choices=tuple(SOURCES), default=tuple(SOURCES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"

    if args.tokens_only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        add_tokens(manifest, args.tokenizer, args.output)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return

    args.cache.mkdir(parents=True, exist_ok=True)
    notices_dir = args.output / "source_notices"
    notices_dir.mkdir(exist_ok=True)
    config = {alias: SOURCES[alias] for alias in args.sources}
    with ThreadPoolExecutor(max_workers=8) as pool, ThreadPoolExecutor(max_workers=20) as blobs:
        downloads = {key: pool.submit(download, key, metadata, args.cache, blobs) for key, metadata in config.items()}
        paths = {key: worker.result() for key, worker in downloads.items()}

    docs, sources = read_legacy(), {}
    for alias, metadata in config.items():
        scope, repo, revision, license_id, language, evidence = metadata
        rows, notices = read_archive(alias, metadata, paths[alias])
        docs.extend(rows)
        license_files = []
        for name, value in notices.items():
            dest = notices_dir / f"{alias}.{name}"
            dest.write_text(value, encoding="utf-8")
            license_files.append(str(dest.relative_to(args.output)))
        is_selected = paths[alias].name.endswith(".selected.tar.gz")
        sources[repo] = dict(
            domain=scope, revision=revision, license=license_id, language=language,
            upstream=f"{GITHUB}{repo}/tree/{revision}",
            upstream_archive=f"{ARCHIVE}{repo}/tar.gz/{revision}",
            collection="Git SHA-1 verified text blobs from pinned tree" if is_selected else "pinned Codeload snapshot",
            archive_sha256=file_digest(paths[alias]), files=sorted(license_files), documentation_license_notice=evidence,
        )
    for repo, (revision, license_id, language) in LEGACY.items():
        if repo == "daobook/ros2-docs":
            continue
        notice = PROJECT / LEGACY_NOTICES[repo]
        copied = notices_dir / notice.name
        copied.write_bytes(notice.read_bytes())
        sources[repo] = dict(
            domain="embodied", revision=revision, license=license_id, language=language,
            upstream=f"{GITHUB}{repo}/tree/{revision}", provenance="existing processed course_v1 or course_v2 corpus",
            files=[str(copied.relative_to(args.output))],
        )
    assignments = group_splits(docs)
    for row in docs:
        row["split"] = assignments[row["group"]]
    candidates = len(docs)
    docs, removed = remove_duplicates(docs)
    groups = defaultdict(set)
    splits = {}
    emitted = set()
    for row in docs:
        assert row["id"] not in emitted
        emitted.add(row["id"])
        groups[row["group"]].add(row["split"])
    assert all(len(values) == 1 for values in groups.values())

    for scope in ("ai", "embodied"):
        for split in DEV_TEST:
            name = scope + "_" + split
            subset = sorted((row for row in docs if row["domain"] == scope and row["split"] == split), key=lambda row: row["id"])
            if not subset:
                raise ValueError(f"Empty corpus split {name}")
            file = args.output / (name + ".jsonl")
            with file.open("w", encoding="utf-8", newline="\n") as handle:
                for row in subset:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            splits[name] = dict(
                documents=len(subset), groups=len({row["group"] for row in subset}),
                characters=sum(len(row["text"]) for row in subset),
                utf8_bytes=sum(len(row["text"].encode()) for row in subset),
                language_characters=dict(sum((Counter({row["language"]: len(row["text"])}) for row in subset), Counter())),
                source_characters=dict(sum((Counter({row["source"]: len(row["text"])}) for row in subset), Counter())),
                sha256=file_digest(file),
            )
            print(name, len(subset), splits[name]["characters"], flush=True)
    manifest = dict(
        sources=sources, candidate_documents=candidates, emitted_documents=len(docs), splits=splits,
        grouping="whole source chapter before cleaning split-level repeats; seeded split by source and character size",
        dedup=dict(
            removed=removed,
            method="NFKC/casefold/alnum exact whole documents and paragraphs of 48+ chars. Candidate near-duplicates share 8 of the bottom 64 hashes of character 5-grams. Recheck candidates with set Jaccard at 0.72. Held-out docs processed first.",
            limitations="Heuristic cannot find all partial or translated near-duplicates. Older daobook ROS mirror is omitted to reduce bilingual duplicates. Copying attributions, snippets of inline documentation, and conceptual overlap can remain.",
        ),
        processing="Pinned sources, UTF-8, Unicode normalization, prose cleanup; no assets, binary content, or code fences. Existing previously prepared corpus from prior experiments is reused where noted.",
        tokenizer=None,
    )
    if args.tokenizer.is_file():
        add_tokens(manifest, args.tokenizer, args.output)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
