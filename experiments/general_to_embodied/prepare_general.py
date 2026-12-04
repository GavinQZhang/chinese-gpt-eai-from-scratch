"""Build a source-balanced, decontaminated Chinese causal-LM token stream."""
import argparse
import bz2
import hashlib
import itertools
import json
import math
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
DATA = ROOT / "data"
GENERAL = DATA / "general"
CACHE = GENERAL / "clean_sources"
WIKIPEDIA = "wikipedia"
BOOKS = "wikibooks"
NEWS = "wikinews"
LITERATURE = "wikisource"
VOYAGE = "wikivoyage"
SNAPSHOT = "20261101"
WIKI_REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
VOCAB = 8192
SPECIAL = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
ORDER = [VOYAGE, LITERATURE, BOOKS, NEWS, WIKIPEDIA]
HAN = re.compile(r"[\u3400-\u9fff]")
FORMAT = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
NORMAL = re.compile(r"[\W_]+", re.UNICODE)
EXCLUDE = re.compile(
    r"武器|爆炸物|槍械|枪械|炸藥|炸药|病毒培養|病毒培养|生物武器|漏洞利用|軍事|军事|"
    r"步槍|步枪|導彈|导弹|毒素|爆破|勒索軟體|勒索软件"
)
RESERVED = re.compile(r"机器人|機器人|具身智能|强化学习|強化學習|SLAM|模仿学习|模仿學習|ROS\s*2|LeRobot|自主导航|自主導航", re.I)
BOILERPLATE = re.compile(
    r"^(參考資料|参考资料|参考文献|參考文獻|外部链接|外部連結|延伸閱讀|延伸阅读|参见|參見|"
    r"相關條目|相关条目|来源|來源|图片|圖片|相關新聞|相关新闻|版权|版權|注释|註釋)\s*[：:]?$"
)
NONFREE = re.compile(r"\{\{\s*(copyvio|copyviol|fair use|non-free|非自由|合理使用|著作權侵犯|侵權|版权侵犯|版權侵犯)\b", re.I)
SENTENCES = re.compile(r"[。！？!?；;]+|\n+")
WIKIMEDIA_TERMS = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"
META = {
    WIKIPEDIA: dict(genre="encyclopedia", license="CC BY-SA 3.0 / GFDL per 20231101 dataset card",
        license_url=f"https://huggingface.co/datasets/wikimedia/wikipedia/blob/{WIKI_REV}/README.md",
        revision=WIKI_REV),
    BOOKS: dict(genre="textbook", license="CC BY-SA 4.0 / GFDL subject to Wikibooks exceptions",
        license_url="https://en.wikibooks.org/wiki/Wikibooks:Copyrights", revision=SNAPSHOT),
    NEWS: dict(genre="news", license="CC BY 4.0 (Chinese Wikinews, prior CC BY 2.5)",
        license_url="https://zh.wikinews.org/wiki/Wikinews:版权信息", revision=SNAPSHOT),
    LITERATURE: dict(genre="premodern literature and history",
        license="Public-domain historical original; Wikimedia editorial contribution CC BY-SA 4.0/GFDL",
        license_url="https://zh.wikisource.org/wiki/Wikisource:版权信息/全文", revision="per-page pinned revision"),
    VOYAGE: dict(genre="travel guide", license="CC BY-SA 4.0 subject to Wikivoyage exceptions",
        license_url="https://en.wikivoyage.org/wiki/Wikivoyage:Copyleft", revision=SNAPSHOT),
}
PEDAGOGY = """
Only text in namespace 0 and pinned snapshots is used. Source and page-level attribution
are retained. Broad general sources can mention technical topics outside the title filter.
A fresh source-level holdout evaluates travel writing, not training on another wiki mirror.
Paragraph and sentence exact deduplication plus anchored document containment filters reduce
leakage. Candidate anchors do not guarantee detection of translation, paraphrase, or every near duplicate.
""".strip()


def hash_file(path, name="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, name).hexdigest()


def key(text):
    return hashlib.blake2b(text.encode(), digest_size=12).digest()


def norm(text):
    return NORMAL.sub("", text).casefold()


def atomic_json(path, contents):
    pending = path.with_name(path.name + ".part")
    pending.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def row_dict(source, title, text, page_id, url):
    return dict(id=f"{source}:{page_id}", source=source, title=title, url=url,
                license=META[source]["license"], revision=META[source]["revision"], text=text)


def strip_wikitext(text):
    text = re.sub(r"<!--.*?-->|<ref\b[^>]*>.*?</ref\s*>|<ref\b[^>]*/\s*>|\{\|.*?\|\}", " ", text, flags=re.I | re.S)
    for _ in range(8):
        cleaned = re.sub(r"\{\{[^{}]*\}\}", " ", text)
        if cleaned == text:
            break
        text = cleaned
    text = re.sub(r"\[\[(?:File|Image|Category|文件|檔案|圖像|图像|分类|分類):[^][]*\]\]", " ", text, flags=re.I)
    for _ in range(3):
        text = re.sub(r"\[\[([^][]*)\]\]", lambda m: m[1].rsplit("|", 1)[-1], text)
    text = re.sub(r"\[(?:https?://|//)\S+(?:\s+([^]]*))?\]", lambda m:m[1] or "", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"</?[a-zA-Z][^>\n]{0,280}>", " ", text)
    return re.sub(r"-\{[^{}]*\}-", "", text)


def make_text(raw, wiki_markup):
    raw = unicodedata.normalize("NFKC", raw[:24000]).replace("\r", "")
    if wiki_markup:
        raw = strip_wikitext(raw)
    raw = FORMAT.sub("", raw)
    raw = re.sub(r"https?://\S+", "", raw)
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"\s+", " ", line.strip(" \t!#*=-;:")).strip()
        if BOILERPLATE.fullmatch(line):
            break
        if len(line) < 14 or len(HAN.findall(line)) < max(6, len(line) * .22):
            continue
        if "\ufffd" in line or line.startswith(("|", "{{", "[[")) or EXCLUDE.search(line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    return text if len(text) >= 90 and len(HAN.findall(text)) >= 50 else ""


def verify_wiki(path):
    sources = json.loads((PROJECT / "data/manifests/wiki_files.json").read_text(encoding="utf-8"))
    expected = {Path(r["path"]).name:r for r in sources}
    info = expected[path.name]
    assert path.stat().st_size == info["size"], path
    sha = hash_file(path)
    assert sha == info["lfs"]["oid"], path
    return dict(file=path.name, sha256=sha, bytes=path.stat().st_size,
                url=f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{WIKI_REV}/{info['path']}")


def wikipedia_rows(cap_chars, provenance, stats):
    paths = sorted((PROJECT / "data/raw").glob("train-*-of-00006.parquet"))
    if len(paths) != 6:
        raise ValueError(f"Expected six pinned Wikipedia shards, got {len(paths)}")
    caps = Counter()
    for path in paths:
        provenance.append(verify_wiki(path))
    for group in range(231):
        # Stride around the shard before scanning its next contiguous row group.
        index = (group * 77 + group // 3) % 231
        for path in paths:
            if caps[path.name] >= cap_chars:
                continue
            source = pq.ParquetFile(path)
            for batch in source.iter_batches(batch_size=250, row_groups=[index], columns=["id", "title", "url", "text"]):
                for raw in batch.to_pylist():
                    stats["seen:" + path.name] += 1
                    title = raw["title"]
                    if EXCLUDE.search(title) or RESERVED.search(title):
                        continue
                    text = make_text(raw["text"], False)
                    if not text:
                        continue
                    caps[path.name] += len(text)
                    stats["accepted:" + path.name] += 1
                    yield row_dict(WIKIPEDIA, title, text, raw["id"], raw["url"])
                    if caps[path.name] >= cap_chars:
                        break
                if caps[path.name] >= cap_chars:
                    break
        if len(caps) == len(paths) and min(caps.values()) >= cap_chars:
            break


def wikimedia_rows(source, provenance, stats):
    project = "zh" + source
    filename = f"{project}-{SNAPSHOT}-pages-articles.xml.bz2"
    path = GENERAL / "raw" / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    sums = GENERAL / "raw" / f"{project}-{SNAPSHOT}-sha1sums.txt"
    expected = {fields[1]:fields[0] for line in sums.read_text().splitlines() if len(fields := line.split()) == 2}
    sha1 = hash_file(path, "sha1")
    if sha1 != expected[filename]:
        raise ValueError(f"SHA-1 changed for {filename}")
    remote = f"https://dumps.wikimedia.org/{project}/{SNAPSHOT}"
    provenance.append(dict(file=filename, sha256=hash_file(path), sha1=sha1, bytes=path.stat().st_size,
                           url=f"{remote}/{filename}", checksums=f"{remote}/{sums.name}"))
    with bz2.open(path, "rb") as archive:
        stream = ET.iterparse(archive, events=("start", "end"))
        root = next(stream)[1]
        ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
        for evt, page in stream:
            if evt != "end" or page.tag != ns + "page":
                continue
            try:
                stats["xml_pages"] += 1
                if page.findtext(ns + "ns") != "0" or page.find(ns + "redirect") is not None:
                    continue
                title = page.findtext(ns + "title", "")
                orig = page.findtext(f"{ns}revision/{ns}text", "")
                if EXCLUDE.search(title) or RESERVED.search(title) or NONFREE.search(orig):
                    continue
                text = make_text(orig, True)
                if not text:
                    continue
                rev = page.findtext(f"{ns}revision/{ns}id")
                page_id = page.findtext(ns + "id")
                url = f"https://zh.{source}.org/w/index.php?oldid={rev}" if rev else f"https://zh.{source}.org/wiki/{quote(title.replace(' ', '_'))}"
                stats["clean_ns0_pages"] += 1
                yield row_dict(source, title, text, page_id, url)
            finally:
                root.clear()


def wikisource_rows(provenance, stats):
    raw = GENERAL / "raw/wikisource.revisions.jsonl"
    evidence = json.loads((GENERAL / "raw/wikisource.provenance.json").read_text(encoding="utf-8"))
    if hash_file(raw) != evidence["raw_sha256"]:
        raise ValueError("Wikisource archival SHA-256 mismatch")
    provenance.append(evidence)
    for r in rows(raw):
        stats["revisions_seen"] += 1
        if hashlib.sha256(r["raw_text"].encode()).hexdigest() != r["raw_sha256"]:
            raise ValueError(f"Revision changed: {r['revid']}")
        text = make_text(r["raw_text"], True)
        if not text:
            continue
        stats["revisions_clean"] += 1
        cleaned = row_dict(LITERATURE, r["title"], text, r["page_id"], r["original_url"])
        cleaned.update(revision=r["revid"], fixed_split=r["fixed_split"],
                       work=r["work"], original_publication=r["original_publication"],
                       author=r["traditional_attribution"])
        yield cleaned


def scan(source, cap):
    CACHE.mkdir(parents=True, exist_ok=True)
    final = CACHE / f"{source}.jsonl"
    provenance_file = CACHE / f"{source}.json"
    if final.exists() and provenance_file.exists():
        print("using existing scan", source, flush=True)
        return
    provenance, stats = [], Counter()
    if source == WIKIPEDIA:
        generator = wikipedia_rows(cap, provenance, stats)
    elif source == LITERATURE:
        generator = wikisource_rows(provenance, stats)
    else:
        generator = wikimedia_rows(source, provenance, stats)
    n = chars = 0
    partial = final.with_suffix(".part")
    with partial.open("w", encoding="utf-8") as out:
        for r in generator:
            out.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
            chars += len(r["text"])
            if n % 25000 == 0:
                print("scan", source, n, chars, flush=True)
    if not n:
        raise ValueError(f"No usable {source} documents")
    partial.replace(final)
    atomic_json(provenance_file, dict(**META[source], provenance=provenance, scan=dict(stats),
                                    clean_before_dedup=n, clean_chars_before_dedup=chars,
                                    wikipedia_cap_chars_per_shard=cap if source == WIKIPEDIA else None))
    print("scan finished", source, n, chars, flush=True)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def split_document(row):
    source = row["source"]
    if source == VOYAGE:
        return "external"
    if source == LITERATURE:
        return row["fixed_split"]
    group_title = row["title"].split("/")[0]
    group = f"{source}:{norm(group_title)}"
    val = int.from_bytes(key("general-course-v1/" + group)[:4], "little") % 100
    return "dev" if val < 6 else ("test" if val < 12 else "train")


class Deduplicator:
    """Drop same documents, repeated clauses and high-overlap anchored copies."""

    def __init__(self):
        self.documents = set()
        self.sentences = set()
        self.search = defaultdict(list)
        self.signatures = []

    def clean(self, original):
        lines = [norm(line) for line in original.splitlines()]
        exact = key("".join(lines))
        if exact in self.documents:
            return "", "exact_document"
        clauses = {key(value) for clause in SENTENCES.split(original) if len(value := norm(clause)) >= 24}
        anchors = set(sorted(clauses)[:8])
        # Detect changed trailing text even when the title changes or one clause is edited.
        for line in itertools.islice((ln for ln in lines if len(ln) >= 46), 2):
            anchors.add(key("prefix:" + line[:38]))
        checked = {i for anchor in anchors for i in self.search.get(anchor, ())}
        for i in checked:
            prev = self.signatures[i]
            shared = len(prev & clauses)
            if min(len(prev), len(clauses)) and shared >= 2 and shared / min(len(prev), len(clauses)) >= .8:
                return "", "near_document"
        kept = []
        staged = set()
        for line in original.splitlines():
            parts = re.split(r"(?<=[。！？!?；;])", line)
            add = []
            for part in parts:
                value = norm(part)
                if len(value) >= 24:
                    fp = key(value)
                    if fp in self.sentences or fp in staged:
                        continue
                    staged.add(fp)
                add.append(part)
            if text := "".join(add).strip():
                kept.append(text)
        clean = "\n".join(kept)
        if len(clean) < 90 or len(clean) < .40 * len(original):
            return "", "near_document_or_short_after_sentence_dedup"
        self.documents.add(exact)
        self.sentences.update(staged)
        if len(clauses) >= 2:
            index = len(self.signatures)
            self.signatures.append(clauses)
            for anchor in anchors:
                self.search[anchor].append(index)
        return clean, None


def curate():
    d = Deduplicator()
    choices = {}
    stats = {}
    for source in ORDER:
        final = CACHE / f"{source}.train.jsonl"
        refs = defaultdict(list)
        counts = Counter()
        f = final.with_suffix(".part")
        with f.open("w", encoding="utf-8") as train:
            for r in rows(CACHE / f"{source}.jsonl"):
                partition = split_document(r)
                if partition != "train" and len(refs[partition]) >= (300 if partition == "external" else 120):
                    counts[f"{partition}_outside_fixed_evaluation_sample"] += 1
                    continue
                clean, reason = d.clean(r["text"])
                if reason:
                    counts[reason] += 1
                    continue
                r["text"] = clean
                counts[f"{partition}_documents"] += 1
                counts[f"{partition}_characters"] += len(clean)
                if partition == "train":
                    train.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    refs[partition].append(r)
        f.replace(final)
        choices[source] = refs
        stats[source] = dict(counts)
        print("curated", source, counts, flush=True)
    for partition in ["dev", "test", "external"]:
        path = GENERAL / f"{partition}.jsonl"
        tmp = path.with_suffix(".part")
        with tmp.open("w", encoding="utf-8") as f:
            for source in ORDER:
                for r in choices[source][partition]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(path)
    return stats


def make_tokenizer():
    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteDecoder()
    used = Counter()
    counts = Counter()
    limits = {WIKIPEDIA: 7_000_000, BOOKS: 3_000_000, NEWS: 3_000_000, LITERATURE: 2_000_000}
    def train_text():
        for source, cap in limits.items():
            for r in rows(CACHE / f"{source}.train.jsonl"):
                text = r["text"]
                used[source] += len(text)
                counts[source] += 1
                yield text
                if used[source] >= cap:
                    break
    tok.train_from_iterator(train_text(), trainer=BpeTrainer(vocab_size=VOCAB, min_frequency=2,
        special_tokens=SPECIAL, initial_alphabet=ByteLevel.alphabet(), show_progress=False))
    if tok.get_vocab_size() != VOCAB or [tok.token_to_id(x) for x in SPECIAL] != [0,1,2,3]:
        raise ValueError("Unexpected tokenizer or special token IDs")
    sample = "模型以冻结词表处理 ROS 2、PID、逆运动学、Jacobian，α² 和繁體中文。\n"
    assert tok.decode(tok.encode(sample).ids) == sample
    final = DATA / "tokenizer.json"
    temp = final.with_name(final.name + ".part")
    tok.save(str(temp))
    temp.replace(final)
    atomic_json(DATA / "tokenizer_manifest.json", dict(kind="train-only byte-level BPE", vocab=VOCAB,
        special_tokens={s:i for i,s in enumerate(SPECIAL)}, document_counts=counts,
        character_counts=used, validation_hashes={p:hash_file(GENERAL / (p + ".jsonl")) for p in ["dev","test","external"]},
        sha256=hash_file(final), roundtrip=sample))
    print("TOKENIZER_READY", hash_file(final), dict(used), flush=True)
    return tok


def encode_source(source, tok, cap):
    result = CACHE / f"{source}.u16"
    info = CACHE / f"{source}.encoded.jsonl"
    data_path = CACHE / f"{source}.train.jsonl"
    n = docs = 0
    with result.open("wb") as out, info.open("w", encoding="utf-8") as log:
        stream = rows(data_path)
        while group := list(itertools.islice(stream, 256)):
            enc = tok.encode_batch([r["text"] for r in group])
            for r, ids in zip(group, enc):
                seq = [1, *ids.ids, 2]
                if n + len(seq) > cap:
                    return n, docs
                np.asarray(seq, dtype="<u2").tofile(out)
                offset = n
                n += len(seq)
                docs += 1
                log.write(json.dumps(dict(id=r["id"], source=source, url=r["url"],
                                          length=len(seq), ends_at=n, offset=offset), ensure_ascii=False) + "\n")
            if docs % 2048 == 0:
                print("encoded", source, docs, n, flush=True)
    return n, docs


def whole_docs(path, quota):
    end = count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["ends_at"] > quota:
                break
            end = r["ends_at"]
            count += 1
    return end, count


def pack(tok, target, stats):
    non_wiki_sources = [BOOKS, NEWS, LITERATURE]
    train_order = non_wiki_sources + [WIKIPEDIA]
    available = {}
    for source in train_order:
        n, count = encode_source(source, tok, target if source != WIKIPEDIA else math.ceil(.65 * target) + 3000)
        available[source] = dict(encoded_tokens=n, encoded_documents=count)
        print("available", source, n, count, flush=True)
    non_wiki = sum(available[s]["encoded_tokens"] for s in non_wiki_sources)
    wiki_upper = (65 * non_wiki + 35) // 35
    if non_wiki >= .35 * target:
        # Spend a capped share on encyclopedia, retaining both genres.
        desired_wiki = min(int(.65 * (target - 2048)), available[WIKIPEDIA]["encoded_tokens"])
        nonwiki_limit = target - desired_wiki
        plan = {s: min(available[s]["encoded_tokens"],
                       round(available[s]["encoded_tokens"] * nonwiki_limit / non_wiki)) for s in non_wiki_sources}
    else:
        plan = {s: available[s]["encoded_tokens"] for s in non_wiki_sources}
        desired_wiki = min(wiki_upper, target-non_wiki, available[WIKIPEDIA]["encoded_tokens"])
    quotas = {s:whole_docs(CACHE / f"{s}.encoded.jsonl", plan[s]) for s in non_wiki_sources}
    non_wiki_selected = sum(quotas[s][0] for s in non_wiki_sources)
    wiki_limit = min((65 * (non_wiki_selected - 1)) // 35, target-non_wiki_selected, desired_wiki)
    quotas[WIKIPEDIA] = whole_docs(CACHE / f"{WIKIPEDIA}.encoded.jsonl", wiki_limit)
    used = sum(value[0] for value in quotas.values())
    if sum(value[0] > 0 for value in quotas.values()) < 3 or used <= 1:
        raise ValueError("Train needs three nonempty distinct genres")
    train_path = GENERAL / "train.u16"
    pending = train_path.with_name(train_path.name + ".part")
    text_list = GENERAL / "train_documents.jsonl"
    text_tmp = text_list.with_name(text_list.name + ".part")
    ranges, start = {}, 0
    with pending.open("wb") as full, text_tmp.open("w", encoding="utf-8") as names:
        for source in train_order:
            kept, count = quotas[source]
            ranges[source] = dict(first_token=start, end_token_exclusive=start+kept, stream_tokens=kept,
                                  eligible_next_token_positions=kept-(1 if start == 0 else 0),
                                  documents=count)
            with (CACHE / f"{source}.u16").open("rb") as tokenfile:
                left = 2 * kept
                while left:
                    block = tokenfile.read(min(4*1024**2, left))
                    if not block:
                        raise IOError(f"Unexpected end in {source} token file")
                    full.write(block)
                    left -= len(block)
            for r in itertools.islice(rows(CACHE / f"{source}.encoded.jsonl"), count):
                r["offset"] += start
                r["ends_at"] += start
                names.write(json.dumps(r, ensure_ascii=False) + "\n")
            start += kept
    share = quotas[WIKIPEDIA][0] / (used - 1)
    if share > .65 or used > target:
        raise AssertionError((share, used, target))
    pending.replace(train_path)
    text_tmp.replace(text_list)
    atomic_json(GENERAL / "train_sources.json", ranges)
    provenance = {s:json.loads((CACHE / f"{s}.json").read_text(encoding="utf-8")) for s in ORDER}
    atomic_json(GENERAL / "manifest.json", dict(
        target_limit=target, stream_tokens=used, unique_prediction_positions=used-1,
        replay_prediction_positions=0, wikipedia_fraction_prediction_positions=share,
        heldout_dataset_documents={p:sum(1 for _ in rows(GENERAL / f"{p}.jsonl")) for p in ("dev","test","external")},
        tokenizer_sha256=hash_file(DATA / "tokenizer.json"), hashes={p.name:hash_file(p)
            for p in [train_path, text_list, *[GENERAL / f"{p}.jsonl" for p in ("dev","test","external")]]},
        source_stats=stats, available_training_after_cleaning=available, training_source_ranges=ranges,
        sources=provenance, train_text_redistribution="Retain per-document attribution and honor its own terms; package excludes upstream texts where unnecessary.",
        format="little endian uint16. Source segments and document BOS/EOS are recorded; training sampler may permute windows.",
        measured_capped_target_shortfall=target-used, policy=PEDAGOGY, wikimedia_terms=WIKIMEDIA_TERMS))
    print("GENERAL_READY", used, ranges, share, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scan", choices=ORDER)
    p.add_argument("--all", action="store_true", help="Scan all then prepare frozen tokenizer and stream")
    p.add_argument("--target", type=int, default=120_000_001)
    p.add_argument("--wikipedia-cap-chars-per-shard", type=int, default=22_000_000)
    a = p.parse_args()
    if a.scan:
        scan(a.scan, a.wikipedia_cap_chars_per_shard)
        return
    if a.all:
        for source in ORDER:
            scan(source, a.wikipedia_cap_chars_per_shard)
    if (GENERAL / "manifest.json").exists():
        raise SystemExit("General corpus complete. Reuse the frozen manifest or choose a new experiment directory.")
    stats = curate()
    tok = make_tokenizer()
    pack(tok, a.target, stats)


if __name__ == "__main__":
    main()
