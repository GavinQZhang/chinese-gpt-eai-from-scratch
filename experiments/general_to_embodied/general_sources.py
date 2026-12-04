"""Acquire specific premodern Chinese Wikisource works using pinned MediaWiki revision IDs."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import re
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SOURCE = "https://zh.wikisource.org/w/api.php"
POLICY = "https://zh.wikisource.org/wiki/Wikisource:版权信息/全文"
TARGET = Path(__file__).resolve().parent / "data/general/raw"
WORKS = [
    ("紅樓夢", "前八十回署曹雪芹", "1791年程甲本首次印行，取前八十回", "train", r"第0(?:[0-7][0-9]|80)回", "第"),
    ("三國演義", "羅貫中", "1522年已見嘉靖刊本", "train", r"第[0-9]{3}回", "第"),
    ("西遊記", "吳承恩", "1592年世德堂刊本", "train", r"第[0-9]{3}回", "第"),
    ("資治通鑑", "司馬光", "1084年成書", "train", r"卷[0-9]{3}", "卷"),
    ("史記", "司馬遷", "西漢古籍", "train", r"卷[0-9]{3}", "卷"),
    ("古文觀止", "吳楚材、吳調侯編", "1695年刊行", "dev", r"卷[0-9]+", "卷"),
    ("論語", "孔子弟子及再傳弟子編", "先秦古籍", "test", r".+(篇|第[一二三四五六七八九十]+)", ""),
]
UNLICENSED = re.compile(r"\{\{\s*(?:Copyvio|Copyright violation|Non-free|侵權|版权侵犯|版權侵犯|合理使用)", re.I)


def api(**params):
    params.update(action="query", format="json", formatversion=2, maxlag=5)
    req = Request(SOURCE + "?" + urlencode(params),
                  headers={"User-Agent": "ChineseTextGPT/1.0 (educational corpus; provenance retained)"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=35) as res:
                result = json.load(res)
            if "error" not in result:
                return result
            if result["error"].get("code") != "maxlag":
                raise ValueError(result["error"])
        except HTTPError as exc:
            if attempt == 3:
                raise
            if exc.code == 429:
                delay = exc.headers.get("Retry-After", "")
                time.sleep(max(15, int(delay)) if delay.isdigit() else 30)
                continue
        except (TimeoutError, URLError):
            if attempt == 3:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("MediaWiki repeatedly deferred the request")


def grouped(ids, width=18):
    return [ids[i:i+width] for i in range(0, len(ids), width)]


def discover(work):
    title, author, date, split, suffix, prefix = work
    result = api(list="allpages", apnamespace=0, aplimit=500, apprefix=title+"/"+prefix,
                 apfilterredir="nonredirects")
    assert "continue" not in result, title
    pages = [p for p in result["query"]["allpages"] if re.fullmatch(suffix, p["title"].split("/",1)[1])]
    return dict(title=title, traditional_attribution=author, original_publication=date, split=split,
                count=len(pages), pages=pages, edition_policy="Wiki transcriptions from named historical works",
                availability="selected originals" if pages else "no qualifying nonredirect chapter under verified prefix")


def revisions(ids):
    result = api(pageids="|".join(str(i) for i in ids), prop="revisions",
                 rvslots="main", rvprop="ids|timestamp|content")
    for page in result["query"]["pages"]:
        for rev in page.get("revisions", ()):
            text = rev["slots"]["main"]["content"]
            if not UNLICENSED.search(text):
                yield dict(title=page["title"], raw_text=text, page_id=page["pageid"], revid=rev["revid"],
                           timestamp=rev["timestamp"], original_url=f"https://zh.wikisource.org/w/index.php?oldid={rev['revid']}",
                           raw_sha256=hashlib.sha256(text.encode()).hexdigest())


def freeze_partial():
    """Commit successfully retrieved and verified rows after upstream interruption."""
    raw = TARGET/"wikisource.revisions.jsonl"
    audit = TARGET/"wikisource.provenance.json"
    if raw.is_file() or audit.is_file():
        raise FileExistsError("Refusing to replace a frozen Wikisource input")
    partial = raw.with_suffix(".part")
    records = []
    with partial.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            assert r["source_policy"] == POLICY
            assert hashlib.sha256(r["raw_text"].encode()).hexdigest() == r["raw_sha256"]
            assert r["original_url"] == f"https://zh.wikisource.org/w/index.php?oldid={r['revid']}"
            work = next(w for w in WORKS if w[0] == r["work"])
            assert r["title"].startswith(work[0]+"/") and re.fullmatch(work[4], r["title"].split("/",1)[1])
            records.append(r)
    if not records or len({r["revid"] for r in records}) != len(records):
        raise ValueError("Empty or repeated interrupted records")
    publish(raw, audit, partial, dict(endpoint=SOURCE, policy=POLICY,
        revisions_acquired=len(records), complete=False,
        actual_works=sorted({r["work"] for r in records}),
        requested_works=[dict(title=w[0], author=w[1], publication=w[2], split=w[3]) for w in WORKS],
        excluded="The public revision endpoint returned HTTP 429 after the first successful batch. "
        "The frozen input preserves the verified, completed batch. Other chapters and the 10 GiB mixed-rights dump stay unused."))


def publish(raw, audit, partial, details):
    partial.replace(raw)
    with raw.open("rb") as f:
        details["raw_sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
    audit_tmp = audit.with_suffix(".part")
    audit_tmp.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    audit_tmp.replace(audit)
    print("WIKISOURCE_READY",details["revisions_acquired"],flush=True)


def fetch():
    TARGET.mkdir(parents=True, exist_ok=True)
    raw = TARGET/"wikisource.revisions.jsonl"
    audit = TARGET/"wikisource.provenance.json"
    if audit.is_file() and raw.is_file():
        return
    with ThreadPoolExecutor(4) as pool:
        works = list(pool.map(discover, WORKS))
        metadata = {p["pageid"]:work for work in works for p in work["pages"]}
        if not metadata:
            raise ValueError("No qualifying historic Wikisource chapters")
        print("WIKISOURCE_DISCOVERED",[(w["title"],w["count"]) for w in works],flush=True)
        n = 0
        p = raw.with_suffix(".part")
        with p.open("w", encoding="utf-8") as f:
            for result in pool.map(lambda i:list(revisions(i)), grouped(list(metadata))):
                for row in result:
                    work = metadata[row["page_id"]]
                    row.update(work=work["title"], fixed_split=work["split"],
                        license="Public-domain original; Wikimedia editorial contribution CC BY-SA 4.0/GFDL",
                        source_policy=POLICY, original_publication=work["original_publication"],
                        traditional_attribution=work["traditional_attribution"])
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
                    n += 1
    publish(raw, audit, p, dict(endpoint=SOURCE, policy=POLICY, pages_discovered=len(metadata),
        revisions_acquired=n, complete=True,
        works=[{k:v for k,v in w.items() if k!="pages"} for w in works],
        excluded="Entire Wikimedia dump not downloaded (approx. 10 GiB and includes mixed-rights material). "
                 "For acquired pages keep only nonredirect historical-work chapters with no explicit copyright/non-free marker."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-partial", action="store_true")
    freeze_partial() if parser.parse_args().freeze_partial else fetch()
