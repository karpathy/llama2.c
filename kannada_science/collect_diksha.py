"""Collect openly licensed (CC BY 4.0) Kannada science lessons & Q&As from DIKSHA."""

import concurrent.futures
import html
import json
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw_diksha"
OUT_DIR = ROOT / "corpus"

SEARCH_URL = "https://diksha.gov.in/api/content/v1/search"
ALLOWED_LICENSES = {"CC BY 4.0", "CC BY-SA 4.0"}

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
KANNADA_CHAR_RE = re.compile(r"[\u0C80-\u0CFF]")


def clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = TAG_RE.sub(" ", text)
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = unicodedata.normalize("NFC", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def has_kannada(text: str, min_chars: int = 4) -> bool:
    return len(KANNADA_CHAR_RE.findall(text)) >= min_chars


def fetch_catalog() -> list[dict]:
    catalog_path = OUT_DIR / "diksha_catalog.json"
    if catalog_path.exists() and catalog_path.stat().st_size > 0:
        return json.loads(catalog_path.read_text(encoding="utf-8"))

    items = []
    offset = 0
    while True:
        payload = {
            "request": {
                "filters": {
                    "board": ["State (Karnataka)"],
                    "medium": ["Kannada"],
                    "subject": ["Science"],
                    "mimeType": ["application/vnd.ekstep.ecml-archive"],
                },
                "fields": [
                    "name",
                    "identifier",
                    "gradeLevel",
                    "license",
                    "copyright",
                    "artifactUrl",
                    "contentType",
                    "mimeType",
                    "topic",
                ],
                "limit": 100,
                "offset": offset,
            }
        }
        req = urllib.request.Request(
            SEARCH_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
        batch = data.get("result", {}).get("content", [])
        if not batch:
            break
        items.extend(batch)
        total = data.get("result", {}).get("count", 0)
        offset += len(batch)
        if offset >= total:
            break
    return [it for it in items if it.get("license") in ALLOWED_LICENSES and it.get("artifactUrl")]


def download_one(item: dict) -> Path | None:
    ident = item["identifier"]
    url = item["artifactUrl"]
    dest = RAW_DIR / f"{ident}.zip"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest.write_bytes(data)
        return dest
    except Exception:
        return None


def extract_from_json_str(s: str, texts: list[str], qas: list[dict], meta: dict):
    try:
        obj = json.loads(s)
    except Exception:
        return

    def walk(node, in_question: bool = False):
        if isinstance(node, dict):
            # Question unit (MCQ or FTB) — do not walk into wrong options as prose
            if "question" in node and isinstance(node["question"], dict):
                q_raw = clean_html_text(node["question"].get("text", ""))
                ans_text = ""
                is_ftb = "[[" in q_raw and "]]" in q_raw
                if "options" in node and isinstance(node["options"], list):
                    correct = [
                        clean_html_text(opt.get("text", ""))
                        for opt in node["options"]
                        if isinstance(opt, dict) and opt.get("isCorrect")
                    ]
                    if correct:
                        ans_text = "; ".join(c for c in correct if c)
                elif "answer" in node and isinstance(node["answer"], list):
                    ans_text = "; ".join(clean_html_text(str(a)) for a in node["answer"] if a)

                if q_raw and ans_text and has_kannada(q_raw) and has_kannada(ans_text, 2):
                    q_clean = re.sub(r"\[\[.*?\]\]", "____", q_raw)
                    qas.append(
                        {
                            "question": q_clean,
                            "answer": ans_text,
                            "source_id": meta["identifier"],
                            "grade": meta.get("gradeLevel", []),
                            "license": meta.get("license"),
                            "title": meta.get("name", ""),
                        }
                    )
                    # Add verified true facts to prose texts, never false T/F statements or distractors
                    if is_ftb:
                        filled = re.sub(r"\[\[(.*?)\]\]", r"\1", q_raw)
                        filled = WS_RE.sub(" ", filled).strip()
                        if has_kannada(filled, 8):
                            texts.append(filled)
                    elif "ಸರಿ" in ans_text and "ತಪ್ಪು" not in ans_text:
                        if has_kannada(q_clean, 8):
                            texts.append(q_clean)
                return

            # Slide/lesson text blocks (outside question objects)
            if not in_question and "text" in node and isinstance(node["text"], str):
                t = clean_html_text(node["text"])
                if t and has_kannada(t, 6):
                    texts.append(t)

            for k, v in node.items():
                if k == "__cdata" and isinstance(v, str):
                    extract_from_json_str(v, texts, qas, meta)
                elif k in {"question", "options", "answer"}:
                    walk(v, in_question=True)
                else:
                    walk(v, in_question=in_question)
        elif isinstance(node, list):
            for el in node:
                walk(el, in_question=in_question)

    walk(obj)


def parse_zip(item: dict, zpath: Path) -> tuple[list[str], list[dict]]:
    texts: list[str] = []
    qas: list[dict] = []
    try:
        with zipfile.ZipFile(zpath) as zf:
            for name in zf.namelist():
                if name.endswith("index.json"):
                    raw = zf.read(name).decode("utf-8", errors="replace")
                    extract_from_json_str(raw, texts, qas, item)
    except Exception:
        pass
    seen_t = set()
    uniq_t = []
    for t in texts:
        if t not in seen_t:
            seen_t.add(t)
            uniq_t.append(t)
    seen_q = set()
    uniq_qa = []
    for qa in qas:
        key = (qa["question"], qa["answer"])
        if key not in seen_q:
            seen_q.add(key)
            uniq_qa.append(qa)
    return uniq_t, uniq_qa


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = fetch_catalog()
    print(f"Found {len(catalog)} openly licensed ECML items")
    (OUT_DIR / "diksha_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        paths = list(pool.map(download_one, catalog))

    all_docs = []
    all_qas = []
    for item, zpath in zip(catalog, paths):
        if zpath is None:
            continue
        texts, qas = parse_zip(item, zpath)
        if texts:
            all_docs.append(
                {
                    "source_id": item["identifier"],
                    "title": clean_html_text(item.get("name", "")),
                    "grade": item.get("gradeLevel", []),
                    "license": item.get("license"),
                    "url": item.get("artifactUrl"),
                    "texts": texts,
                }
            )
        all_qas.extend(qas)

    (OUT_DIR / "diksha_texts.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in all_docs) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "diksha_qas.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in all_qas) + "\n",
        encoding="utf-8",
    )
    total_chars = sum(sum(len(t) for t in d["texts"]) for d in all_docs)
    print(f"Extracted {len(all_docs)} text documents ({total_chars:,} chars) and {len(all_qas)} Q&A items")


if __name__ == "__main__":
    main()
