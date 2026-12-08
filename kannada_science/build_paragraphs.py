"""Build clean Kannada science paragraph store and cleaned Q&A pool from DIKSHA & Wikipedia."""

import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"

WS_RE = re.compile(r"\s+")
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
BRACKET_RE = re.compile(r"\[\[(.*?)\]\]")

NOISE_PATTERNS = [
    "ಹೊಂದಿಸಿ ಬರೆಯಿರಿ",
    "ಬಿಟ್ಟಸ್ಥಳ",
    "ಬಿಟ್ಟ ಸ್ಥಳ",
    "ಸರಿ ಅಥವಾ ತಪ್ಪು",
    "ಬಹು ಆಯ್ಕೆ",
    "ಒಂದು ವಾಕ್ಯದಲ್ಲಿ ಉತ್ತರಿಸಿ",
    "ಎರಡು ಮೂರು ವಾಕ್ಯ",
    "ಮೂರು ನಾಲ್ಕು ವಾಕ್ಯ",
    "ಘಟಕ ಪರೀಕ್ಷೆ",
    "ಅತಿ ಕಿರು ಉತ್ತರ",
    "ಈ ಕೆಳಗಿನ ಪ್ರಶ್ನೆಗಳಿಗೆ",
    "ಉಲ್ಲೇಖಗಳು",
    "ಬಾಹ್ಯ ಸಂಪರ್ಕಗಳು",
    "ಇವನ್ನೂ ನೋಡಿ",
    "ಕ್ಲಿಕ್ ಮಾಡಿ",
]


def norm(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = unicodedata.normalize("NFC", text)
    text = BRACKET_RE.sub(r"\1", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def is_clean_kannada(text: str, min_chars: int = 40, min_kn_ratio: float = 0.55) -> bool:
    if len(text) < min_chars:
        return False
    for pat in NOISE_PATTERNS:
        if pat in text:
            return False
    kn_count = len(KANNADA_RE.findall(text))
    if kn_count < 20:
        return False
    non_space = len(text.replace(" ", ""))
    return (kn_count / max(1, non_space)) >= min_kn_ratio


def chunk_paragraph(text: str, max_len: int = 550) -> list[str]:
    if len(text) <= max_len:
        return [text]
    sentences = re.split(r"(?<=[.।?!])\s+", text)
    chunks = []
    cur = ""
    for sent in sentences:
        if not sent:
            continue
        if len(cur) + len(sent) + 1 <= max_len:
            cur = (cur + " " + sent).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent[:max_len].strip()
    if cur:
        chunks.append(cur)
    return chunks


def build_paragraphs() -> list[dict]:
    paragraphs = []
    seen = set()

    def add_para(text: str, title: str, source_id: str, license_str: str, origin: str):
        t = norm(text)
        if not is_clean_kannada(t, min_chars=80, min_kn_ratio=0.55):
            return
        if t in seen:
            return
        seen.add(t)
        paragraphs.append(
            {
                "id": f"p_{len(paragraphs):04d}",
                "origin": origin,
                "source_id": source_id,
                "title": norm(title),
                "license": license_str,
                "text": t,
            }
        )

    # 1) DIKSHA CC BY 4.0 texts (group sentences per resource into ~450-char paragraphs)
    diksha_path = CORPUS_DIR / "diksha_texts.jsonl"
    with open(diksha_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            sents = []
            for raw_t in doc.get("texts", []):
                t = norm(raw_t)
                if is_clean_kannada(t, min_chars=35, min_kn_ratio=0.55):
                    if not t.endswith((".", "?", "!", "।")):
                        t += "."
                    sents.append(t)
            buf = ""
            for s in sents:
                if len(buf) + len(s) + 1 <= 500:
                    buf = (buf + " " + s).strip()
                else:
                    add_para(buf, doc.get("title", ""), doc["source_id"], doc.get("license", "CC BY 4.0"), "diksha")
                    buf = s
            if buf:
                add_para(buf, doc.get("title", ""), doc["source_id"], doc.get("license", "CC BY 4.0"), "diksha")

    # 2) Kannada Wikipedia CC BY-SA 4.0 science articles
    wiki_path = CORPUS_DIR / "knwiki_science.jsonl"
    with open(wiki_path, "r", encoding="utf-8") as f:
        for line in f:
            art = json.loads(line)
            for raw_p in art.get("text", "").splitlines():
                raw_p = raw_p.strip()
                if not is_clean_kannada(raw_p, min_chars=80, min_kn_ratio=0.55):
                    continue
                for chunk in chunk_paragraph(raw_p, max_len=550):
                    add_para(chunk, art.get("title", ""), art["source_id"], art.get("license", "CC BY-SA 4.0"), "knwiki")

    return paragraphs


def clean_diksha_qas() -> list[dict]:
    qa_path = CORPUS_DIR / "diksha_qas.jsonl"
    cleaned = []
    seen = set()
    with open(qa_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            q = norm(item.get("question", ""))
            a = norm(item.get("answer", ""))
            if not q or not a:
                continue
            # Filter noisy MCQ-dependent fragments like "ಇವುಗಳಲ್ಲಿ ..." without context
            if q.startswith(("ಇವುಗಳಲ್ಲಿ", "ಕೆಳಗಿನವುಗಳಲ್ಲಿ", "ಈ ಕೆಳಗಿನ")) and "____" not in q:
                continue
            if len(KANNADA_RE.findall(q)) < 10 or len(KANNADA_RE.findall(a)) < 2:
                continue
            key = (q, a)
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(
                {
                    "question": q,
                    "answer": a,
                    "source_id": item.get("source_id", ""),
                    "grade": item.get("grade", []),
                    "title": norm(item.get("title", "")),
                    "license": item.get("license", "CC BY 4.0"),
                    "origin": "diksha_qa",
                }
            )
    return cleaned


def main():
    paragraphs = build_paragraphs()
    (CORPUS_DIR / "paragraphs.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in paragraphs) + "\n",
        encoding="utf-8",
    )
    qas = clean_diksha_qas()
    (CORPUS_DIR / "diksha_qas_clean.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in qas) + "\n",
        encoding="utf-8",
    )
    total_chars = sum(len(p["text"]) for p in paragraphs)
    diksha_p = sum(1 for p in paragraphs if p["origin"] == "diksha")
    wiki_p = sum(1 for p in paragraphs if p["origin"] == "knwiki")
    print(f"Built {len(paragraphs)} clean paragraphs ({total_chars:,} chars): {diksha_p} DIKSHA + {wiki_p} knwiki")
    print(f"Cleaned DIKSHA Q&As: {len(qas)}")


if __name__ == "__main__":
    main()
