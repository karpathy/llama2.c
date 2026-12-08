"""Collect openly licensed (CC BY-SA 4.0) Kannada science articles from Kannada Wikipedia & Wikisource."""

import concurrent.futures
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "corpus"

WS_RE = re.compile(r"[ \t]+")
KANNADA_CHAR_RE = re.compile(r"[\u0C80-\u0CFF]")

# Topics directly aligned with Karnataka State Class 6-10 Science curriculum
WIKI_TOPICS = [
    "ವಿಜ್ಞಾನ",
    "ಜೀವಕೋಶ",
    "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ",
    "ಆಮ್ಲ",
    "ಪ್ರತ್ಯಾಮ್ಲ",
    "ಲವಣ",
    "ವಿದ್ಯುಚ್ಛಕ್ತಿ",
    "ವಿದ್ಯುತ್ ಪ್ರವಾಹ",
    "ಕಾಂತತ್ವ",
    "ಬೆಳಕು",
    "ಪ್ರತಿಫಲನ",
    "ವಕ್ರೀಭವನ",
    "ಶಬ್ದ",
    "ಬಲ",
    "ಚಲನೆ",
    "ಗುರುತ್ವಾಕರ್ಷಣೆ",
    "ಘರ್ಷಣೆ",
    "ಒತ್ತಡ",
    "ಶಕ್ತಿ",
    "ತಾಪ",
    "ಉಷ್ಣ",
    "ಉಸಿರಾಟ",
    "ಜೀರ್ಣಕ್ರಿಯೆ",
    "ರಕ್ತ ಪರಿಚಲನೆ",
    "ಹೃದಯ",
    "ಮೆದುಳು",
    "ಮೂತ್ರಪಿಂಡ",
    "ಕಣ್ಣು",
    "ಕಿವಿ",
    "ಪರಮಾಣು",
    "ಅಣು",
    "ಧಾತು",
    "ಸಂಯುಕ್ತ",
    "ಆವರ್ತಕ ಕೋಷ್ಟಕ",
    "ಲೋಹ",
    "ಅಲೋಹ",
    "ಇಂಗಾಲ",
    "ಆಮ್ಲಜನಕ",
    "ಜಲಜನಕ",
    "ಸಾರಜನಕ",
    "ನೀರು",
    "ವಾಯುಮಂಡಲ",
    "ಗಾಳಿ",
    "ಮಣ್ಣು",
    "ಸೌರವ್ಯೂಹ",
    "ಭೂಮಿ",
    "ಸೂರ್ಯ",
    "ಚಂದ್ರ",
    "ಗ್ರಹಣ",
    "ಸಂತಾನೋತ್ಪತ್ತಿ",
    "ಪರಾಗಸ್ಪರ್ಶ",
    "ಸೂಕ್ಷ್ಮಜೀವಿ",
    "ಬ್ಯಾಕ್ಟೀರಿಯಾ",
    "ವೈರಸ್",
    "ಪರಿಸರ",
    "ಪರಿಸರ ವ್ಯವಸ್ಥೆ",
    "ಮಾಲಿನ್ಯ",
    "ಜಾಗತಿಕ ತಾಪಮಾನ",
    "ಕಲ್ಲಿದ್ದಲು",
    "ಪೆಟ್ರೋಲಿಯಂ",
    "ನವೀಕರಿಸಬಹುದಾದ ಶಕ್ತಿ",
    "ಸೌರಶಕ್ತಿ",
    "ರಾಸಾಯನಿಕ ಕ್ರಿಯೆ",
    "ವಿಟಮಿನ್",
    "ಪ್ರೋಟೀನ್",
    "ಕಾರ್ಬೋಹೈಡ್ರೇಟ್",
    "ಮಸೂರ",
    "ದರ್ಪಣ",
    "ವಿದ್ಯುತ್ಕಾಂತ",
    "ಆನುವಂಶೀಯತೆ",
    "ಡಿಎನ್ಎ",
    "ವಿಕಾಸವಾದ",
    "ಭೂಕಂಪ",
]


def clean_text(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.splitlines():
        line = WS_RE.sub(" ", line).strip()
        # Skip section header markers like == ... == if empty or reference sections
        if not line:
            continue
        if line.startswith("==") and line.endswith("=="):
            hdr = line.strip("= ").strip()
            if hdr in {"ಉಲ್ಲೇಖಗಳು", "ಬಾಹ್ಯ ಸಂಪರ್ಕಗಳು", "ಇವನ್ನೂ ನೋಡಿ", "ಆಕರಗಳು", "ಟಿಪ್ಪಣಿಗಳು"}:
                break
            lines.append(hdr)
        else:
            lines.append(line)
    return "\n".join(lines)


def fetch_wiki_article(title: str) -> dict | None:
    import time
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
            "format": "json",
        }
    )
    url = f"https://kn.wikipedia.org/w/api.php?{params}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "KannadaScienceTutorBot/1.0 (educational-open-research)"}
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.load(resp)
            pages = data.get("query", {}).get("pages", {})
            for pid, page in pages.items():
                if int(pid) < 0:
                    return None
                extract = clean_text(page.get("extract", ""))
                if len(KANNADA_CHAR_RE.findall(extract)) < 150:
                    return None
                return {
                    "source_id": f"knwiki_{pid}",
                    "title": page.get("title", title),
                    "license": "CC BY-SA 4.0",
                    "url": page.get("fullurl", f"https://kn.wikipedia.org/wiki/{urllib.parse.quote(title)}"),
                    "text": extract,
                }
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def main():
    import time
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    articles = []
    for t in WIKI_TOPICS:
        res = fetch_wiki_article(t)
        if res is not None:
            articles.append(res)
        time.sleep(0.1)
    # Deduplicate by source_id
    seen = set()
    uniq = []
    for a in articles:
        if a["source_id"] not in seen:
            seen.add(a["source_id"])
            uniq.append(a)
    out_path = OUT_DIR / "knwiki_science.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(a, ensure_ascii=False) for a in uniq) + "\n",
        encoding="utf-8",
    )
    total_chars = sum(len(a["text"]) for a in uniq)
    print(f"Collected {len(uniq)} Kannada Wikipedia science articles ({total_chars:,} chars)")


if __name__ == "__main__":
    main()
