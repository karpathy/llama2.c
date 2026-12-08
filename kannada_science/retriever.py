"""Offline Kannada TF-IDF hybrid (word + char n-gram) paragraph retriever."""

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

KANNADA_STOPWORDS = {
    "ಮತ್ತು",
    "ಅಥವಾ",
    "ಆದರೆ",
    "ಏಕೆ",
    "ಏನು",
    "ಯಾವ",
    "ಯಾವುದು",
    "ಹೇಗೆ",
    "ಎಷ್ಟು",
    "ಎಲ್ಲಿ",
    "ಯಾರು",
    "ಎಂದು",
    "ಎಂದರೆ",
    "ಎಂದರೇನು",
    "ಎನ್ನುವರು",
    "ಎನ್ನುತ್ತಾರೆ",
    "ಕರೆಯುತ್ತಾರೆ",
    "ಇದೆ",
    "ಇವೆ",
    "ಆಗಿದೆ",
    "ಆಗುತ್ತದೆ",
    "ಮಾಡುತ್ತದೆ",
    "ತಿಳಿಸಿ",
    "ವಿವರಿಸಿ",
    "ಹೆಸರಿಸಿ",
    "ಒಂದು",
    "ಈ",
    "ಆ",
    "ಅದು",
    "ಇದು",
    "ಅವು",
    "ಇವು",
    "ಬಗ್ಗೆ",
    "ಮೂಲಕ",
    "ನಡುವೆ",
}

TOKEN_RE = re.compile(r"[\u0C80-\u0CFFa-zA-Z0-9]+")


def normalize_kn(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")
    return unicodedata.normalize("NFC", text).lower()


def extract_features(text: str) -> Counter:
    t = normalize_kn(text)
    words = [w for w in TOKEN_RE.findall(t) if w not in KANNADA_STOPWORDS and len(w) >= 2]
    feats = Counter()
    for w in words:
        feats[f"w:{w}"] += 2.0  # exact word match weighted higher
        # Character 4-grams handle Kannada agglutinative suffixes cleanly
        if len(w) >= 4:
            for i in range(len(w) - 3):
                feats[f"c:{w[i:i+4]}"] += 0.5
        elif len(w) >= 3:
            feats[f"c:{w}"] += 0.5
    return feats


class KannadaRetriever:
    def __init__(self, paragraphs: list[dict]):
        self.paragraphs = paragraphs
        self.vocab: dict[str, int] = {}
        df = Counter()
        doc_feats = []
        for p in paragraphs:
            text = f"{p.get('title', '')} {p.get('text', '')}"
            f = extract_features(text)
            doc_feats.append(f)
            for k in f:
                df[k] += 1

        n_docs = len(paragraphs)
        # Keep features appearing in at least 1 doc and <= 50% of docs
        self.idf = {}
        for k, count in df.items():
            if count <= n_docs * 0.5:
                self.vocab[k] = len(self.vocab)
                self.idf[k] = math.log((n_docs + 1) / (count + 1)) + 1.0

        self.matrix = np.zeros((n_docs, len(self.vocab)), dtype=np.float32)
        for row, f in enumerate(doc_feats):
            for k, tf in f.items():
                col = self.vocab.get(k)
                if col is not None:
                    self.matrix[row, col] = (1.0 + math.log(tf)) * self.idf[k]
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix /= norms

    @classmethod
    def from_jsonl(cls, path: Path) -> "KannadaRetriever":
        paragraphs = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(paragraphs)

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[dict, float]]:
        f = extract_features(query)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for k, tf in f.items():
            col = self.vocab.get(k)
            if col is not None:
                q_vec[col] = (1.0 + math.log(tf)) * self.idf[k]
        norm = float(np.linalg.norm(q_vec))
        if norm > 0:
            q_vec /= norm
        scores = self.matrix @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.paragraphs[int(i)], float(scores[int(i)])) for i in top_idx]
