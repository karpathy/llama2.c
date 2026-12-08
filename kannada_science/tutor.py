"""
Offline Kannada Science Tutor CLI:
Retrieves the most relevant CC-BY/CC-BY-SA textbook paragraph using TF-IDF hybrid search,
then runs local CPU inference using llama2.c's compiled ./run (or ./runq) C binary.
"""

import argparse
import subprocess
import sys
import unicodedata
from pathlib import Path

from retriever import KannadaRetriever

ROOT = Path(__file__).resolve().parent
LLAMA2_C_ROOT = ROOT.parent
CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"


def ask(
    question: str,
    retriever: KannadaRetriever,
    use_quantized: bool = False,
    temperature: float = 0.2,
    steps: int = 256,
) -> dict:
    top_hits = retriever.retrieve(question, top_k=1)
    para, score = top_hits[0]
    prompt = f"ಪಠ್ಯ: {para['text']}\nಪ್ರಶ್ನೆ: {question}\nಉತ್ತರ:"

    bin_path = LLAMA2_C_ROOT / ("runq" if use_quantized else "run")
    model_path = OUT_DIR / ("model_q80.bin" if use_quantized else "model.bin")
    tok_path = DATA_DIR / "tok4096.bin"

    cmd = [
        str(bin_path),
        str(model_path),
        "-z",
        str(tok_path),
        "-t",
        str(temperature),
        "-s",
        "42",
        "-n",
        str(steps),
        "-i",
        prompt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = unicodedata.normalize("NFC", res.stdout)
    ans = out.split("ಉತ್ತರ:", 1)[1] if "ಉತ್ತರ:" in out else out
    for stop_tok in ["\nಪಠ್ಯ:", "\nಪ್ರಶ್ನೆ:", "ಪಠ್ಯ:", "ಪ್ರಶ್ನೆ:"]:
        if stop_tok in ans:
            ans = ans.split(stop_tok, 1)[0]
    return {
        "question": question,
        "paragraph_id": para["id"],
        "paragraph_title": para["title"],
        "paragraph_license": para["license"],
        "paragraph_text": para["text"],
        "retrieval_score": round(score, 4),
        "answer": " ".join(ans.split()),
    }


def main():
    parser = argparse.ArgumentParser(description="Offline Kannada Science Tutor (llama2.c)")
    parser.add_argument("-q", "--question", type=str, help="Single question in Kannada")
    parser.add_argument("--quantized", action="store_true", help="Use int8 ./runq + model_q80.bin")
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    args = parser.parse_args()

    retriever = KannadaRetriever.from_jsonl(CORPUS_DIR / "paragraphs.jsonl")

    if args.question:
        res = ask(args.question, retriever, use_quantized=args.quantized, temperature=args.temperature)
        print(f"[Retrieved {res['paragraph_id']} | {res['paragraph_title']} ({res['paragraph_license']}) | score={res['retrieval_score']}]")
        print(f"ಪಠ್ಯ: {res['paragraph_text']}")
        print(f"ಉತ್ತರ: {res['answer']}")
        return

    print("Offline Kannada Science Tutor ready (type 'exit' to quit).")
    while True:
        try:
            q = input("\nಪ್ರಶ್ನೆ: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = ask(q, retriever, use_quantized=args.quantized, temperature=args.temperature)
        print(f"[ಆಧಾರ: {res['paragraph_title']} ({res['paragraph_license']})]")
        print(f"ಉತ್ತರ: {res['answer']}")


if __name__ == "__main__":
    main()
