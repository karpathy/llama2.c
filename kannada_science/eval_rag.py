"""
Evaluate the trained llama2.c Kannada science model (via compiled C ./run binary)
on the 50 held-out Kannada science questions under three settings:
1. No-retrieval baseline (Question only)
2. RAG (Top-1 TF-IDF retrieved paragraph + Question)
3. Oracle-context (Gold paragraph + Question)
"""

import json
import re
import subprocess
import time
import unicodedata
from collections import Counter
from pathlib import Path

from retriever import KannadaRetriever, normalize_kn

ROOT = Path(__file__).resolve().parent
LLAMA2_C_ROOT = ROOT.parent
CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"

RUN_BIN = LLAMA2_C_ROOT / "run"
MODEL_BIN = OUT_DIR / "model.bin"
TOK_BIN = DATA_DIR / "tok4096.bin"


def run_c_inference(prompt: str, temperature: float = 0.0, steps: int = 256) -> tuple[str, float]:
    cmd = [
        str(RUN_BIN),
        str(MODEL_BIN),
        "-z",
        str(TOK_BIN),
        "-t",
        str(temperature),
        "-s",
        "42",
        "-n",
        str(steps),
        "-i",
        prompt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if res.returncode != 0:
        return "", 0.0

    out = unicodedata.normalize("NFC", res.stdout)
    # ./run prints the prompt followed by generated continuation
    if "ಉತ್ತರ:" in out:
        ans = out.split("ಉತ್ತರ:", 1)[1]
    elif out.startswith(prompt):
        ans = out[len(prompt):]
    else:
        ans = out

    # Stop at any boundary marker if model starts a new block
    for stop_tok in ["\nಪಠ್ಯ:", "\nಪ್ರಶ್ನೆ:", "ಪಠ್ಯ:", "ಪ್ರಶ್ನೆ:"]:
        if stop_tok in ans:
            ans = ans.split(stop_tok, 1)[0]
    ans = re.sub(r"\s+", " ", ans).strip()

    tok_s = 0.0
    m = re.search(r"achieved tok/s:\s*([0-9.]+)", res.stderr)
    if m:
        tok_s = float(m.group(1))
    return ans, tok_s


def tokenize_words(text: str) -> list[str]:
    t = normalize_kn(text)
    return re.findall(r"[\u0C80-\u0CFFa-zA-Z0-9]+", t)


def token_f1(pred: str, ref: str) -> float:
    p_toks = tokenize_words(pred)
    r_toks = tokenize_words(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = Counter(p_toks) & Counter(r_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def char_ngram_f1(pred: str, ref: str, n: int = 3) -> float:
    p = normalize_kn(pred).replace(" ", "")
    r = normalize_kn(ref).replace(" ", "")
    if len(p) < n or len(r) < n:
        return 1.0 if p == r and p else 0.0
    p_ng = Counter(p[i : i + n] for i in range(len(p) - n + 1))
    r_ng = Counter(r[i : i + n] for i in range(len(r) - n + 1))
    common = sum((p_ng & r_ng).values())
    if common == 0:
        return 0.0
    prec = common / sum(p_ng.values())
    rec = common / sum(r_ng.values())
    return 2 * prec * rec / (prec + rec)


def has_repetition_loop(text: str) -> bool:
    words = tokenize_words(text)
    if len(words) < 6:
        return False
    # Check if any 3-gram repeats >= 3 times
    trigrams = Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
    return max(trigrams.values(), default=0) >= 3


def main():
    assert RUN_BIN.exists(), f"Missing compiled C binary at {RUN_BIN}. Run `make run` first."
    assert MODEL_BIN.exists(), f"Missing trained model at {MODEL_BIN}."
    assert TOK_BIN.exists(), f"Missing tokenizer binary at {TOK_BIN}."

    retriever = KannadaRetriever.from_jsonl(CORPUS_DIR / "paragraphs.jsonl")
    eval50 = [
        json.loads(line)
        for line in (CORPUS_DIR / "qa_eval50.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results = []
    speeds = []

    for item in eval50:
        q = item["question"]
        ref = item["reference_answer"]
        gold_p = item["gold_paragraph_text"]
        gold_id = item["gold_paragraph_id"]

        top3 = retriever.retrieve(q, top_k=3)
        ret_p, ret_score = top3[0]
        ret_hit1 = ret_p["id"] == gold_id
        ret_hit3 = any(p["id"] == gold_id for p, _ in top3)

        # 1) No-retrieval prompt
        p_no_rag = f"ಪ್ರಶ್ನೆ: {q}\nಉತ್ತರ:"
        ans_no_rag, spd1 = run_c_inference(p_no_rag)

        # 2) RAG (top-1 retrieved paragraph)
        p_rag = f"ಪಠ್ಯ: {ret_p['text']}\nಪ್ರಶ್ನೆ: {q}\nಉತ್ತರ:"
        ans_rag, spd2 = run_c_inference(p_rag)

        # 3) Oracle context (gold paragraph)
        p_oracle = f"ಪಠ್ಯ: {gold_p}\nಪ್ರಶ್ನೆ: {q}\nಉತ್ತರ:"
        ans_oracle, spd3 = run_c_inference(p_oracle)

        for s in (spd1, spd2, spd3):
            if s > 0:
                speeds.append(s)

        row = {
            "id": item["id"],
            "topic": item["topic"],
            "question": q,
            "reference_answer": ref,
            "gold_paragraph_id": gold_id,
            "retrieved_paragraph_id": ret_p["id"],
            "retrieved_score": round(ret_score, 4),
            "retriever_hit1": ret_hit1,
            "retriever_hit3": ret_hit3,
            "no_rag": {
                "answer": ans_no_rag,
                "word_f1": round(token_f1(ans_no_rag, ref), 3),
                "char3_f1": round(char_ngram_f1(ans_no_rag, ref), 3),
                "rep_loop": has_repetition_loop(ans_no_rag),
            },
            "rag": {
                "answer": ans_rag,
                "word_f1": round(token_f1(ans_rag, ref), 3),
                "char3_f1": round(char_ngram_f1(ans_rag, ref), 3),
                "rep_loop": has_repetition_loop(ans_rag),
            },
            "oracle": {
                "answer": ans_oracle,
                "word_f1": round(token_f1(ans_oracle, ref), 3),
                "char3_f1": round(char_ngram_f1(ans_oracle, ref), 3),
                "rep_loop": has_repetition_loop(ans_oracle),
            },
        }
        results.append(row)

    def summarize(mode_key: str) -> dict:
        wf1 = [r[mode_key]["word_f1"] for r in results]
        cf1 = [r[mode_key]["char3_f1"] for r in results]
        reps = sum(1 for r in results if r[mode_key]["rep_loop"])
        non_empty = sum(1 for r in results if len(r[mode_key]["answer"]) >= 3)
        # Thresholds for automated bucket summary (also manually inspect results!)
        strong = sum(1 for r in results if r[mode_key]["char3_f1"] >= 0.45)
        partial = sum(1 for r in results if 0.20 <= r[mode_key]["char3_f1"] < 0.45)
        weak = sum(1 for r in results if r[mode_key]["char3_f1"] < 0.20)
        return {
            "avg_word_f1": round(sum(wf1) / len(wf1), 3),
            "avg_char3_f1": round(sum(cf1) / len(cf1), 3),
            "non_empty_count": non_empty,
            "repetition_loop_count": reps,
            "char3_f1_ge_0.45": strong,
            "char3_f1_0.20_to_0.45": partial,
            "char3_f1_lt_0.20": weak,
        }

    summary = {
        "num_questions": len(results),
        "retriever_hit1": sum(1 for r in results if r["retriever_hit1"]),
        "retriever_hit3": sum(1 for r in results if r["retriever_hit3"]),
        "avg_cpu_tok_per_sec": round(sum(speeds) / max(1, len(speeds)), 1),
        "no_rag": summarize("no_rag"),
        "rag": summarize("rag"),
        "oracle": summarize("oracle"),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eval50_results.json").write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
