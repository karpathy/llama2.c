# Kannada Science AI Tutor (`llama2.c`)

An offline Kannada school science tutor built on `llama2.c` using openly licensed (`CC BY 4.0` and `CC BY-SA 4.0`) Kannada science resources, a custom Kannada SentencePiece BPE tokenizer, local TF-IDF hybrid paragraph retrieval, and pure-C CPU inference (`run` / `runq`).

---

## 1. Openly Licensed Corpus & Licensing Notes

- **Karnataka State Science (`CC BY 4.0`, DIKSHA ECML archives):** Collected via `collect_diksha.py` from `diksha.gov.in` (`board: State (Karnataka)`, `medium: Kannada`, `subject: Science`). Filtered strictly to `CC BY 4.0` / `CC BY-SA 4.0` items (`319` packages), extracting `139` clean text documents (`132,753` chars) and `1,558` Q&A items while excluding false True/False statements and MCQ distractors.
  - *Note on KTBS textbook PDFs:* Official KTBS PDFs carry `"© KTBS — NOT TO BE REPUBLISHED"` and legacy Nudi/Baraha ASCII font encoding, so they were **excluded** in favor of clean UTF-8 `CC BY 4.0` DIKSHA e-content.
- **Kannada Wikipedia Science (`CC BY-SA 4.0`):** Collected via `collect_wikiscience.py` (`30` core science articles covering light, acids/bases, electricity, sound, gravity, friction, cells, photosynthesis, solar system, heat, proteins, etc.).
- **Cleaned Paragraph Store (`corpus/paragraphs.jsonl`):** `1,518` Unicode-normalized (`NFC`) paragraphs (`527,759` chars): `323` DIKSHA + `1,195` Kannada Wikipedia.
- **Self-Written & Curated Q&As:**
  - `corpus/qa_eval50.jsonl`: **50 held-out evaluation questions** grounded in verified paragraphs (`gold_paragraph_id` + `reference_answer`), strictly excluded from training.
  - `corpus/qa_authored_train.jsonl`: `30` self-written training Q&As + `1,411` cleaned DIKSHA training Q&As, paired with retrieved paragraphs (`ಪಠ್ಯ: ... / ಪ್ರಶ್ನೆ: ... / ಉತ್ತರ: ...`).

---

## 2. Tokenizer Comparison (`train_vocab` vs. Default Llama 2)

Trained with SentencePiece BPE (`vocab_size=4096`, `character_coverage=1.0`, `byte_fallback=True`, `normalization_rule_name="identity"`) via `kannada_data.py train_vocab --vocab_size=4096` and benchmarked on `100` held-out Kannada science sentences (`data/eval_sentences.txt`):

| Metric | Default Llama 2 (`tokenizer.model`) | Custom Kannada (`tok4096.model`) |
|---|---:|---:|
| Vocab size | `32,000` | `4,096` |
| Avg chars / sentence | `90.78` | `90.78` |
| Avg tokens / sentence | `221.73` | `23.38` |
| Tokens / char | `2.442` | `0.258` |
| Compression vs. Llama 2 | `1.00x` | **`9.48x` (`89.46%` fewer tokens)** |

Because Kannada UTF-8 characters are 3 bytes each, the default Llama 2 tokenizer falls back to `<0xE0><0xB2>...` byte tokens, whereas `tok4096` learns full Kannada morphemes and science terms (`▁ವಿಜ್ಞಾನ`, `▁ಪ್ರತಿಫಲಿಸುವ`, `▁ಬೆಳಕನ್ನು`), letting a full retrieved paragraph + question + answer fit comfortably inside `max_seq_len = 256` (`min=60`, `median=127`, `max=186` tokens across `qa_eval50.jsonl`).

---

## 3. Model Training & Laptop CPU Export

- **Architecture:** `dim=192`, `n_layers=6`, `n_heads=6`, `n_kv_heads=6`, `vocab_size=4096`, `max_seq_len=256`, `dropout=0.15` (**`3,443,136` parameters / `3.44M`**).
- **Training Run (`train_kannada.py`):** Trained for `1,500` iterations (`508.01s` on Apple Silicon MPS) on `271,425` training tokens (`23,288` val tokens).
  - Step `0`: `train_loss = 8.3549`, `val_loss = 8.3540`
  - Step `1500`: `train_loss = 1.0379`, **`val_loss = 3.0004`** (best checkpoint)
- **Colab GPU Equivalent:**
  ```bash
  python kannada_science/train_kannada.py --device=cuda --dtype=bfloat16 --compile=True --max_iters=1500 --dropout=0.15 --learning_rate=8e-4
  ```
- **Exports (`out/`):** `model.bin` (`13 MB` fp32 for `./run`), `model_q80.bin` (`3.5 MB` int8 Q8_0 for `./runq`), and `data/tok4096.bin`.

---

## 4. Offline Evaluation on 50 Held-Out Questions (`./run` on CPU)

Evaluated with `eval_rag.py` using the compiled C binary `./run` (`temperature=0.0`, `steps=256`) at **`1,131.5 tokens/sec`** average CPU speed:

| Mode | Avg Word F1 | Avg Char-3 F1 | Char-3 F1 ≥ 0.45 | Char-3 F1 0.20–0.45 | Repetition Loops |
|---|---:|---:|---:|---:|---:|
| **No-RAG (Question only)** | `0.045` | `0.085` | `0 / 50` | `5 / 50` | `1 / 50` |
| **RAG (Top-1 TF-IDF + Q)** | **`0.087`** | **`0.131`** | `1 / 50` | `8 / 50` | `0 / 50` |
| **Oracle (Gold paragraph + Q)** | `0.093` | `0.132` | `1 / 50` | `10 / 50` | `0 / 50` |

- **Retriever (`retriever.py`):** Hybrid word + character 4-gram TF-IDF achieved **`Hit@1 = 38/50 (76%)`** and **`Hit@3 = 44/50 (88%)`**.
- **What improved with RAG:** Without retrieval, the 3.44M model hallucinated unrelated memorized answers on nearly every question (getting only `1` full match `q25` and `3` partial/entity hits `q19`, `q46`, `q48`). With RAG, `avg_word_f1` nearly doubled (`0.045 → 0.087`) and the model extracted exact Kannada terms directly from context (`ಕೋಶಪೊರೆ`, `ಪ್ರೊ ಕ್ಯಾರಿಯೋಟ್`, `ಪ್ಲಾಸ್ಟಿಡ್`, `ಪತ್ರಹರಿತ್ತು`, `ಫ್ಲೋಯಂ`, `ಪರಾಗಸ್ಪರ್ಶ`, plus partial hits `ಪಿಷ್ಠದ...`, `ಆಮ್ಲಜನಕ`, `ಹೈಡ್ರೋಕ್ಲೋರಿಕ್ ಆಮ್ಲ`).

### Where & Why the Model Falls Short
1. **Entity selection inside dense multi-fact paragraphs:** When a retrieved paragraph contains 5–7 facts (e.g., `p_0000` has Robert Hooke, cell membrane, prokaryote, vacuole, plastid), the 3.44M model often extracts a *neighboring* entity (`q05` outputs `ಕೋಶಪೊರೆ ಮತ್ತು ಕೋಶಕೇಂದ್ರ` instead of `ರಸದಾನಿ`; `q06` outputs `ಪ್ಲಾಸ್ಟಿಡ್` instead of `ಗಾಲ್ಗೀ ಸಂಕೀರ್ಣ`).
2. **True/False & MCQ format contamination (`8/50` RAG responses):** DIKSHA Q&A items still contain `ಸರಿ`/`ತಪ್ಪು` and option-prefixed answers (`ಎ) ಮೇಲಿನ ಎಲ್ಲವೂ`, `ಸಿ) ಸಿಟ್ರಸ್`), causing the model to occasionally output `ಸರಿ`, `ತಪ್ಪು`, or `ಎ) ...` to open-ended questions (`q14`, `q22`, `q23`, `q27`, `q29`).
3. **Retriever misses (`12/50` at Hit@1):** Inflected Kannada queries sometimes miss the gold paragraph at rank 1 (e.g., `q01` retrieved a protein paragraph instead of `p_0000`), though `Hit@3` reaches `88%`.
4. **Small corpus & capacity overfitting (`train_loss 1.04` vs `val_loss 3.00`):** On `271K` tokens, `3.44M` parameters memorize specific Q&A phrasings rather than learning general reading-comprehension copying.

---

## 5. Run Locally on Laptop CPU

```bash
cd llama2.c
make run CC=clang

# Interactive offline tutor (fp32 or int8 quantized):
../.venv/bin/python kannada_science/tutor.py -q "ಸಸ್ಯಗಳಲ್ಲಿ ಮಾತ್ರ ಕಂಡುಬರುವ ಕಣದಂಗ ಯಾವುದು?"
../.venv/bin/python kannada_science/tutor.py --quantized -q "ಸಸ್ಯಗಳಲ್ಲಿ ಮಾತ್ರ ಕಂಡುಬರುವ ಕಣದಂಗ ಯಾವುದು?"
```
