"""
Kannada Science data pipeline for llama2.c:
- train_vocab: trains a custom SentencePiece BPE tokenizer (matching tinystories.py)
- compare_tokenizers: compares tokens/sentence against the default Llama 2 tokenizer.model
- pretokenize: encodes train/val splits into uint16 .bin shards compatible with llama2.c
"""

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist

LLAMA2_C_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LLAMA2_C_ROOT))
from tokenizer import Tokenizer  # noqa: E402

DATA_CACHE_DIR = Path(__file__).resolve().parent / "data"


def get_tokenizer_model_path(vocab_size: int) -> str | None:
    if vocab_size == 0:
        return None
    return str(DATA_CACHE_DIR / f"tok{vocab_size}.model")


def train_vocab(vocab_size: int = 4096):
    """Train a custom SentencePiece BPE tokenizer on the Kannada science training corpus."""
    assert vocab_size > 0, "Vocab size must be positive"
    train_txt = DATA_CACHE_DIR / "train_corpus.txt"
    assert train_txt.exists(), f"Missing {train_txt}. Run build_corpus.py first."

    prefix = str(DATA_CACHE_DIR / f"tok{vocab_size}")
    print(f"Training SentencePiece BPE vocab_size={vocab_size} on {train_txt} ({train_txt.stat().st_size / 1024:.1f} KB)...")
    spm.SentencePieceTrainer.train(
        input=str(train_txt),
        model_prefix=prefix,
        model_type="bpe",
        vocab_size=vocab_size,
        self_test_sample_size=0,
        input_format="text",
        character_coverage=1.0,
        num_threads=os.cpu_count() or 4,
        split_digits=True,
        allow_whitespace_only_pieces=True,
        byte_fallback=True,
        unk_surface=r" \342\201\207 ",
        normalization_rule_name="identity",
    )
    model_path = f"{prefix}.model"
    print(f"Trained tokenizer saved to {model_path}")
    tok = Tokenizer(model_path)
    tok.export()
    print(f"Exported C binary tokenizer to {prefix}.bin")


def compare_tokenizers(vocab_size: int = 4096):
    """Compare tokens/sentence between default Llama 2 tokenizer and custom Kannada tokenizer."""
    llama_model = LLAMA2_C_ROOT / "tokenizer.model"
    custom_model = DATA_CACHE_DIR / f"tok{vocab_size}.model"
    eval_sentences_path = DATA_CACHE_DIR / "eval_sentences.txt"

    llama_tok = Tokenizer(str(llama_model))
    custom_tok = Tokenizer(str(custom_model))
    sentences = [
        line.strip()
        for line in eval_sentences_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    llama_lens = []
    custom_lens = []
    char_lens = []
    byte_lens = []
    samples = []

    for s in sentences:
        lt = llama_tok.encode(s, bos=False, eos=False)
        ct = custom_tok.encode(s, bos=False, eos=False)
        llama_lens.append(len(lt))
        custom_lens.append(len(ct))
        char_lens.append(len(s))
        byte_lens.append(len(s.encode("utf-8")))
        if len(samples) < 5:
            llama_pieces = [llama_tok.sp_model.id_to_piece(i) for i in lt[:18]]
            custom_pieces = [custom_tok.sp_model.id_to_piece(i) for i in ct[:18]]
            samples.append(
                {
                    "sentence": s,
                    "llama2_tokens": len(lt),
                    "custom_tokens": len(ct),
                    "llama2_sample_pieces": llama_pieces,
                    "custom_sample_pieces": custom_pieces,
                }
            )

    avg_llama = float(np.mean(llama_lens))
    avg_custom = float(np.mean(custom_lens))
    avg_chars = float(np.mean(char_lens))
    avg_bytes = float(np.mean(byte_lens))
    ratio = avg_llama / avg_custom

    report = {
        "num_sentences": len(sentences),
        "llama2_vocab_size": llama_tok.n_words,
        "custom_vocab_size": custom_tok.n_words,
        "avg_chars_per_sentence": round(avg_chars, 2),
        "avg_utf8_bytes_per_sentence": round(avg_bytes, 2),
        "llama2_avg_tokens_per_sentence": round(avg_llama, 2),
        "custom_avg_tokens_per_sentence": round(avg_custom, 2),
        "llama2_tokens_per_char": round(sum(llama_lens) / sum(char_lens), 3),
        "custom_tokens_per_char": round(sum(custom_lens) / sum(char_lens), 3),
        "compression_speedup_x": round(ratio, 2),
        "token_reduction_pct": round((1.0 - avg_custom / avg_llama) * 100.0, 2),
        "examples": samples,
    }
    out_json = DATA_CACHE_DIR / f"tokenizer_comparison_tok{vocab_size}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    for i, ex in enumerate(samples[:3], 1):
        print(f"\nExample {i}: {ex['sentence'][:90]}")
        print(f"  Llama 2 ({ex['llama2_tokens']} toks): {ex['llama2_sample_pieces'][:12]}")
        print(f"  Custom  ({ex['custom_tokens']} toks): {ex['custom_sample_pieces'][:12]}")


def pretokenize(vocab_size: int = 4096):
    """Encode train_blocks.jsonl and val_blocks.jsonl into uint16 .bin shards."""
    tok_path = get_tokenizer_model_path(vocab_size)
    enc = Tokenizer(tok_path if tok_path else str(LLAMA2_C_ROOT / "tokenizer.model"))

    out_dir = DATA_CACHE_DIR / (f"tok{vocab_size}" if vocab_size > 0 else "llama2_tok")
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, shard_name in [("val", "shard_00.bin"), ("train", "shard_01.bin")]:
        src = DATA_CACHE_DIR / f"{split_name}_blocks.jsonl"
        all_tokens = []
        count = 0
        with open(src, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                text = obj["text"].strip()
                if not text:
                    continue
                tokens = enc.encode(text, bos=True, eos=False)
                all_tokens.extend(tokens)
                count += 1
        arr = np.array(all_tokens, dtype=np.uint16)
        dest = out_dir / shard_name
        dest.write_bytes(arr.tobytes())
        print(f"Saved {dest} ({count} blocks, {len(arr):,} tokens, avg {len(arr)/max(1,count):.1f} tok/block)")


class PretokDataset(torch.utils.data.IterableDataset):
    def __init__(self, split, max_seq_len, vocab_size, vocab_source):
        super().__init__()
        self.split = split
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.vocab_source = vocab_source

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        rank = dist.get_rank() if dist.is_initialized() else 0
        rng = random.Random(42 + worker_id + 1337 * rank)

        bin_dir = DATA_CACHE_DIR / (f"tok{self.vocab_size}" if self.vocab_source == "custom" else "llama2_tok")
        shard_filenames = sorted(glob.glob(str(bin_dir / "*.bin")))
        # shard_00.bin is val, remaining are train
        shard_filenames = shard_filenames[1:] if self.split == "train" else shard_filenames[:1]
        assert len(shard_filenames) > 0, f"No bin shards in {bin_dir}"

        while True:
            rng.shuffle(shard_filenames)
            for shard in shard_filenames:
                m = np.memmap(shard, dtype=np.uint16, mode="r")
                num_batches = len(m) // self.max_seq_len - 1
                assert num_batches > 0, f"Shard {shard} too small for max_seq_len={self.max_seq_len}"
                ixs = list(range(num_batches))
                rng.shuffle(ixs)
                for ix in ixs:
                    start = ix * self.max_seq_len
                    end = start + self.max_seq_len + 1
                    chunk = torch.from_numpy((m[start:end]).astype(np.int64))
                    yield chunk[:-1], chunk[1:]


class Task:
    @staticmethod
    def iter_batches(batch_size, device, num_workers=0, **dataset_kwargs):
        ds = PretokDataset(**dataset_kwargs)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=batch_size, pin_memory=(device != "cpu"), num_workers=num_workers
        )
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yield x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train_vocab", "compare", "pretokenize"])
    parser.add_argument("--vocab_size", type=int, default=4096)
    args = parser.parse_args()
    if args.stage == "train_vocab":
        train_vocab(args.vocab_size)
    elif args.stage == "compare":
        compare_tokenizers(args.vocab_size)
    elif args.stage == "pretokenize":
        pretokenize(args.vocab_size)
