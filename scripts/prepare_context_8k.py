import argparse
import json
import os
import random
import sys
import time

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from common import (
    DATASETS_PATH,
    EOT,
    MODEL_CHOICES,
    load_datasets_config,
    load_tokenizer,
    resolve_dataset_files,
    resolve_model,
)
from prepare_data import (
    FOREIGN_IDENTITY,
    chat_required_cols,
    encode_conversations,
    extract_chat_messages,
    iter_table_rows,
    load_base_sft_seqs,
)


class PackedChunkWriter:
    def __init__(self, prefix, chunk_len):
        os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        self.chunk_len = chunk_len
        self.tok_fh = open(prefix + ".bin", "wb")
        self.msk_fh = open(prefix + "_mask.bin", "wb")
        self.idx_path = prefix + "_idx.npy"
        self.starts = []
        self.buf_t = []
        self.buf_m = []
        self.total_tokens = 0
        self.sup_tokens = 0
        self.chunks = 0
        self.items = 0

    def _flush(self):
        if not self.buf_t:
            return
        n = len(self.buf_t)
        if n < self.chunk_len:
            pad = self.chunk_len - n
            self.buf_t.extend([EOT] * pad)
            self.buf_m.extend([0] * pad)
        t_arr = np.asarray(self.buf_t[:self.chunk_len], dtype=np.uint16)
        m_arr = np.asarray(self.buf_m[:self.chunk_len], dtype=np.uint8)
        self.starts.append(self.total_tokens)
        self.tok_fh.write(t_arr.tobytes())
        self.msk_fh.write(m_arr.tobytes())
        self.total_tokens += self.chunk_len
        self.sup_tokens += int(m_arr[1:].sum())
        self.chunks += 1
        self.buf_t.clear()
        self.buf_m.clear()

    def add_seq(self, ids, mask):
        if not ids:
            return
        if len(ids) > self.chunk_len:
            ids = ids[:self.chunk_len]
            mask = mask[:self.chunk_len]
        if sum(mask[1:]) == 0:
            return
        if self.buf_t and len(self.buf_t) + len(ids) > self.chunk_len:
            self._flush()
        self.buf_t.extend(ids)
        self.buf_m.extend(mask)
        self.items += 1
        if len(self.buf_t) >= self.chunk_len - 64:
            self._flush()

    def add_full_chunk(self, ids_arr, mask_arr):
        self._flush()
        self.starts.append(self.total_tokens)
        self.tok_fh.write(ids_arr.astype(np.uint16, copy=False).tobytes())
        self.msk_fh.write(mask_arr.astype(np.uint8, copy=False).tobytes())
        self.total_tokens += self.chunk_len
        self.sup_tokens += int(mask_arr[1:].sum())
        self.chunks += 1
        self.items += 1

    def close(self):
        self._flush()
        np.save(self.idx_path, np.asarray(self.starts, dtype=np.int64))
        self.tok_fh.close()
        self.msk_fh.close()
        return {"chunks": self.chunks, "items": self.items, "sup_tokens": self.sup_tokens}


def add_pretrain_replay(specs, base_dir, chunk_len, tr, va, rng):
    pt_mask = np.ones(chunk_len, dtype=np.uint8)
    pt_mask[:64] = 0
    for spec in specs:
        if not spec.get("enabled", True):
            continue
        name = spec["name"]
        for split_key, count, writer in (
            ("train", int(spec.get("train_chunks", 0)), tr),
            ("val", int(spec.get("val_chunks", 0)), va),
        ):
            path = os.path.join(base_dir, f"pt_{name}_{split_key}.bin")
            if count <= 0 or not os.path.exists(path):
                continue
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            max_s = len(arr) - chunk_len - 1
            if max_s > 0:
                for _ in range(count):
                    s = rng.randint(0, max_s)
                    writer.add_full_chunk(np.array(arr[s:s + chunk_len], dtype=np.uint16), pt_mask)


def collect_long_chats(entries, raw_dir, default_limit):
    convs = []
    for entry in entries:
        if not entry.get("enabled", True):
            continue
        files = resolve_dataset_files(entry, raw_dir)
        max_files = entry.get("max_files")
        if max_files is not None:
            files = files[:int(max_files)]
        if not files:
            continue
        req_cols, opt_cols = chat_required_cols(entry)
        min_chars = int(entry.get("min_chars", 3000))
        min_turns = int(entry.get("min_turns", 2 if entry.get("format") == "qa" else 4))
        limit = int(entry.get("limit", default_limit))
        collected = 0
        for rows in iter_table_rows(files, required_cols=req_cols, optional_cols=opt_cols):
            for r in rows:
                msgs = extract_chat_messages(r, entry)
                if not msgs or len(msgs) < min_turns:
                    continue
                if sum(len(m["content"]) for m in msgs) < min_chars:
                    continue
                if any(m["role"] not in ("user", "assistant") or FOREIGN_IDENTITY.search(m["content"]) for m in msgs):
                    continue
                convs.append(msgs)
                collected += 1
                if collected >= limit:
                    break
            if collected >= limit:
                break
    return convs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=DATASETS_PATH)
    p.add_argument("--model", choices=MODEL_CHOICES, default="quartz")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--base-data-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--long-chat-limit", type=int, default=4500)
    p.add_argument("--base-sft-limit", type=int, default=22000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    t0 = time.time()
    cfg = load_datasets_config(args.datasets)
    raw_dir = args.raw_dir or cfg.get("raw_dir", "data/raw")
    c8k = cfg.get("context_8k", {})

    model_key, _ = resolve_model(args.model)
    chunk_len = args.seq_len + 1
    base_dir = args.base_data_dir or os.path.join("data", model_key)
    out_dir = args.out_dir or os.path.join("data", f"{model_key}_8k")

    rng = random.Random(args.seed)
    tok = load_tokenizer()
    os.makedirs(out_dir, exist_ok=True)
    tr = PackedChunkWriter(os.path.join(out_dir, "sft_train"), chunk_len)
    va = PackedChunkWriter(os.path.join(out_dir, "sft_val"), chunk_len)

    add_pretrain_replay(c8k.get("pretrain_replay", []), base_dir, chunk_len, tr, va, rng)

    long_convs = collect_long_chats(c8k.get("long_chat", []), raw_dir, args.long_chat_limit)
    long_enc = [res for res in encode_conversations(tok, long_convs, chunk_len) if res is not None]
    rng.shuffle(long_enc)
    for i, (ids, msk) in enumerate(long_enc):
        (va if i % 40 == 0 else tr).add_seq(ids, msk)

    for ids, msk in load_base_sft_seqs(os.path.join(base_dir, "sft_train"), args.base_sft_limit, chunk_len, rng):
        tr.add_seq(ids, msk)
    for ids, msk in load_base_sft_seqs(os.path.join(base_dir, "sft_val"), 400, chunk_len, rng):
        va.add_seq(ids, msk)

    meta = {
        "model": model_key,
        "seq_len": args.seq_len,
        "varlen": False,
        "train": tr.close(),
        "val": va.close(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
