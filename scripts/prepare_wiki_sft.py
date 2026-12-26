import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from common import (
    DATASETS_PATH,
    MODEL_CHOICES,
    MODEL_SEQ_LEN,
    SENT_SPLIT,
    load_datasets_config,
    load_tokenizer,
    resolve_dataset_files,
    resolve_model,
    truncate_text,
)
from prepare_data import encode_conversations, iter_table_rows, load_base_sft_seqs, make_identity_conversations
from tools.wiki import clean_wiki_article, clean_wiki_block, format_wiki_error, format_wiki_result, wiki_call, wiki_system

UNANSWERABLE_REPLIES = [
    "The Wikipedia article does not mention that detail.",
    "Based on the article provided, there is not enough information to answer that question.",
    "That detail is not included in the retrieved Wikipedia text.",
    "The provided Wikipedia text does not contain that information.",
]

SEARCH_FAILED_REPLIES = [
    "I could not find a Wikipedia article for '{query}', so I cannot verify that.",
    "No matching Wikipedia article was found for '{query}'.",
    "Wikipedia search failed for '{query}', so I do not have verified facts on it.",
]

OVERVIEW_PROMPTS = [
    "What is {title}?",
    "Tell me about {title}.",
    "Give me an overview of {title}.",
    "Can you explain {title}?",
    "Explain {title}.",
]

SUMMARY_PROMPTS = [
    "Summarize this article.",
    "Give me a short summary.",
    "What is this article about?",
    "Briefly summarize this.",
]

SECTION_PROMPTS = [
    "What does the {sec} section say?",
    "What does the {sec} section say about {title}?",
    "Tell me about the {sec} of {title}.",
    "Summarize the {sec} section.",
]

MORE_PROMPTS = [
    "Tell me more.",
    "Tell me more about it.",
    "Can you give me more details?",
    "What else does the article mention?",
]


def _parse_sections(body):
    sections = []
    cur_title = "Overview"
    cur_parts = []
    for block in body.split("\n\n"):
        if block.startswith("## "):
            if cur_parts:
                sections.append((cur_title, "\n\n".join(cur_parts)))
                cur_parts = []
            cur_title = block[3:].strip()
        elif block.strip():
            cur_parts.append(block.strip())
    if cur_parts or not sections:
        sections.append((cur_title, "\n\n".join(cur_parts)))
    return sections


def _split_sents(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) > 15]


def _sentence_for_span(context, answer_text, answer_start):
    spans = []
    pos = 0
    for m in SENT_SPLIT.finditer(context):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(context)))
    for s, e in spans:
        if s <= answer_start < e:
            sent = context[s:e].strip()
            if 20 <= len(sent) <= 480:
                return sent
            break
    ans = answer_text.strip()
    if ans and ans[-1] not in ".!?":
        ans += "."
    return (ans[0].upper() + ans[1:]) if ans else None


class VarLenSFTWriter:
    def __init__(self, prefix, max_len):
        os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        self.max_len = max_len
        self.tok_fh = open(prefix + ".bin", "wb")
        self.msk_fh = open(prefix + "_mask.bin", "wb")
        self.idx_path = prefix + "_idx.npy"
        self.offsets = []
        self.total_tokens = 0
        self.sup_tokens = 0
        self.buckets = defaultdict(int)

    def add(self, ids, mask, tag=""):
        if not ids or len(ids) < 16:
            return
        if len(ids) > self.max_len:
            ids = ids[:self.max_len]
            mask = mask[:self.max_len]
        sup = int(sum(mask[1:]))
        if sup == 0:
            return
        self.offsets.append(self.total_tokens)
        self.tok_fh.write(np.asarray(ids, dtype=np.uint16).tobytes())
        self.msk_fh.write(np.asarray(mask, dtype=np.uint8).tobytes())
        self.total_tokens += len(ids)
        self.sup_tokens += sup
        if tag:
            self.buckets[tag] += 1

    def close(self):
        self.offsets.append(self.total_tokens)
        np.save(self.idx_path, np.asarray(self.offsets, dtype=np.int64))
        self.tok_fh.close()
        self.msk_fh.close()
        return {
            "seqs": len(self.offsets) - 1,
            "total_tokens": self.total_tokens,
            "sup_tokens": self.sup_tokens,
            "buckets": dict(self.buckets),
        }


def load_wiki_pool(raw_dir, max_articles, long_context, wcfg):
    entry = wcfg.get("articles_long") if long_context else wcfg.get("articles_short")
    files = resolve_dataset_files(entry, raw_dir) if entry and entry.get("enabled", True) else []
    if not files and long_context:
        fallback = wcfg.get("articles_short")
        if fallback and fallback.get("enabled", True):
            entry = fallback
            files = resolve_dataset_files(fallback, raw_dir)
    if not files or not entry:
        return [], {}
    max_files = entry.get("max_files", 10)
    if max_files is not None:
        files = files[:int(max_files)]
    title_field = entry.get("title_field", "title")
    text_field = entry.get("text_field", "text")
    pool = []
    by_norm = {}
    min_raw = 2800 if long_context else 800
    min_words = 500 if long_context else 120
    max_chars = 24000 if long_context else 4000
    for rows in iter_table_rows(files, required_cols=[title_field, text_field]):
        for row in rows:
            title, text = row.get(title_field), row.get(text_field)
            if not title or not text or len(text) < min_raw:
                continue
            if title.startswith(("List of ", "Index of ", "Category:")):
                continue
            body = clean_wiki_article(text, max_chars=max_chars)
            if not body or len(body.split()) < min_words:
                continue
            sections = _parse_sections(body)
            if len(sections) < (2 if long_context else 1) or len(sections[0][1]) < 150:
                continue
            item = (title, body, sections)
            pool.append(item)
            norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
            by_norm[norm] = item
            if len(pool) >= max_articles:
                return pool, by_norm
    return pool, by_norm


def make_passage(title, target_ctx, pool, by_norm, target_chars, rng):
    norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    donors = []
    if norm in by_norm:
        for st, sc in by_norm[norm][2]:
            if target_ctx[:50].lower() not in sc.lower() and len(sc) >= 180:
                donors.append((st, truncate_text(sc, 2000)))
    cur = sum(len(c) for _, c in donors)
    for _ in range(6):
        if cur >= target_chars or not pool:
            break
        for st, sc in rng.choice(pool)[2][:3]:
            if len(sc) >= 200:
                cut = truncate_text(sc, 1800)
                donors.append((st, cut))
                cur += len(cut)
                if cur >= target_chars:
                    break
    trimmed, used = [], 0
    for st, sc in donors:
        if used + len(sc) > target_chars:
            rem = target_chars - used
            if rem > 250:
                trimmed.append((st, truncate_text(sc, rem)))
            break
        trimmed.append((st, sc))
        used += len(sc)
    n_slots = len(trimmed) + 1
    pos = rng.randint(0, max(0, n_slots - 1))
    parts = []
    for i in range(n_slots):
        if i == pos:
            parts.append(target_ctx if i == 0 else f"## Details\n\n{target_ctx}")
        if i < len(trimmed):
            st, sc = trimmed[i]
            parts.append(sc if (i == 0 and pos != 0 and st == "Overview") else f"## {st}\n\n{sc}")
    return "\n\n".join(parts)


def build_squad_examples(wcfg, raw_dir, pool, by_norm, sys_p, long_ctx, limit, rng):
    entry = wcfg.get("squad")
    if not entry or not entry.get("enabled", True):
        return []
    files = resolve_dataset_files(entry, raw_dir)
    if not files and entry.get("pattern"):
        files = resolve_dataset_files(dict(entry, pattern="**/*.parquet"), raw_dir)
    by_ctx = defaultdict(list)
    for rows in iter_table_rows(files, required_cols=["title", "context", "question", "answers"]):
        for row in rows:
            ctx = re.sub(r"\s+", " ", str(row["context"])).strip()
            q = re.sub(r"\s+", " ", str(row["question"])).strip()
            title = re.sub(r"\s+", " ", str(row["title"]).replace("_", " ")).strip()
            if len(ctx) < 120 or len(q) < 8:
                continue
            ans_obj = row["answers"]
            texts = ans_obj["text"] if ans_obj else []
            starts = ans_obj["answer_start"] if ans_obj else []
            if texts:
                ans = _sentence_for_span(ctx, texts[0], starts[0])
                if ans:
                    by_ctx[(title, ctx)].append((q, ans, True))
            else:
                by_ctx[(title, ctx)].append((q, None, False))

    items = list(by_ctx.items())
    rng.shuffle(items)
    out = []
    for i, ((title, ctx), qas) in enumerate(items[:limit]):
        ans_list, seen_a = [], set()
        for q, a, ok in qas:
            if ok and a not in seen_a:
                seen_a.add(a)
                ans_list.append((q, a))
        unans_list = [q for q, _, ok in qas if not ok]
        rng.shuffle(ans_list)
        rng.shuffle(unans_list)
        if not ans_list:
            continue
        if not long_ctx:
            passage = truncate_text(ctx, 1800)
        else:
            r = rng.random()
            if r < 0.35:
                passage = ctx
            elif r < 0.65:
                passage = make_passage(title, ctx, pool, by_norm, rng.randint(1800, 4200), rng)
            else:
                passage = make_passage(title, ctx, pool, by_norm, rng.randint(7000, 17000), rng)

        wiki_res = format_wiki_result(title, passage)
        attached = (i % 2 == 0)
        n_ans = min(len(ans_list), rng.choice([2, 3, 3, 4, 5]))
        turns = list(ans_list[:n_ans])
        if unans_list and rng.random() < 0.12:
            turns.insert(rng.randint(0, len(turns)), (unans_list[0], rng.choice(UNANSWERABLE_REPLIES)))

        conv = [{"role": "system", "content": sys_p}]
        for t_idx, (q, a) in enumerate(turns):
            if t_idx == 0:
                if attached:
                    conv.append({"role": "user", "content": f"{wiki_res}\n\n{q}"})
                    conv.append({"role": "assistant", "content": a})
                else:
                    conv.append({"role": "user", "content": q})
                    conv.append({"role": "assistant", "content": wiki_call(title)})
                    conv.append({"role": "user", "content": wiki_res})
                    conv.append({"role": "assistant", "content": a})
            else:
                conv.append({"role": "user", "content": q})
                conv.append({"role": "assistant", "content": a})
        out.append(("squad_long" if len(passage) > 5000 else "squad_focused", conv))
    return out


def build_context_qa_examples(wcfg, raw_dir, sys_p, long_ctx, commercial_only):
    max_ctx_chars = 12000 if long_ctx else 1800
    out = []
    for entry in wcfg.get("context_qa", []):
        if not entry.get("enabled", True):
            continue
        if commercial_only and not entry.get("commercial", True):
            continue
        files = resolve_dataset_files(entry, raw_dir)
        if not files:
            continue
        p_field = entry.get("prompt_field", "instruction")
        c_field = entry.get("context_field", "context")
        r_field = entry.get("response_field", "response")
        t_field = entry.get("title_field")
        tag = f"{entry.get('name', 'context')}_qa"
        for rows in iter_table_rows(
            files,
            required_cols=[p_field, c_field, r_field],
            optional_cols=[t_field] if t_field else None,
        ):
            for row in rows:
                ctx = clean_wiki_block(str(row.get(c_field) or "").strip())
                inst = str(row.get(p_field) or "").strip()
                resp = str(row.get(r_field) or "").strip()
                if not ctx or not inst or not resp or len(ctx) < 100 or len(resp) < 15:
                    continue
                if len(ctx) > max_ctx_chars or len(resp) > 1400:
                    continue
                title = str(row.get(t_field) or "").strip() if t_field else ""
                wiki_res = format_wiki_result(title, ctx)
                out.append((tag, [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"{wiki_res}\n\n{inst}"},
                    {"role": "assistant", "content": resp},
                ]))
    return out


def build_sciq_examples(wcfg, raw_dir, sys_p, long_ctx, limit, commercial_only, rng):
    entry = wcfg.get("sciq")
    if not entry or not entry.get("enabled", True):
        return []
    if commercial_only and not entry.get("commercial", True):
        return []
    files = resolve_dataset_files(entry, raw_dir)
    rows_all = []
    for rows in iter_table_rows(files, required_cols=["question", "correct_answer", "support"]):
        for row in rows:
            q = str(row["question"]).strip()
            ans = str(row["correct_answer"]).strip()
            sup = str(row["support"]).strip()
            if len(sup) >= 90 and len(q) >= 12 and len(ans) >= 2:
                rows_all.append((q, ans, sup))
    rng.shuffle(rows_all)
    out = []
    for i, (q, ans, sup) in enumerate(rows_all[:limit]):
        if long_ctx and len(rows_all) > 10:
            extra = [rows_all[(i + k * 7) % len(rows_all)][2] for k in range(1, rng.choice([2, 3]))]
            blocks = [sup] + extra
            rng.shuffle(blocks)
            ctx = "\n\n".join(blocks)
        else:
            ctx = sup
        sup_sents = _split_sents(sup)
        sent_match = next((s for s in sup_sents if ans.lower() in s.lower()), None)
        if sent_match and len(sent_match) <= 380:
            reply = sent_match
        else:
            first_s = sup_sents[0] if sup_sents else sup[:240]
            end_p = "" if ans.endswith((".", "!", "?")) else "."
            reply = f"{ans[0].upper() + ans[1:]}{end_p} {first_s}"
        out.append(("sciq_qa", [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": f"{format_wiki_result('', ctx)}\n\n{q}"},
            {"role": "assistant", "content": reply},
        ]))
    return out


def build_wiki_multi_examples(pool, sys_p, long_ctx, limit, rng):
    out = []
    for idx, (title, body, _) in enumerate(pool):
        if len(out) >= limit:
            break
        max_c = (rng.randint(3500, 7000) if rng.random() < 0.40 else rng.randint(9000, 19000)) if long_ctx else 1800
        body_cut = truncate_text(body, max_c)
        cut_sections = _parse_sections(body_cut)
        if not cut_sections:
            continue
        lead_sents = _split_sents(cut_sections[0][1])
        if len(lead_sents) < 2:
            continue
        overview_ans = truncate_text(" ".join(lead_sents[:3]), 600)
        visible_secs = [(st, sc) for st, sc in cut_sections[1:] if len(sc) >= 200 and 3 <= len(st) <= 45]
        if long_ctx and not visible_secs:
            continue
        wiki_res = format_wiki_result(title, body_cut)
        conv = [{"role": "system", "content": sys_p}]
        if idx % 2 == 0:
            q1 = rng.choice(SUMMARY_PROMPTS) if rng.random() < 0.5 else rng.choice(OVERVIEW_PROMPTS).format(title=title)
            conv.append({"role": "user", "content": f"{wiki_res}\n\n{q1}"})
            conv.append({"role": "assistant", "content": overview_ans})
        else:
            conv.append({"role": "user", "content": rng.choice(OVERVIEW_PROMPTS).format(title=title)})
            conv.append({"role": "assistant", "content": wiki_call(title)})
            conv.append({"role": "user", "content": wiki_res})
            conv.append({"role": "assistant", "content": overview_ans})

        followups = []
        rng.shuffle(visible_secs)
        for st, sc in visible_secs[:2]:
            ss = _split_sents(sc)
            if ss:
                followups.append((rng.choice(SECTION_PROMPTS).format(sec=st, title=title), truncate_text(" ".join(ss[:3]), 600)))
        if len(lead_sents) >= 5 and rng.random() < 0.45:
            followups.append((rng.choice(MORE_PROMPTS), truncate_text(" ".join(lead_sents[3:6]), 550)))
        elif len(visible_secs) >= 3 and rng.random() < 0.45:
            ss3 = _split_sents(visible_secs[2][1])
            if ss3:
                followups.append((rng.choice(MORE_PROMPTS), truncate_text(" ".join(ss3[:3]), 550)))
        rng.shuffle(followups)
        for fq, fa in followups[:3]:
            conv.append({"role": "user", "content": fq})
            conv.append({"role": "assistant", "content": fa})
        out.append(("wiki_multi", conv))
    return out


def build_topic_switch_examples(pool, sys_p, long_ctx, limit, rng):
    out = []
    cap = 6000 if long_ctx else 1200
    for idx in range(0, max(0, len(pool) - 1), 2):
        if len(out) >= limit:
            break
        t1, b1, _ = pool[idx]
        t2, b2, _ = pool[idx + 1]
        b1_cut = truncate_text(b1, cap)
        b2_cut = truncate_text(b2, cap)
        ls1 = _split_sents(_parse_sections(b1_cut)[0][1])
        ls2 = _split_sents(_parse_sections(b2_cut)[0][1])
        if len(ls1) < 2 or len(ls2) < 2:
            continue
        out.append(("topic_switch", [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": rng.choice(OVERVIEW_PROMPTS).format(title=t1)},
            {"role": "assistant", "content": wiki_call(t1)},
            {"role": "user", "content": format_wiki_result(t1, b1_cut)},
            {"role": "assistant", "content": truncate_text(" ".join(ls1[:2]), 480)},
            {"role": "user", "content": rng.choice(OVERVIEW_PROMPTS).format(title=t2)},
            {"role": "assistant", "content": wiki_call(t2)},
            {"role": "user", "content": format_wiki_result(t2, b2_cut)},
            {"role": "assistant", "content": truncate_text(" ".join(ls2[:2]), 480)},
        ]))
    return out


def build_search_fail_examples(pool, by_norm, sys_p, limit, rng):
    title_words = [w for title, _, _ in pool[:2000] for w in re.findall(r"[A-Z][a-z]{3,}", title)]
    if len(title_words) < 2:
        return []
    out = []
    for _ in range(limit * 10):
        if len(out) >= limit:
            break
        q = f"{rng.choice(title_words)} {rng.choice(title_words)} {rng.randint(1900, 2099)}"
        if re.sub(r"[^a-z0-9]+", " ", q.lower()).strip() in by_norm:
            continue
        err = f"no Wikipedia article found for '{q}'"
        out.append(("search_fail", [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": rng.choice(OVERVIEW_PROMPTS).format(title=q)},
            {"role": "assistant", "content": wiki_call(q)},
            {"role": "user", "content": format_wiki_error(err)},
            {"role": "assistant", "content": rng.choice(SEARCH_FAILED_REPLIES).format(query=q)},
        ]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=DATASETS_PATH)
    p.add_argument("--model", choices=MODEL_CHOICES, default="quartz")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--base-data-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--max-articles", type=int, default=9000)
    p.add_argument("--squad-limit", type=int, default=9500)
    p.add_argument("--sciq-limit", type=int, default=4500)
    p.add_argument("--wiki-multi-limit", type=int, default=3800)
    p.add_argument("--topic-switch-limit", type=int, default=1200)
    p.add_argument("--base-sft-limit", type=int, default=2500)
    p.add_argument("--commercial-only", action="store_true")
    p.add_argument("--seed", type=int, default=202612)
    args = p.parse_args()

    t0 = time.time()
    cfg = load_datasets_config(args.datasets)
    raw_dir = args.raw_dir or cfg.get("raw_dir", "data/raw")
    wcfg = cfg.get("wiki_sft", {})

    model_key, model_name = resolve_model(args.model)
    seq_len = args.seq_len or (8192 if model_key == "quartz" else MODEL_SEQ_LEN[model_key])
    max_len = seq_len + 1
    long_ctx = seq_len >= 4096
    base_dir = args.base_data_dir or os.path.join("data", model_key)
    out_dir = args.out_dir or os.path.join("data", f"{model_key}_wiki")

    rng = random.Random(args.seed)
    tok = load_tokenizer()
    sys_p = wiki_system(model_name)

    pool, by_norm = load_wiki_pool(raw_dir, args.max_articles, long_ctx, wcfg)
    tagged = []
    tagged.extend(build_squad_examples(wcfg, raw_dir, pool, by_norm, sys_p, long_ctx, args.squad_limit, rng))
    tagged.extend(build_context_qa_examples(wcfg, raw_dir, sys_p, long_ctx, args.commercial_only))
    tagged.extend(build_sciq_examples(wcfg, raw_dir, sys_p, long_ctx, args.sciq_limit, args.commercial_only, rng))
    rng.shuffle(pool)
    tagged.extend(build_wiki_multi_examples(pool, sys_p, long_ctx, args.wiki_multi_limit, rng))
    tagged.extend(build_topic_switch_examples(pool, sys_p, long_ctx, args.topic_switch_limit, rng))
    tagged.extend(build_search_fail_examples(pool, by_norm, sys_p, 350, rng))
    for conv in make_identity_conversations(450, rng, model_name=model_name):
        tagged.append(("direct", [{"role": "system", "content": sys_p}] + conv))

    encoded = encode_conversations(tok, [c for _, c in tagged], max_len)
    enc = [(tag, res[0], res[1]) for (tag, _), res in zip(tagged, encoded) if res is not None]
    base_tr = [("base_sft", ids, msk) for ids, msk in load_base_sft_seqs(os.path.join(base_dir, "sft_train"), args.base_sft_limit, max_len, rng)]
    base_va = [("base_sft", ids, msk) for ids, msk in load_base_sft_seqs(os.path.join(base_dir, "sft_val"), max(40, args.base_sft_limit // 30), max_len, rng)]

    rng.shuffle(enc)
    tr_items = [item for i, item in enumerate(enc) if i % 40 != 0] + base_tr
    va_items = [item for i, item in enumerate(enc) if i % 40 == 0] + base_va
    rng.shuffle(tr_items)
    rng.shuffle(va_items)

    os.makedirs(out_dir, exist_ok=True)
    tr = VarLenSFTWriter(os.path.join(out_dir, "sft_train"), max_len)
    va = VarLenSFTWriter(os.path.join(out_dir, "sft_val"), max_len)
    for tag, ids, msk in tr_items:
        tr.add(ids, msk, tag=tag)
    for tag, ids, msk in va_items:
        va.add(ids, msk, tag=tag)

    meta = {
        "model": model_key,
        "seq_len": seq_len,
        "varlen": True,
        "train": tr.close(),
        "val": va.close(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
