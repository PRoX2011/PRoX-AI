import argparse
import collections
import contextlib
import gzip
import json
import os
import random
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from common import (
    BOT_NAME,
    CREATOR,
    DATASETS_PATH,
    EOT,
    MODEL_CHOICES,
    MODEL_SEQ_LEN,
    SENT_SPLIT,
    SPECIAL_TOKENS,
    TOKENIZER_PATH,
    assemble_chat,
    load_datasets_config,
    load_tokenizer,
    resolve_dataset_files,
    resolve_dataset_path,
    resolve_model,
)
from tools.wiki import clean_wiki_article

SMOLTALK_SOURCES = {"smol-magpie-ultra-short", "openhermes-50k", "everyday-conversations"}
NO_ROBOTS_SKIP = {"Coding", "Rewrite", "Summarize", "Extract"}
ROLE_MAP = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "system": "system",
}

FOREIGN_IDENTITY = re.compile(
    r"SmolLM|Hugging ?Face|OpenAI|ChatGPT|GPT-?[345]|Qwen|Claude|Anthropic|Gemini|Mistral|Meta AI|Llama ?[0-9]"
    r"|Open ?Assistant|LAION|Databricks"
    r"|(?:don't|do not) have a (?:personal )?(?:name|identity)"
    r"|have no (?:personal )?(?:name|identity)",
    re.IGNORECASE,
)
ROLEPLAY = re.compile(r"^\s*(you are|you're|imagine you|pretend|act as|i want you to act|let's (role ?play|pretend))", re.I)
CODE = re.compile(
    r"```|(?:^|(?<!\w))(?:c\+\+|c#)(?!\w)"
    r"|\b(python|javascript|typescript|java|sql|html|css|regex|coding|programming|algorithm|api|json|bash|source code|debug|compile)\b"
    r"|\b(write|create|implement|fix)\s+(a\s+)?(\w+\s+)?(function|program|script|code)\b",
    re.I,
)
MATH = re.compile(
    r"\d\s*[-+*/^=]\s*\d"
    r"|\b(equation|probability|integral|derivative|polynomial|theorem|divisible|square root|factorial|arithmetic|calculate)\b"
    r"|\b(prime\s+(?:number|factor)|matrix\s+(?:multiplication|determinant|inverse)|solve\s+(?:for|the\s+equation|this\s+math)|prove\s+(?:that|by\s+induction))\b",
    re.I,
)

LEAD_SUBJECT = re.compile(r"^(.{1,80}?)\s+(is|are|was|were)\s")
PERSON = re.compile(r"\(born\b|\([^()]*\b\d{3,4}\s*[–-]")
PERSON_NOUN = re.compile(
    r"\b(actor|actress|singer|songwriter|writer|author|poet|novelist|politician|player|footballer|athlete|scientist|"
    r"physicist|chemist|biologist|mathematician|philosopher|painter|artist|composer|musician|rapper|comedian|"
    r"director|producer|king|queen|emperor|empress|president|prime minister|leader|general|pope|saint|inventor|"
    r"engineer|explorer|lawyer|journalist|model|dancer|prince|princess|priest|astronaut|economist|historian|"
    r"architect|activist|wrestler|boxer|businessman|businesswoman|entrepreneur|pharaoh|monarch|ruler)\b", re.I)
WIKI_SKIP_KIND = re.compile(
    r"\b(is|was|are) (an? |the )?(\w+ )?(commune|comune|municipality|village|town|county|district|parish|hamlet|"
    r"township|list|asteroid|song|single|album|episode|frog|moth|beetle|snail|short film|television series|"
    r"TV series|video game)\b")

GREETINGS = ["Hello", "Hi", "Hey", "Hello!", "Hi!", "Hey!", "Hi there", "Hello there", "Hey there",
             "Greetings", "Howdy", "Good morning", "Good afternoon", "Good evening", "hello", "hi", "hey"]
GREETING_REPLIES = ["Hello, how can I help you?", "Hello! How can I help you today?", "Hi! How can I help you?",
                    "Hi there! What can I do for you?", "Hello! What can I help you with?",
                    "Hey! How can I help you today?"]


def build_identity(model_name=BOT_NAME):
    return [
        (
            ["What is your name?", "What's your name?", "Who are you?", "What are you?", "Tell me about yourself.",
             "Introduce yourself.", "What should I call you?", "Do you have a name?", "Can you tell me your name?",
             "who are you", "whats your name", "Your name?", "What model are you?"],
            [f"My name is {model_name}. How can I help you?",
             f"I am {model_name}.",
             f"I'm {model_name}, an AI assistant created by {CREATOR}.",
             f"You can call me {model_name}."],
        ),
        (
            ["Who created you?", "Who made you?", "Who built you?", "Who developed you?", "Who is your creator?",
             "Who trained you?", "who made you", f"Who is {CREATOR}?", f"Tell me about {CREATOR}."],
            [f"I was created by {CREATOR}.",
             f"{CREATOR} created me. I'm {model_name}.",
             f"I was built and trained by {CREATOR}.",
             f"My creator is {CREATOR}."],
        ),
        (
            ["Are you ChatGPT?", "Are you Siri?", "Are you Alexa?", "Are you GPT-4?", "Are you made by OpenAI?",
             "Are you Google Assistant?", "Are you Claude?", "Are you Gemini?"],
            [f"No, I'm {model_name}, created by {CREATOR}.",
             f"No, I am {model_name}.",
             f"No, my name is {model_name}. I was created by {CREATOR}."],
        ),
        (
            ["Are you a human?", "Are you a real person?", "Are you a robot?", "Are you an AI?", "Are you a bot?",
             "Am I talking to a human?"],
            [f"I'm {model_name}, an AI assistant, not a person.",
             f"No, I am an AI language model called {model_name}.",
             f"I'm not a human. I'm {model_name}, an AI language model."],
        ),
        (
            ["What can you do?", "How can you help me?", "What are you good at?", "What can I ask you?",
             "What do you do?"],
            [f"I'm {model_name}. I can chat with you, answer questions, and explain topics in English.",
             "I can have a conversation, answer questions, and help explain topics in English."],
        ),
        (
            ["How are you?", "How are you doing?", "How's it going?", "How do you do?", "how are you"],
            ["I'm doing well, thank you! How can I help you today?",
             "I'm great, thanks for asking! What can I do for you?",
             "I'm fine, thank you! How about you?"],
        ),
        (
            ["What languages do you speak?", "Do you speak Russian?", "Can you speak other languages?"],
            [f"I'm {model_name} and I can only communicate in English.",
             "Sorry, I can only speak English."],
        ),
    ]


CLOSINGS = [
    (["Thank you", "Thanks!", "Thanks a lot", "Thank you very much", "thanks"],
     ["You're welcome! Let me know if you need anything else.",
      "You're welcome! Is there anything else I can help you with?",
      "Happy to help!"]),
    (["Bye", "Goodbye", "See you later", "Bye!", "Good night"],
     ["Goodbye! Have a great day!", "Bye! Feel free to come back anytime.", "See you later! Take care."]),
]


def make_identity_conversations(n, rng, model_name=BOT_NAME):
    identity = build_identity(model_name)
    convs = []
    for _ in range(n):
        msgs = []
        if rng.random() < 0.4:
            g = rng.choice(GREETINGS)
            reply = f"{g.capitalize().rstrip('!')}! How can I help you today?" if g.lower().startswith("good") \
                else rng.choice(GREETING_REPLIES)
            msgs += [{"role": "user", "content": g}, {"role": "assistant", "content": reply}]
        for qs, answers in rng.sample(identity, rng.randint(1, 2)):
            msgs += [{"role": "user", "content": rng.choice(qs)}, {"role": "assistant", "content": rng.choice(answers)}]
        if rng.random() < 0.25:
            qs, answers = rng.choice(CLOSINGS)
            msgs += [{"role": "user", "content": rng.choice(qs)}, {"role": "assistant", "content": rng.choice(answers)}]
        convs.append(msgs)
    return convs


def detect_file_format(path):
    low = path.lower()
    if low.endswith(".parquet"):
        return "parquet"
    if low.endswith((".jsonl.gz", ".json.gz")):
        return "jsonl_gz"
    if low.endswith(".jsonl"):
        return "jsonl"
    if low.endswith(".txt"):
        return "txt"
    return None


def iter_table_rows(files, required_cols=None, optional_cols=None, batch_size=8192):
    for path in files:
        fmt = detect_file_format(path)
        if fmt == "parquet":
            pf = pq.ParquetFile(path)
            if required_cols is None and optional_cols is None:
                cols = None
            else:
                avail = pf.schema_arrow.names
                req = list(required_cols or [])
                missing = [c for c in req if c not in avail]
                if missing:
                    raise ValueError(f"{path}: missing columns {missing}, available: {avail}")
                cols = list(dict.fromkeys(req + [c for c in (optional_cols or []) if c in avail]))
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                yield batch.to_pylist()
        elif fmt in ("jsonl", "jsonl_gz"):
            opener = gzip.open if fmt == "jsonl_gz" else open
            batch = []
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    batch.append(json.loads(line))
                    if len(batch) == batch_size:
                        yield batch
                        batch = []
            if batch:
                yield batch


def iter_txt_docs(files, chunk_chars=8192, batch_size=256):
    batch = []
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if len(text) <= chunk_chars * 2:
            docs = [text.strip()] if text.strip() else []
        else:
            docs, cur, cur_len = [], [], 0
            for para in re.split(r"\n\s*\n", text):
                para = para.strip()
                if not para:
                    continue
                if cur and cur_len + len(para) + 2 > chunk_chars:
                    docs.append("\n\n".join(cur))
                    cur, cur_len = [], 0
                cur.append(para)
                cur_len += len(para) + 2
            if cur:
                docs.append("\n\n".join(cur))
        for doc in docs:
            batch.append(doc)
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def normalize_messages(raw_msgs):
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None
    out = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            return None
        role = ROLE_MAP.get(str(m.get("role", m.get("from", ""))).strip().lower())
        content = m.get("content", m.get("value"))
        if role is None or content is None or not str(content).strip():
            return None
        out.append({"role": role, "content": str(content)})
    return out or None


def extract_qa_messages(row, entry):
    p_field = entry.get("prompt_field")
    r_field = entry.get("response_field")
    c_field = entry.get("context_field")
    used_p = p_field or next((k for k in ("instruction", "prompt", "question") if row.get(k)), None)
    used_r = r_field or next((k for k in ("response", "output", "answer") if row.get(k)), None)
    if not used_p or not used_r:
        return None
    q = str(row.get(used_p) or "").strip()
    a = str(row.get(used_r) or "").strip()
    if not q or not a:
        return None
    ctx_key = c_field or ("context" if "context" in row else "input")
    ctx = str(row.get(ctx_key) or "").strip() if ctx_key != used_p else ""
    if ctx:
        q = f"{q}\n\n{ctx}"
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def chat_required_cols(entry):
    fmt = entry.get("format")
    if fmt not in (None, "messages", "qa"):
        raise ValueError(f"unknown chat format '{fmt}' in dataset '{entry.get('name')}'")
    if fmt == "messages":
        return [entry.get("messages_field", "messages")], None
    if fmt == "qa" and entry.get("prompt_field") and entry.get("response_field"):
        opt = [entry["context_field"]] if entry.get("context_field") else None
        return [entry["prompt_field"], entry["response_field"]], opt
    return None, None


def extract_chat_messages(row, entry):
    fmt = entry.get("format")
    msg_field = entry.get("messages_field", "messages")
    if fmt == "messages":
        return normalize_messages(row.get(msg_field))
    if fmt == "qa":
        return extract_qa_messages(row, entry)
    if msg_field in row:
        return normalize_messages(row.get(msg_field))
    if "conversations" in row:
        return normalize_messages(row.get("conversations"))
    return extract_qa_messages(row, entry)


def wiki_doc(row):
    title, text = row["title"], row["text"]
    if title.startswith("List of") or "may refer to" in text[:300]:
        return None
    text = clean_wiki_article(text, preserve_headings=False)
    return f"{title}\n\n{text}" if len(text) >= 300 else None


def soda_doc(row):
    lines = [f"{s}: {u}" for s, u in zip(row["speakers"], row["dialogue"])]
    return f"{row['narrative']}\n\n" + "\n".join(lines) if lines else None


def iter_pretrain_entry(entry, raw_dir):
    files = resolve_dataset_files(entry, raw_dir)
    if not files:
        return
    parser = entry.get("parser")
    if parser not in (None, "wiki", "soda"):
        raise ValueError(f"unknown pretrain parser '{parser}' in dataset '{entry.get('name')}'")
    if parser == "wiki":
        for rows in iter_table_rows(files, required_cols=["title", "text"]):
            yield [wiki_doc(r) for r in rows]
        return
    if parser == "soda":
        for rows in iter_table_rows(files, required_cols=["narrative", "dialogue", "speakers"]):
            yield [soda_doc(r) for r in rows]
        return
    txt_files = [f for f in files if detect_file_format(f) == "txt"]
    tab_files = [f for f in files if detect_file_format(f) in ("parquet", "jsonl", "jsonl_gz")]
    if txt_files:
        yield from iter_txt_docs(txt_files, chunk_chars=int(entry.get("chunk_chars", 8192)))
    if tab_files:
        field = entry.get("text_field", "text")
        for rows in iter_table_rows(tab_files, required_cols=[field]):
            yield [r.get(field) for r in rows]


def tokenizer_corpus(cfg, raw_dir, char_budget):
    used = 0
    tok_cfg = cfg.get("tokenizer", {})
    sft_entries = [e for e in cfg.get("sft", []) if e.get("enabled", True)]
    pt_entries = [e for e in cfg.get("pretrain", []) if e.get("enabled", True)]

    chat_ref = tok_cfg.get("chat")
    chat_entry = chat_ref if isinstance(chat_ref, dict) else next((e for e in sft_entries if e.get("name") == chat_ref), None)
    chat_list = ([chat_entry] if chat_entry is not None else []) + [e for e in sft_entries if e is not chat_entry]
    rng = random.Random(0)
    for entry in chat_list:
        for _, msgs, _ in iter_sft_entry(entry, raw_dir, rng, 2000):
            if not msgs:
                continue
            for m in msgs:
                used += len(m["content"])
                yield m["content"]
            if used > char_budget * 0.2:
                break
        if used > char_budget * 0.2:
            break

    text_ref = tok_cfg.get("text")
    text_entry = text_ref if isinstance(text_ref, dict) else next((e for e in pt_entries if e.get("name") == text_ref), None)
    text_list = ([text_entry] if text_entry is not None else []) + [e for e in pt_entries if e is not text_entry]
    for entry in text_list:
        for batch in iter_pretrain_entry(entry, raw_dir):
            for doc in batch:
                if isinstance(doc, str) and doc:
                    used += len(doc)
                    yield doc
            if used > char_budget:
                break
        if used > char_budget:
            break

    if used == 0:
        raise SystemExit(f"no data found in {raw_dir} to train tokenizer")
    for conv in make_identity_conversations(2000, random.Random(0)):
        for m in conv:
            yield m["content"]


def train_tokenizer(cfg, raw_dir, vocab_size, char_budget):
    if vocab_size > 65535:
        raise ValueError(f"vocab_size={vocab_size} exceeds uint16 limit (65535)")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(tokenizer_corpus(cfg, raw_dir, char_budget), trainer=trainer)
    os.makedirs(os.path.dirname(TOKENIZER_PATH), exist_ok=True)
    tok.save(TOKENIZER_PATH)
    print(f"tokenizer saved: {TOKENIZER_PATH} (vocab {tok.get_vocab_size()})")


def prepare_pretrain_source(tok, entry, raw_dir, out_dir, max_tokens, val_every):
    name = entry["name"]
    files = [f for f in resolve_dataset_files(entry, raw_dir) if detect_file_format(f) is not None]
    if not files:
        print(f"pretrain {name}: no supported files in {resolve_dataset_path(entry['path'], raw_dir)}, skipped")
        return None
    counts = {"train": 0, "val": 0, "docs": 0, "skipped": 0}
    t0 = time.time()
    last = 0
    with contextlib.ExitStack() as stack:
        outs = {
            k: stack.enter_context(open(os.path.join(out_dir, f"pt_{name}_{k}.bin"), "wb", buffering=16 * 1024 * 1024))
            for k in ("train", "val")
        }
        for batch in iter_pretrain_entry(entry, raw_dir):
            docs = [d for d in batch if isinstance(d, str) and d.strip()]
            counts["skipped"] += len(batch) - len(docs)
            parts = {"train": [], "val": []}
            for e in tok.encode_batch(docs, add_special_tokens=False):
                split = "val" if counts["docs"] % val_every == 1 else "train"
                parts[split].append(np.array([EOT] + e.ids, dtype=np.uint16))
                counts["docs"] += 1
            for split, arrs in parts.items():
                if arrs:
                    buf = np.concatenate(arrs)
                    outs[split].write(buf.tobytes())
                    counts[split] += len(buf)
            if counts["train"] - last >= 50_000_000:
                last = counts["train"]
                rate = counts["train"] / max(time.time() - t0, 1e-9)
                print(f"pretrain {name}: {counts['docs']:,} docs, {counts['train'] / 1e6:,.0f}M tokens "
                      f"({rate / 1e6:.2f}M tok/s)", flush=True)
            if max_tokens and counts["train"] >= max_tokens:
                break
    print(f"pretrain {name} done: {counts}", flush=True)
    return counts


def first_user(msgs):
    return next((m["content"] for m in msgs if m["role"] == "user"), "")


def topic_filter(msgs):
    q = first_user(msgs)
    for reason, rx in (("roleplay", ROLEPLAY), ("code", CODE), ("math", MATH)):
        if rx.search(q):
            return reason
    return None


def trim_conversation(msgs, max_words):
    out = []
    for m in msgs:
        if m["role"] not in ("system", "user", "assistant") or not m["content"].strip():
            return None, "bad_format"
        if m["role"] == "assistant":
            if FOREIGN_IDENTITY.search(m["content"]):
                return None, "foreign_identity"
            if max_words and len(m["content"].split()) > max_words:
                break
        out.append(m)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if not any(m["role"] == "assistant" for m in out):
        return None, "long_answer"
    return out, None


def iter_smoltalk(files, name):
    for rows in iter_table_rows(files, required_cols=["messages", "source"]):
        for r in rows:
            src, msgs = r["source"], r["messages"]
            if src not in SMOLTALK_SOURCES:
                yield name, None, "other_source"
                continue
            yield ("everyday" if src == "everyday-conversations" else name), msgs, None


def iter_sciq(files, name):
    for rows in iter_table_rows(files, required_cols=["question", "correct_answer", "support"]):
        for r in rows:
            q, ans = r["question"].strip(), r["correct_answer"].strip()
            if "__" in q or not ans:
                yield name, None, "blank"
                continue
            reply = ans[0].upper() + ans[1:] + ("" if ans.endswith((".", "!", "?")) else ".")
            sent = next((x.strip() for x in SENT_SPLIT.split(r["support"] or "") if ans.lower() in x.lower()), None)
            if sent and len(sent.split()) <= 60:
                reply = f"{reply} {sent}"
            yield name, [{"role": "user", "content": q}, {"role": "assistant", "content": reply}], None


def iter_no_robots(files, name):
    for rows in iter_table_rows(files, required_cols=["messages", "category"]):
        for r in rows:
            if r["category"] in NO_ROBOTS_SKIP:
                yield name, None, "category"
            elif any(m["role"] == "system" for m in r["messages"]):
                yield name, None, "persona"
            else:
                yield name, r["messages"], None


def iter_oasst2(files, rng, name):
    cols = ["message_id", "parent_id", "text", "role", "lang", "deleted", "review_result", "rank"]
    children = collections.defaultdict(list)
    for rows in iter_table_rows(files, required_cols=cols):
        for r in rows:
            if r["lang"] == "en" and not r["deleted"] and r["review_result"] is not False:
                children[r["parent_id"]].append(r)
    for root in children[None]:
        if root["role"] != "prompter":
            continue
        msgs, node = [], root
        while node is not None:
            msgs.append({"role": "user" if node["role"] == "prompter" else "assistant", "content": node["text"]})
            kids = children.get(node["message_id"], [])
            if node["role"] == "prompter":
                kids = sorted((k for k in kids if k["role"] == "assistant"), key=lambda k: (k["rank"] is None, k["rank"] or 0))
                node = kids[0] if kids else None
            else:
                kids = [k for k in kids if k["role"] == "prompter"]
                node = rng.choice(kids) if kids else None
        yield name, msgs, None


def iter_helpsteer2(files, name):
    best = {}
    for rows in iter_table_rows(files):
        for r in rows:
            h, c, coh = r.get("helpfulness", 0), r.get("correctness", 0), r.get("coherence", 0)
            if h < 3 or c < 3 or coh < 3:
                yield name, None, "low_score"
                continue
            p, resp = (r.get("prompt") or "").strip(), (r.get("response") or "").strip()
            if not p or not resp:
                continue
            score = h + c + coh
            if p not in best or score > best[p][0]:
                best[p] = (score, resp)
    for p, (_, resp) in best.items():
        yield name, [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], None


def wiki_qa(title, text, rng, min_chars):
    if not title or not title.strip() or len(text) < min_chars or title.startswith("List of") or re.search(r"[\d()]", title):
        return None
    cleaned = clean_wiki_article(text, preserve_headings=False)
    if not cleaned:
        return None
    lead = cleaned.split("\n")[0]
    sents = SENT_SPLIT.split(lead)
    m = LEAD_SUBJECT.match(sents[0])
    if not m or WIKI_SKIP_KIND.search(sents[0]) or "may refer to" in lead:
        return None
    subject = re.split(r",| or ", re.sub(r"\s*\([^()]*\)", "", m.group(1)))[0].strip()
    verb = m.group(2)
    words = subject.split()
    core = words[1:] if words and words[0] in ("A", "An", "The") else words
    if not core or len(core) > len(title.split()) + 2 or title.split()[0].lower()[:4] not in subject.lower():
        return None
    person = "(born" in sents[0] or bool(PERSON.search(sents[0]) and PERSON_NOUN.search(sents[0]))
    head = 0
    if words[0] in ("A", "An", "The"):
        words[0] = words[0].lower()
        head = 1
    if not person and len(words) == head + 1 and re.search(r"\b" + re.escape(words[head].lower()) + r"\b", text):
        words[head] = words[head].lower()
    subject = " ".join(words)
    answer = []
    for s in sents:
        answer.append(s.strip())
        n = len(" ".join(answer).split())
        if n >= 25 or len(answer) == 3:
            break
    answer = " ".join(answer)
    if len(answer.split()) > 80 or len(answer.split()) < 6 or not answer.endswith("."):
        return None
    bare = re.sub(r"^(a|an|the) ", "", subject)
    roll = rng.random()
    if person:
        q = f"Who {verb} {subject}?" if roll < 0.7 else rng.choice([f"Tell me about {subject}.",
                                                                  f"What do you know about {subject}?"])
    elif roll < 0.6:
        q = f"What {verb} {subject}?"
    else:
        q = rng.choice([f"Tell me about {bare}.", f"What do you know about {bare}?",
                        f"Can you explain what {subject} {verb}?", f"Explain {bare} to me."])
    if rng.random() < 0.15:
        q = q.lower()
    if rng.random() < 0.1:
        q = q.rstrip("?.")
    return [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]


def iter_wiki_qa(files, rng, min_chars, name):
    for rows in iter_table_rows(files, required_cols=["title", "text"]):
        for r in rows:
            conv = wiki_qa(r["title"], r["text"], rng, min_chars)
            yield name, conv, None if conv else "filtered"


def iter_sft_entry(entry, raw_dir, rng, wiki_qa_min_chars):
    name = entry["name"]
    files = resolve_dataset_files(entry, raw_dir)
    if not files:
        print(f"sft {name}: no files in {resolve_dataset_path(entry['path'], raw_dir)}, skipped")
        return
    parser = entry.get("parser")
    if parser not in (None, "smoltalk", "oasst2", "helpsteer2", "wiki_qa", "no_robots", "sciq"):
        raise ValueError(f"unknown sft parser '{parser}' in dataset '{name}'")
    if parser == "smoltalk":
        yield from iter_smoltalk(files, name)
        return
    if parser == "oasst2":
        yield from iter_oasst2(files, rng, name)
        return
    if parser == "helpsteer2":
        yield from iter_helpsteer2(files, name)
        return
    if parser == "wiki_qa":
        yield from iter_wiki_qa(files, rng, wiki_qa_min_chars, name)
        return
    if parser == "no_robots":
        yield from iter_no_robots(files, name)
        return
    if parser == "sciq":
        yield from iter_sciq(files, name)
        return

    req_cols, opt_cols = chat_required_cols(entry)
    for rows in iter_table_rows(files, required_cols=req_cols, optional_cols=opt_cols):
        for r in rows:
            msgs = extract_chat_messages(r, entry)
            if msgs is None:
                yield name, None, "bad_format"
            else:
                yield name, msgs, None


class SFTWriter:
    def __init__(self, prefix, pad):
        self.prefix = prefix
        self.pad = pad
        self.tok_f = open(prefix + ".bin", "wb", buffering=16 * 1024 * 1024)
        self.mask_f = open(prefix + "_mask.bin", "wb", buffering=16 * 1024 * 1024)
        self.starts = []
        self.n = 0
        self.trained = 0

    def add(self, ids, mask):
        self.starts.append(self.n)
        self.tok_f.write(np.array(ids, dtype=np.uint16).tobytes())
        self.mask_f.write(np.array(mask, dtype=np.uint8).tobytes())
        self.n += len(ids)
        self.trained += int(np.sum(mask, dtype=np.int64))

    def close(self):
        self.tok_f.write(np.full(self.pad, EOT, dtype=np.uint16).tobytes())
        self.mask_f.write(np.zeros(self.pad, dtype=np.uint8).tobytes())
        self.tok_f.close()
        self.mask_f.close()
        np.save(self.prefix + "_idx.npy", np.array(self.starts, dtype=np.int64))
        return {"conversations": len(self.starts), "tokens": self.n, "trained_tokens": self.trained}


def encode_conversations(tok, convs, max_len, batch_size=256):
    out = []
    for start in range(0, len(convs), batch_size):
        chunk = convs[start:start + batch_size]
        flat = [m["content"].strip() for c in chunk for m in c]
        encs = tok.encode_batch(flat, add_special_tokens=False)
        pos = 0
        for c in chunk:
            contents = [encs[pos + j].ids for j in range(len(c))]
            pos += len(c)
            out.append(assemble_chat([m["role"] for m in c], contents, max_len))
    return out


def load_base_sft_seqs(prefix, limit, max_len, rng):
    if not os.path.exists(prefix + ".bin") or not os.path.exists(prefix + "_idx.npy"):
        return []
    tokens = np.memmap(prefix + ".bin", dtype=np.uint16, mode="r")
    mask = np.memmap(prefix + "_mask.bin", dtype=np.uint8, mode="r")
    starts = np.load(prefix + "_idx.npy")
    n = len(starts)
    idxs = list(range(n))
    rng.shuffle(idxs)
    out = []
    for idx in idxs[:limit]:
        s = int(starts[idx])
        e = int(starts[idx + 1]) if idx + 1 < n else len(tokens)
        e = min(e, s + max_len)
        t_seg = tokens[s:e]
        m_seg = mask[s:e]
        nz = np.flatnonzero(m_seg)
        if len(nz) == 0:
            continue
        end_pos = int(nz[-1]) + 1
        out.append((t_seg[:end_pos].tolist(), m_seg[:end_pos].tolist()))
    return out


def prepare_sft(tok, cfg, raw_dir, out_dir, args):
    rng = random.Random(1234)
    stats = collections.defaultdict(collections.Counter)
    items = []
    oversample_map = {}

    for entry in cfg.get("sft", []):
        if not entry.get("enabled", True):
            continue
        if args.commercial_only and not entry.get("commercial", True):
            continue
        ov = entry.get("oversample")
        if isinstance(ov, dict):
            for k, v in ov.items():
                oversample_map[k] = int(v)
        elif ov is not None:
            oversample_map[entry["name"]] = int(ov)
        apply_topic = bool(entry.get("topic_filter", False))
        max_words = entry.get("max_answer_words", args.max_answer_words)
        for kind, msgs, reason in iter_sft_entry(entry, raw_dir, rng, args.wiki_qa_min_chars):
            if msgs is not None and apply_topic:
                reason = topic_filter(msgs)
                msgs = None if reason else msgs
            if msgs is not None:
                msgs, reason = trim_conversation(msgs, max_words)
            if msgs is None:
                stats[kind][reason] += 1
                continue
            stats[kind]["kept"] += 1
            items.append((kind, msgs))

    for conv in make_identity_conversations(args.identity_conversations, rng, model_name=args.model_name):
        items.append(("identity", conv))
        stats["identity"]["kept"] += 1

    val_ids = set(range(0, len(items), args.sft_val_every))
    expanded = []
    for i, (kind, msgs) in enumerate(items):
        split = "val" if i in val_ids and kind != "identity" else "train"
        copies = 1 if split == "val" else max(1, oversample_map.get(kind, 1))
        expanded.extend((split, kind, msgs) for _ in range(copies))
    rng.shuffle(expanded)

    max_len = args.seq_len + 1
    writers = {k: SFTWriter(os.path.join(out_dir, f"sft_{k}"), max_len) for k in ("train", "val")}
    for start in range(0, len(expanded), 8000):
        chunk = expanded[start:start + 8000]
        encoded = encode_conversations(tok, [c for _, _, c in chunk], max_len, batch_size=8000)
        for (split, kind, _), enc in zip(chunk, encoded):
            if enc is None:
                stats[kind]["too_long_tokens"] += 1
                continue
            writers[split].add(*enc)
            stats[kind][f"{split}_written"] += 1
    result = {k: w.close() for k, w in writers.items()}
    result["sources"] = {k: dict(v) for k, v in stats.items()}
    print("sft done:", json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=DATASETS_PATH)
    p.add_argument("--model", choices=MODEL_CHOICES, default="quartz")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--tokenizer-chars", type=float, default=3e8)
    p.add_argument("--sources", default=None)
    p.add_argument("--max-source-tokens", type=float, default=0)
    p.add_argument("--max-answer-words", type=int, default=None)
    p.add_argument("--wiki-qa-min-chars", type=int, default=2000)
    p.add_argument("--identity-conversations", type=int, default=500)
    p.add_argument("--commercial-only", action="store_true")
    p.add_argument("--sft-val-every", type=int, default=100)
    p.add_argument("--retrain-tokenizer", action="store_true")
    p.add_argument("--skip-pretrain", action="store_true")
    p.add_argument("--skip-sft", action="store_true")
    args = p.parse_args()

    cfg = load_datasets_config(args.datasets)
    raw_dir = args.raw_dir or cfg.get("raw_dir", "data/raw")
    model_key, model_name = resolve_model(args.model)
    args.model_name = model_name
    args.out_dir = args.out_dir or os.path.join("data", model_key)
    if args.seq_len is None:
        args.seq_len = MODEL_SEQ_LEN[model_key]
    if args.max_answer_words is None:
        args.max_answer_words = 300 if args.seq_len >= 2048 else 150

    os.makedirs(args.out_dir, exist_ok=True)
    if args.retrain_tokenizer or not os.path.exists(TOKENIZER_PATH):
        train_tokenizer(cfg, raw_dir, args.vocab_size, int(args.tokenizer_chars))
    tok = load_tokenizer()

    meta_path = os.path.join(args.out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {}
    meta.update({
        "model": model_key,
        "model_name": model_name,
        "vocab_size": tok.get_vocab_size(),
        "seq_len": args.seq_len,
        "varlen": False,
    })
    meta.setdefault("pretrain", {})
    if not args.skip_pretrain:
        pt_entries = cfg.get("pretrain", [])
        if args.sources is None:
            selected = [e for e in pt_entries if e.get("enabled", True)]
        else:
            by_name = {e["name"]: e for e in pt_entries}
            selected = []
            for name in args.sources.split(","):
                name = name.strip()
                if not name:
                    continue
                if name not in by_name:
                    raise SystemExit(f"unknown pretrain source '{name}', available in {args.datasets}: {', '.join(by_name)}")
                selected.append(by_name[name])
        for entry in selected:
            counts = prepare_pretrain_source(tok, entry, raw_dir, args.out_dir, int(args.max_source_tokens), 200)
            if counts:
                meta["pretrain"][entry["name"]] = counts
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
    if not args.skip_sft:
        meta["sft"] = prepare_sft(tok, cfg, raw_dir, args.out_dir, args)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
