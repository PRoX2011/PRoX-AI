import argparse
import os
import re
import sys

import torch

from common import END, EOT, build_prompt, infer_model_name, load_tokenizer
from model import Config, PRoXAI
from tools import wiki

DEFAULT_CKPTS = [
    "checkpoints/quartz/context_8k/final.pt",
    "checkpoints/quartz/sft/final.pt",
    "checkpoints/quartz/wiki_sft/final.pt",
    "checkpoints/fluorite/sft/final.pt",
    "checkpoints/fluorite/wiki_sft/final.pt",
]

FOLLOWUP_RE = re.compile(
    r"\b(tell me more|more details|what else|elaborate|continue|go on|explain further)\b",
    re.IGNORECASE,
)

MODEL_COLORS = {
    "PRoX-AI Fluorite": "\033[1;32m",
    "PRoX-AI Quartz": "\033[1;36m",
}
ANSI_RESET = "\033[0m"


def format_model_name(model_name):
    color = MODEL_COLORS.get(model_name)
    if not color or not sys.stdout.isatty():
        return model_name
    return f"{color}{model_name}{ANSI_RESET}"


def _strip_old_tool_results(history):
    return [
        m for m in history
        if not (m["role"] == "assistant" and m["content"].startswith(wiki.WIKI_CALL_OPEN))
        and not (m["role"] == "user" and m["content"].startswith(wiki.WIKI_RESULT_OPEN))
    ]


def stream_reply(model, tok, prompt_ids, args, stop_ids, device, prefix="", allow_wiki=False):
    out = []
    printed = ""
    found_query = None
    header_shown = False

    def emit(text):
        nonlocal printed, header_shown
        if len(text) > len(printed) and text.startswith(printed):
            chunk = text[len(printed):]
            if not header_shown and prefix:
                print(prefix, end="", flush=True)
                header_shown = True
            print(chunk, end="", flush=True)
            printed = text

    stream = model.stream(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_ids=stop_ids,
    )
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for tid in stream:
                out.append(tid)
                text = tok.decode(out)
                if text.endswith("\ufffd"):
                    continue
                if allow_wiki:
                    found_query = wiki.extract_wiki_call(text)
                    if found_query is not None:
                        break
                    call_start = text.find(wiki.WIKI_CALL_OPEN)
                    if call_start >= 0:
                        visible = text[:call_start]
                    else:
                        visible = text
                        for size in range(min(len(text), len(wiki.WIKI_CALL_OPEN) - 1), 0, -1):
                            if text.endswith(wiki.WIKI_CALL_OPEN[:size]):
                                visible = text[:-size]
                                break
                    emit(visible)
                else:
                    emit(text)
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()

    text = tok.decode(out)
    if allow_wiki:
        query = found_query or wiki.extract_wiki_call(text)
        if query is not None:
            emit(text[:text.index(wiki.WIKI_CALL_OPEN)])
            if header_shown:
                print(flush=True)
            return wiki.wiki_call(query), query
    emit(text)
    print(flush=True)
    return text, None


def run_turn(model, tok, history, args, device, model_name, system_prompt, user, use_wiki=False, forced_query=None):
    if use_wiki and history and forced_query is None and model.cfg.max_seq_len < 4096 and not FOLLOWUP_RE.search(user):
        history[:] = _strip_old_tool_results(history)

    history.append({"role": "user", "content": user})
    calls = 0
    while True:
        query = forced_query
        forced_query = None
        if query is None:
            msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + history
            ids = build_prompt(tok, msgs, max(16, model.cfg.max_seq_len - args.max_new_tokens))
            reply, query = stream_reply(
                model, tok, ids, args, (END, EOT), device,
                prefix=f"{format_model_name(model_name)}: ",
                allow_wiki=use_wiki and calls < args.max_tool_calls,
            )
        else:
            reply = ""

        if query is None:
            history.append({"role": "assistant", "content": reply.strip()})
            return reply

        calls += 1
        history[:] = _strip_old_tool_results(history)
        history.append({"role": "assistant", "content": wiki.wiki_call(query)})
        print(f"Wikipedia search: {query}", flush=True)
        try:
            article = wiki.search_wikipedia(query, args.lang, args.wiki_sentences, args.wiki_max_chars)
            result = article["result"]
            print(f"Wikipedia: {article['title']} - {article['url']}", flush=True)
        except RuntimeError as exc:
            result = wiki.format_wiki_error(str(exc))
            print(f"Wikipedia: {exc}", flush=True)
        history.append({"role": "user", "content": result})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--system", default=None)
    p.add_argument("--complete", action="store_true")
    p.add_argument("--wiki", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--lang", default="en")
    p.add_argument("--wiki-sentences", type=int, default=6)
    p.add_argument("--wiki-max-chars", type=int, default=None)
    p.add_argument("--max-tool-calls", type=int, default=2)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    path = args.ckpt or next((c for c in DEFAULT_CKPTS if os.path.exists(c)), None)
    if path is None or not os.path.exists(path):
        raise SystemExit(f"checkpoint not found: {path or DEFAULT_CKPTS[0]}")
    ckpt = torch.load(path, map_location="cpu", mmap=True)
    cfg = Config(**ckpt["config"])
    model = PRoXAI(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = load_tokenizer(args.tokenizer) if args.tokenizer else load_tokenizer()
    model_name = ckpt.get("model_name") or infer_model_name(cfg)

    stage = ckpt.get("stage")
    if stage == "pretrain" and not args.complete:
        args.complete = True
        print("note: this checkpoint is from the pretrain stage -> text completion mode")
    if args.complete:
        args.wiki = False
    elif args.wiki is None:
        if stage == "wiki_sft":
            args.wiki = True
        elif stage in ("context_8k",):
            args.wiki = False
        else:
            parts = os.path.normpath(path).split(os.sep)[-2:]
            args.wiki = any("wiki" in part.lower() for part in parts)
    if args.wiki_max_chars is None:
        args.wiki_max_chars = 10000 if cfg.max_seq_len >= 4096 else 1800
    if args.temperature is None:
        args.temperature = 0.15 if args.wiki else 0.3
    if args.repetition_penalty is None:
        args.repetition_penalty = 1.3 if args.complete else (1.12 if args.wiki else 1.1)
    if args.max_new_tokens is None:
        args.max_new_tokens = 100 if args.complete else (320 if cfg.max_seq_len >= 4096 else (192 if args.wiki else 384))

    system_prompt = args.system if args.system is not None else (wiki.wiki_system(model_name) if args.wiki else None)
    size_m = round(model.num_params() / 1e7) * 10
    print(f"{format_model_name(model_name)} ({size_m}M, ctx={cfg.max_seq_len})")

    history = []
    if args.prompt:
        if args.complete:
            print(args.prompt, end="", flush=True)
            stream_reply(model, tok, [EOT] + tok.encode(args.prompt).ids, args, (EOT,), device)
        else:
            run_turn(model, tok, history, args, device, model_name, system_prompt, args.prompt, use_wiki=args.wiki)
        return

    cmds = "/wiki QUERY, /reset, /exit" if args.wiki else "/reset, /exit"
    print(f"Commands: {cmds}")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = []
            print("(new dialog)")
            continue
        if args.complete:
            print(user, end="", flush=True)
            stream_reply(model, tok, [EOT] + tok.encode(user).ids, args, (EOT,), device)
            continue
        if args.wiki and (user == "/wiki" or user.startswith("/wiki ")):
            query = user[5:].strip()
            if query:
                run_turn(model, tok, history, args, device, model_name, system_prompt,
                         f"Tell me about {query}.", use_wiki=True, forced_query=query)
            else:
                print("usage: /wiki QUERY")
            continue
        run_turn(model, tok, history, args, device, model_name, system_prompt, user, use_wiki=args.wiki)


if __name__ == "__main__":
    main()
