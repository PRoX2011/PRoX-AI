import argparse
import os
import sys

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from common import DATASETS_PATH, load_datasets_config


def iter_config_entries(cfg):
    for section in ("pretrain", "sft"):
        for entry in cfg.get(section, []):
            if isinstance(entry, dict):
                yield entry
    for entry in cfg.get("context_8k", {}).get("long_chat", []):
        if isinstance(entry, dict):
            yield entry
    wiki_sft = cfg.get("wiki_sft", {})
    if isinstance(wiki_sft, dict):
        for val in wiki_sft.values():
            if isinstance(val, dict):
                yield val
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        yield item


def plan(cfg, out_dir, args):
    overrides = {
        "fineweb": args.fineweb_files,
        "wiki": args.wiki_files,
        "pes2o": args.pes2o_files,
        "cosmopedia": args.cosmopedia_files,
        "ultrachat": args.ultrachat_files,
    }
    files = []
    seen = set()
    for entry in iter_config_entries(cfg):
        if not entry.get("enabled", True) or "hf" not in entry:
            continue
        name = entry.get("name", "")
        if name == "soda" and not args.soda:
            continue
        hf = entry["hf"]
        repo = hf["repo"]
        override = overrides.get(name)
        if "file_pattern" in hf:
            count = override if override is not None else int(hf.get("count", 1))
            rel_files = [hf["file_pattern"].format(i=i) for i in range(count)]
        else:
            rel_files = list(hf.get("files", []))
            limit = override if override is not None else hf.get("count")
            if limit is not None:
                rel_files = rel_files[:int(limit)]
        raw_path = os.path.expanduser(entry["path"])
        if os.path.isabs(raw_path) or raw_path.startswith(("./", "../")):
            local_dir = raw_path
        else:
            local_dir = os.path.join(out_dir, raw_path)
        for filename in rel_files:
            key = (repo, filename, local_dir)
            if key not in seen:
                seen.add(key)
                files.append(key)
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=DATASETS_PATH)
    p.add_argument("--out", default=None)
    p.add_argument("--fineweb-files", type=int, default=None)
    p.add_argument("--wiki-files", type=int, default=None)
    p.add_argument("--pes2o-files", type=int, default=None)
    p.add_argument("--cosmopedia-files", type=int, default=None)
    p.add_argument("--ultrachat-files", type=int, default=None)
    p.add_argument("--no-soda", dest="soda", action="store_false")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = load_datasets_config(args.datasets)
    out_dir = args.out or cfg.get("raw_dir", "data/raw")
    files = plan(cfg, out_dir, args)
    if not files:
        print("no Hugging Face datasets configured")
        return

    api = HfApi()
    sizes = {}
    for repo in sorted({r for r, _, _ in files}):
        names = {f for r, f, _ in files if r == repo}
        for info in api.get_paths_info(repo, sorted(names), repo_type="dataset"):
            sizes[(repo, info.path)] = info.size or 0
    todo = 0
    for repo, filename, local_dir in files:
        local = os.path.join(local_dir, filename)
        done = os.path.exists(local) and os.path.getsize(local) == sizes.get((repo, filename))
        todo += 0 if done else sizes.get((repo, filename), 0)
        print(f"{'have' if done else 'get '} {sizes.get((repo, filename), 0) / 1e9:6.2f} GB  {repo}/{filename}")
    total = sum(sizes.values())
    print(f"planned raw data: {total / 1e9:.1f} GB, left to download: {todo / 1e9:.1f} GB")
    if args.dry_run:
        return

    for repo, filename, local_dir in files:
        hf_hub_download(repo, filename, repo_type="dataset", local_dir=local_dir)
    print("done")


if __name__ == "__main__":
    main()
