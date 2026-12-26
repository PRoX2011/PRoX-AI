# Quartz (304M)

Two checkpoints: **Quartz** (chat) and **Quartz Wiki** (chat with wiki search).

## Specs

| Parameter | Value |
|---|---|
| Parameters | 304.1M (304,137,216) |
| Context | 2,048 (pretrain, sft) -> 8,192 (context_8k, wiki_sft) |
| Vocab | 32,768 |
| `dim` / `n_layers` | 1,024 / 24 |
| `n_heads` / `n_kv_heads` | 16 / 4 |
| `hidden_dim` | 2,816 |
| `rope_theta` | 50,000 -> 500,000 |
| Norm / embeddings | RMSNorm, weight-tied |

## Datasets

Configured in [datasets.json](../datasets.json).

### Pretrain (6.10B effective tokens)

| Dataset | Source | Tokens | Epochs | Share |
|---|---|---:|---:|---:|
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | 3.01B | 1 | 49.3% |
| Cosmopedia v2 | `HuggingFaceTB/smollm-corpus` | 1.11B | 1 | 18.1% |
| Wikipedia EN | `wikimedia/wikipedia` (`20231101.en`) | 1.03B | 1 | 16.9% |
| SODA | `allenai/soda` | 0.28B | 2 | 9.2% |
| peS2o | `allenai/peS2o` | 0.85B | 0.4 | 5.6% |
| Simple Wikipedia | `wikimedia/wikipedia` (`20231101.simple`) | 0.05B | 1 | 0.8% |

### Base SFT (329,771 conversations, 215.5M tokens)

| Source | Dataset | Conversations | Share |
|---|---|---:|---:|
| `smoltalk` | `HuggingFaceTB/smol-smoltalk` | 178,132 | 54.0% |
| `ultrachat` | `HuggingFaceH4/ultrachat_200k` | 105,341 | 31.9% |
| `wiki_qa` | `wikimedia/wikipedia` (`20231101.simple`) | 15,098 | 4.6% |
| `dolly` | `databricks/databricks-dolly-15k` | 13,715 | 4.2% |
| `everyday` | `HuggingFaceTB/smol-smoltalk` (4x) | 8,916 | 2.7% |
| `helpsteer2` | `nvidia/HelpSteer2` | 4,707 | 1.4% |
| `oasst2` | `OpenAssistant/oasst2` | 3,362 | 1.0% |
| `identity` | Generated identity dialogues | 500 | 0.2% |

### Context extension (`context_8k`, 3,797 chunks, 31.1M tokens)

| Component | Source | Chunks | Share |
|---|---|---:|---:|
| Pretrain replay | Cosmopedia v2 (500), Wikipedia EN (400), FineWeb-Edu (300) | 1,200 | 31.6% |
| Long chat + SFT | UltraChat (up to 4,500 dialogues >= 3k chars) + base SFT (22,000) | 2,597 | 68.4% |

### Wiki SFT (25,712 sequences, 31.5M tokens)

| Bucket | Source | Sequences | Share |
|---|---|---:|---:|
| `squad_focused` | `rajpurkar/squad_v2` | 5,761 | 22.4% |
| `sciq_qa` | `allenai/sciq` | 4,375 | 17.0% |
| `dolly_qa` | `databricks/databricks-dolly-15k` | 3,976 | 15.5% |
| `wiki_multi` | `wikimedia/wikipedia` (`20231101.en`) | 3,717 | 14.5% |
| `squad_long` | `rajpurkar/squad_v2` + `20231101.en` | 3,428 | 13.3% |
| `base_sft` | Base SFT replay | 2,499 | 9.7% |
| `topic_switch` | `wikimedia/wikipedia` (`20231101.en`) | 1,168 | 4.5% |
| `direct` | Identity / direct chat | 441 | 1.7% |
| `search_fail` | Missing-article refusals | 347 | 1.3% |

## Training

| Stage | Context / `theta` | `batch_tokens` | `lr` | `warmup` | `wd` | Budget |
|---|---|---:|---:|---:|---:|---|
| `pretrain` | 2,048 / 50k | 131,072 | `5e-4` | 1,000 | `0.1` | 1 epoch |
| `sft` | 2,048 / 50k | 65,536 | `3e-4` | 100 | `0.0` | 2 epochs |
| `context_8k` | 8,192 / 500k | 65,536 | `6e-5` | 30 | `0.01` | 160 steps |
| `wiki_sft` | 8,192 / 500k | 24,576 | `7e-5` | 45 | `0.01` | 900 steps |

```bash
python3 scripts/download_data.py
python3 scripts/prepare_data.py --model quartz --commercial-only

python3 src/train.py --stage pretrain --model quartz
python3 src/train.py --stage sft --model quartz

python3 scripts/prepare_context_8k.py --model quartz
python3 src/train.py --stage context_8k --model quartz

python3 scripts/prepare_wiki_sft.py --model quartz
python3 src/train.py --stage wiki_sft --model quartz
```

Re-running a `train.py` command resumes from `ckpt.pt` (`--restart` starts over). On GPUs with <= 12.5 GB VRAM, `CompactAdamW` and gradient checkpointing enable automatically at 8k context. For multi-GPU DDP, replace `python3` with `torchrun --nproc_per_node=N`.

## Running

```bash
python3 src/chat.py --ckpt checkpoints/quartz/context_8k/final.pt
python3 src/chat.py --ckpt checkpoints/quartz/wiki_sft/final.pt
```
