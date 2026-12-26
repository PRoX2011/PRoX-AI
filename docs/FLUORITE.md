# Fluorite (151M)

Two checkpoints: **Fluorite** (сhat) and **Fluorite Wiki** (chat with wiki search).

## Specs

| Parameter | Value |
|---|---|
| Parameters | 151.0M (151,026,432) |
| Context | 1,024 |
| Vocab | 32,768 |
| `dim` / `n_layers` | 768 / 20 |
| `n_heads` / `n_kv_heads` | 12 / 4 |
| `hidden_dim` | 2,048 |
| `rope_theta` | 10,000 |
| Norm / embeddings | RMSNorm, weight-tied |

## Datasets

Configured in [datasets.json](../datasets.json).

### Pretrain (7.51B effective tokens)

| Dataset | Source | Tokens | Epochs | Share |
|---|---|---:|---:|---:|
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | 3.01B | 1 | 40.1% |
| Wikipedia EN | `wikimedia/wikipedia` (`20231101.en`) | 1.03B | 2 | 27.4% |
| Cosmopedia v2 | `HuggingFaceTB/smollm-corpus` | 1.11B | 1 | 14.7% |
| peS2o | `allenai/peS2o` | 0.85B | 1 | 11.3% |
| SODA | `allenai/soda` | 0.28B | 1 | 3.7% |
| Simple Wikipedia | `wikimedia/wikipedia` (`20231101.simple`) | 0.05B | 4 | 2.7% |

### Base SFT (164,958 conversations, 47.6M tokens)

| Source | Dataset | Conversations | Share |
|---|---|---:|---:|
| `smoltalk` | `HuggingFaceTB/smol-smoltalk` | 54,357 | 33.0% |
| `ultrachat` | `HuggingFaceH4/ultrachat_200k` | 54,075 | 32.8% |
| `wiki_qa` | `wikimedia/wikipedia` (`20231101.simple`) | 15,097 | 9.2% |
| `dolly` | `databricks/databricks-dolly-15k` | 12,828 | 7.8% |
| `sciq` | `allenai/sciq` | 11,498 | 7.0% |
| `everyday` | `HuggingFaceTB/smol-smoltalk` (4x) | 8,924 | 5.4% |
| `no_robots` | `HuggingFaceH4/no_robots` | 3,900 | 2.4% |
| `helpsteer2` | `nvidia/HelpSteer2` | 1,949 | 1.2% |
| `oasst2` | `OpenAssistant/oasst2` | 1,830 | 1.1% |
| `identity` | Generated identity dialogues | 500 | 0.3% |

### Wiki SFT (25,083 sequences, 9.95M tokens)

| Bucket | Source | Sequences | Share |
|---|---|---:|---:|
| `squad_focused` | `rajpurkar/squad_v2` | 9,189 | 36.6% |
| `sciq_qa` | `allenai/sciq` | 4,395 | 17.5% |
| `wiki_multi` | `wikimedia/wikipedia` (`20231101.simple`) | 3,698 | 14.7% |
| `dolly_qa` | `databricks/databricks-dolly-15k` | 3,354 | 13.4% |
| `base_sft` | Base SFT replay | 2,499 | 10.0% |
| `topic_switch` | `wikimedia/wikipedia` (`20231101.simple`) | 1,163 | 4.6% |
| `direct` | Identity / direct chat | 439 | 1.8% |
| `search_fail` | Missing-article refusals | 346 | 1.4% |

## Training

| Stage | `batch_tokens` | `lr` | `warmup` | `wd` | Budget |
|---|---:|---:|---:|---:|---|
| `pretrain` | 131,072 | `8e-4` | 500 | `0.1` | 1 epoch |
| `sft` | 65,536 | `3e-4` | 100 | `0.0` | 2 epochs |
| `wiki_sft` | 24,576 | `3e-5` | 20 | `0.01` | 450 steps |

```bash
python3 scripts/download_data.py
python3 scripts/prepare_data.py --model fluorite

python3 src/train.py --stage pretrain --model fluorite
python3 src/train.py --stage sft --model fluorite

python3 scripts/prepare_wiki_sft.py --model fluorite
python3 src/train.py --stage wiki_sft --model fluorite
```

Re-running a `train.py` command resumes from `ckpt.pt` (`--restart` starts over). For multi-GPU DDP, replace `python3` with `torchrun --nproc_per_node=N`.

## Running

```bash
python3 src/chat.py --ckpt checkpoints/fluorite/sft/final.pt
python3 src/chat.py --ckpt checkpoints/fluorite/wiki_sft/final.pt
```
