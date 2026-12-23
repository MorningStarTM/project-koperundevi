# project-koperundevi

Tamil language-model training from scratch: tokenizer, pretraining, infrastructure.

| | |
|---|---|
| [`gpt/`](gpt/) | byte-level BPE tokenizer + the small dense GPT (`gpt_v1.py`) |
| [`moe/`](moe/README.md) | **Mixture-of-Experts models: 0.5B and 1B total params** |
| [`scripts/train_moe.py`](scripts/train_moe.py) | the MoE training entrypoint |
| [`configs/`](configs/) | `model/*.yaml` (architecture) + `train/*.yaml` (optimisation) |
| [`docs/kaggle.md`](docs/kaggle.md) | training the MoE inside Kaggle's 12h sessions |
| [`infra/`](infra/), [`infra_tokenizer/`](infra_tokenizer/) | Pulumi IaC for AWS training boxes |
| [`tests/`](tests/) | CPU smoke tests (`python -m pytest tests/ -q`) |

## MoE quick start

```bash
pip install -r requirements-moe.txt

python -m moe.count_params --all          # 498M and 1.015B, with memory budgets

# 2 GPUs
torchrun --nproc_per_node=2 scripts/train_moe.py \
    --data data/data_tamil.txt \
    --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
    --model-size 0.5b --out checkpoints/moe --run-name moe_0p5b_v1 \
    --hf-repo ErnestBeckham/koperundevi-moe

# 1 GPU / CPU -- same flags, no torchrun
python scripts/train_moe.py --data data/data_tamil.txt \
    --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
    --model-size 0.5b --out checkpoints/moe
```

See [`moe/README.md`](moe/README.md) for the architecture, what it changes
versus the reference implementation, and how to read the routing telemetry.
