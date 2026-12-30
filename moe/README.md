# Koperundevi-MoE

Sparse Mixture-of-Experts decoder-only LM, built on the ideas in
[`Mixture-of-LLM-Expert`](https://github.com/ErnestBeckham/Mixture-of-LLM-Expert)
but rebuilt for models in the 0.5B–1B range.

| config | total params | active / token | layers | d_model | experts | d_ff |
|---|---|---|---|---|---|---|
| `configs/model/moe_0p5b.yaml` | **498M** | 148M (30%) | 12 | 768 | 8, top-2 | 2112 |
| `configs/model/moe_1b.yaml` | **1.015B** | 298M (29%) | 16 | 1024 | 8, top-2 | 2432 |
| `configs/model/moe_debug.yaml` | 3.1M | 2.7M | 2 | 128 | 4, top-2 | 256 |

"Active" is what sets FLOPs and inference cost; "total" is what sets memory.
That gap is the whole point of MoE: the 0.5B costs about as much to run as a
150M dense model. (Counts are at vocab 16000; a smaller tokenizer shrinks the
embedding accordingly.)

```
python -m moe.count_params --all      # verify any config before training
```

## Running it

One script, `scripts/train_moe.py`, for every machine:

```bash
# 2 GPUs (Kaggle "GPU T4 x2", or any 2-GPU box) -- DDP
torchrun --nproc_per_node=2 scripts/train_moe.py \
    --data /kaggle/input/tamil-literature/data_tamil.txt \
    --tokenizer /kaggle/input/tamil-tokenizer/tokenizer_16k.json \
    --model-size 0.5b --max-iters 20000 --max-hours 11 \
    --run-name moe_0p5b_v1 --out /kaggle/working/runs/moe_0p5b_v1 \
    --hf-repo ErnestBeckham/koperundevi-moe

# 1 GPU / CPU -- same flags, no torchrun
python scripts/train_moe.py --data data/data_tamil.txt \
    --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
    --model-size 0.5b --out checkpoints/moe
```

`--data` takes raw `.txt` file(s) **or** a directory of already-prepared tokens.
Raw text is tokenized once into `<out>/tokens` and reused by every later run;
under `torchrun` only rank 0 tokenizes and the other ranks wait for the result.
`--run-name`, `--out` and `--hf-repo` mirror the rest of the project's scripts.

See [`../docs/kaggle.md`](../docs/kaggle.md) for the Kaggle specifics
(12h sessions, fp16, cross-session resume).

## Layout

```
moe/
  config.py        ModelArgs / TrainArgs dataclasses + YAML loading + --set overrides
  layers.py        RMSNorm, RoPE, causal attention (SDPA/flash), SwiGLU
  router.py        NoisyTopkRouter + load-balancing and z- auxiliary losses
  moe_layer.py     SparseMoE (routed + shared experts), DenseFFN
  model.py         Block, MoETransformer, generate(), parameter accounting
  data.py          memory-mapped token streams
  prepare_data.py  raw text -> train.bin / val.bin / meta.json
  trainer.py       AMP + grad accumulation + cosine LR + DDP + checkpoint/resume
  generate.py      sample from a checkpoint
  count_params.py  analytic parameter + memory budget
scripts/train_moe.py   the entrypoint
configs/model/         architecture ("what the network IS")
configs/train/         optimisation ("how it gets trained")
tests/test_moe.py      CPU smoke tests
```

Config is split in two on purpose: an architecture file is a *claim about the
model* that outlives any particular run, while a train file is per-machine
(batch size, precision, time budget). `scripts/train_moe.py` combines them,
`--model-size` picks the model file, the train file is chosen by GPU count
(`--train-config` to force one), and CLI flags beat both. Anything without a
dedicated flag is still reachable:

```
--set model.num_experts=16 --set train.beta2=0.98
```

| train config | target |
|---|---|
| `configs/train/kaggle_t4x2.yaml` | 2x T4 16 GB, fp16, 11h budget, Hub pushes |
| `configs/train/kaggle_p100.yaml` | 1x P100 16 GB, same effective batch via more accumulation |
| `configs/train/local_2gpu.yaml` | 2 modern GPUs (bf16), no time budget, Prometheus on |
| `configs/train/debug.yaml` | CPU smoke test, 20 steps |

## What changed from the reference implementation

The reference repo is a teaching implementation at ~2M params; several of its
choices do not survive a 1000x scale-up.

| reference | here | why |
|---|---|---|
| per-head Python loop, explicit `(B,T,T)` matrix | fused QKV + `F.scaled_dot_product_attention` | the loop is ~`n_head`x slower and allocates the full attention matrix; flash kernels do not |
| learned position embeddings | RoPE | extrapolates better, no parameters, standard for this size |
| `LayerNorm` | `RMSNorm` | cheaper, no mean/bias, what every modern LLM uses |
| ReLU MLP, `4*d` wide | SwiGLU, `~2.75*d` wide | better loss at the same parameter count |
| post-norm residual (`ln(x + f(x))`) | pre-norm (`x + f(ln(x))`) | post-norm needs careful warmup past ~12 layers |
| no auxiliary loss | Switch load-balancing + router z-loss | without it the router collapses onto 2–3 experts and the rest never train |
| mask + `index` per expert, `+=` on a bool index | `torch.where` + `index_add_` | the reference's `final_output[expert_mask] += ...` silently drops duplicate rows; `index_add_` is also faster |
| `kaiming_normal_` on every Linear | `N(0, 0.02)`, residual projections scaled by `1/sqrt(2*n_layer)` | Kaiming assumes a ReLU fan-in chain, not a residual stream; unscaled init makes deep models diverge |
| tokens as a Python list of ints | `np.memmap` of `uint16` | 28 bytes/token vs 2; a 2.4 GB corpus does not fit in RAM the first way |
| fp32, no accumulation | AMP (bf16/fp16) + gradient accumulation + grad clip | fits the model on a 16 GB card at a usable batch size |
| no GQA | `n_kv_head=4` | 1/3–1/4 the KV cache at inference, negligible quality cost |

## Reading the logs

```
iter    120 | loss 5.8412 (aux 0.0121) | lr 2.98e-04 | 412ms/step | 29,806 tok/s
[eval] iter 500: train 5.21 val 5.30 | lr 2.9e-04 | 18.2min | expert load min 0.108 max 0.141 (ideal 0.125)
```

* `aux` is the routing penalty already folded into `loss`. It should sit near
  its floor (`router_aux_loss_coef`, i.e. ~0.01) and stay flat. Climbing aux
  means the router is fighting the balance term.
* **expert load is the MoE-specific health check.** With 8 experts the ideal is
  0.125 each. If `max` drifts above ~0.3 while `min` falls under ~0.03, routing
  is collapsing — raise `router_aux_loss_coef` to 0.02–0.05 and restart.

## Memory, honestly

Steady-state training memory excluding activations, from `count_params`:

| | AdamW | AdamW8bit |
|---|---|---|
| 0.5B | 7.4 GiB | 4.6 GiB |
| 1B | 15.1 GiB | 9.5 GiB |

So on a 16 GB T4: the 0.5B trains with either optimiser; the 1B needs
`--optimizer adamw8bit` (its YAML already sets it) **and** `--grad-checkpoint`,
and still wants `--batch-size 3`. Both configs are comfortable on 2x24 GB.

## Sampling

```bash
python -m moe.generate --checkpoint checkpoints/moe \
    --weights model_best.safetensors \
    --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
    --prompt "தமிழ் இலக்கியம்" --max-new-tokens 200
```

## Instruction tuning (SFT)

Pretraining teaches the model Tamil. SFT teaches it to answer. Separate
modules, shared loop:

| file | role |
|---|---|
| `moe/sft_data.py` | JSONL -> tokenized, prompt-masked examples |
| `moe/sft_trainer.py` | `Trainer` subclass; swaps the dataset, keeps the loop |
| `scripts/sft_moe.py` | entrypoint; loads a base checkpoint first |
| `configs/train/sft_t4x2.yaml` | fine-tuning schedule (low LR, few epochs) |

Data is JSONL, one object per line:

```json
{"prompt": "தமிழ் என்றால் என்ன?", "response": "தமிழ் ஒரு செம்மொழி."}
```

Other key names work without conversion: `--prompt-key instruction
--response-key output --context-key input`.

```bash
torchrun --nproc_per_node=2 scripts/sft_moe.py \
    --sft-data data/sft/tamil_instruct.jsonl \
    --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
    --init-from ErnestBeckham/koperundevi-moe-0p1b \
    --out checkpoints/moe-sft --epochs 3
```

Three decisions worth knowing about, because they are the ones that go wrong
quietly:

**Prompt masking.** Prompt positions get label `-100`, which `forward()`
already hands to `cross_entropy` as `ignore_index`, so the model is scored
only on what it should write. `--no-mask-prompt` turns this off. The log line
`training on responses only (N% of tokens supervised)` is how you confirm it
is on.

**EOS is token id 0.** Byte-level BPE has no special tokens, and id 0 is byte
`0x00`, which cannot occur in UTF-8 text. That makes it a free stop token
needing no vocab change. Without one the model never learns to stop.

**The LR is ~30x lower than pretraining** (2e-5 vs 6e-4). A pretraining LR on
converged weights wrecks them in a few hundred steps. If val loss jumps above
where it started, that is the cause.

Use `--epochs 3` rather than `--max-iters`: it derives the step count from
your example count, and past ~4 epochs an instruction set gets memorised
rather than learned. Watch for val loss rising while train loss keeps falling.

## Known limits

* Experts run in a Python loop over `num_experts`. Correct and simple, but at
  8 experts it costs maybe 10–15% versus a grouped-GEMM kernel. Fine here;
  revisit past ~32 experts.
* Expert parallelism is not implemented — DDP replicates every expert on every
  GPU. That is the right trade-off for 8 experts on 2 GPUs and the wrong one
  past ~64 experts.
* No KV cache in `generate()`, so sampling is O(T²). Fine for eval samples,
  too slow to serve.
* **Data, not code, is the real constraint at this size.** `data_tamil.txt` is
  ~2.4 GB, which is on the order of 0.7–1B tokens. Chinchilla-optimal for a
  0.5B *active*-parameter model is roughly 3B tokens, and a 1B model wants
  ~6B+. Expect both configs to be data-bound: the 0.5B is the one worth
  training first, and more Tamil text will buy more than more parameters.
