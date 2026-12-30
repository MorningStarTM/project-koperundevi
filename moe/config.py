"""Config objects for the MoE stack.

Deliberately split into two files so architecture and optimisation can be
versioned independently:

    configs/model/*.yaml  -> ModelArgs  (what the network IS)
    configs/train/*.yaml  -> TrainArgs  (how it gets trained)

Any field can be overridden from the command line with --set key=value
(e.g. --set train.batch_size=8 --set model.n_layer=4).
"""

from dataclasses import dataclass, field, fields, asdict
from typing import Any, Dict, Optional

import yaml


@dataclass
class ModelArgs:
    # ---- tokeniser / vocabulary -------------------------------------
    vocab_size: int = 16000          # overwritten at runtime from the tokenizer
    block_size: int = 1024           # max context length

    # ---- transformer trunk ------------------------------------------
    n_layer: int = 12
    n_embed: int = 768
    n_head: int = 12
    n_kv_head: Optional[int] = None  # None -> MHA; < n_head -> grouped-query attention
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    # ---- mixture of experts ------------------------------------------
    num_experts: int = 8             # routed experts per MoE layer
    top_k: int = 2                   # experts activated per token
    n_shared_experts: int = 0        # always-on experts (DeepSeek style), 0 = off
    d_ff: int = 2048                 # hidden width of ONE expert (SwiGLU)
    moe_every_n: int = 1             # 1 = every layer is MoE, 2 = every other layer
    dense_d_ff: Optional[int] = None # width of the non-MoE layers; None -> d_ff
    router_noisy: bool = True        # noisy top-k routing (exploration)
    router_aux_loss_coef: float = 0.01   # Switch load-balancing loss weight
    router_z_loss_coef: float = 0.001    # router logit magnitude penalty
    norm_topk_prob: bool = True      # renormalise the top-k gates to sum to 1

    # ---- regularisation ----------------------------------------------
    dropout: float = 0.0             # 0.0 is right for large-corpus pretraining
    attn_dropout: float = 0.0

    # ---- memory / speed -----------------------------------------------
    grad_checkpoint: bool = False    # recompute activations in backward

    def __post_init__(self):
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.dense_d_ff is None:
            self.dense_d_ff = self.d_ff
        assert self.n_embed % self.n_head == 0, "n_embed must divide by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must divide by n_kv_head"
        assert 1 <= self.top_k <= self.num_experts, "top_k must be in [1, num_experts]"

    @property
    def head_dim(self) -> int:
        return self.n_embed // self.n_head


@dataclass
class TrainArgs:
    # ---- data ----------------------------------------------------------
    data_dir: str = "data/tokens"        # holds train.bin / val.bin + meta.json
    tokenizer: str = "checkpoints/tokenizer/tokenizer_16k.json"

    # ---- batch shape ----------------------------------------------------
    batch_size: int = 8                  # micro-batch PER GPU
    grad_accum_steps: int = 8            # effective batch = batch_size * accum * world
    block_size: int = 1024               # must match model.block_size

    # ---- schedule -------------------------------------------------------
    max_iters: int = 20000
    warmup_iters: int = 500
    lr: float = 3e-4
    min_lr: float = 3e-5
    lr_schedule: str = "cosine"          # cosine | constant
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # ---- precision / kernels ---------------------------------------------
    dtype: str = "auto"                  # auto | bfloat16 | float16 | float32
    compile: bool = False                # torch.compile (slow first step, faster after)
    optimizer: str = "adamw"             # adamw | adamw8bit (needs bitsandbytes)

    # ---- evaluation & logging --------------------------------------------
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 10
    sample_interval: int = 0             # >0: generate a sample every N iters
    sample_prompt: str = ""

    # ---- checkpointing ----------------------------------------------------
    out_dir: str = "checkpoints/moe"
    save_interval: int = 500
    resume: bool = False
    keep_last: int = 2                   # rolling step checkpoints to retain

    # ---- supervised fine-tuning (scripts/sft_moe.py) ----------------------
    # Ignored by pretraining; see moe/sft_data.py for the data contract.
    sft_data: str = ""                   # JSONL path(s), comma-separated
    sft_val_data: str = ""               # held-out JSONL; "" -> split sft_data
    sft_val_fraction: float = 0.02
    sft_prompt_key: str = "prompt"       # JSON key holding the instruction
    sft_response_key: str = "response"   # JSON key holding the target text
    sft_context_key: str = ""            # optional extra input appended to prompt
    sft_prompt_template: str = "### வினா:\n{prompt}\n\n### பதில்:\n"
    sft_response_template: str = "{response}"
    sft_mask_prompt: bool = True         # -100 on prompt tokens (train on answer only)
    sft_append_eos: bool = True          # teach the model to stop (token id 0)
    sft_max_examples: int = 0            # 0 = all; >0 caps for a smoke test
    sft_init_from: str = ""              # base checkpoint dir or HF repo id

    # ---- wall-clock budget (Kaggle sessions get killed at ~9-12h) ---------
    max_hours: float = 0.0               # 0 = unlimited; >0 = stop & checkpoint

    # ---- observability -----------------------------------------------------
    metrics_port: int = 0                # 0 = off (Kaggle has no inbound ports)
    seed: int = 1337

    # ---- Hugging Face Hub ---------------------------------------------------
    push_to_hub: bool = False
    hf_repo_id: str = "ErnestBeckham/koperundevi-moe"
    hf_token: Optional[str] = None
    hf_private: bool = True
    push_interval: int = 2000            # push every N iters (uploads are slow)
    push_state: bool = False             # also upload train_state.pt (optimiser
                                         # state) so a killed Kaggle session can
                                         # resume exactly, not just re-init Adam


@dataclass
class Config:
    model: ModelArgs = field(default_factory=ModelArgs)
    train: TrainArgs = field(default_factory=TrainArgs)

    # Fields that must never reach disk or the Hub. config.json is uploaded
    # alongside the weights, and HF's secret scanner rejects the whole commit
    # if a live token is in it -- which is the good outcome; the bad one is a
    # public repo with a working token in it.
    SECRET_FIELDS = ("hf_token",)

    def to_dict(self, redact: bool = True) -> Dict[str, Any]:
        """Serializable config. Secrets are redacted by default; pass
        redact=False only for in-process use that never gets written out."""
        out = {"model": asdict(self.model), "train": asdict(self.train)}
        if redact:
            for field in self.SECRET_FIELDS:
                if out["train"].get(field):
                    out["train"][field] = "<redacted>"
        return out


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def _build(cls, raw: Dict[str, Any], path: str):
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {sorted(unknown)}; valid keys: {sorted(known)}")
    return cls(**raw)


def _coerce(cls, key: str, value: str):
    """Cast a --set string to the dataclass field's declared type."""
    types = {f.name: f.type for f in fields(cls)}
    if key not in types:
        raise ValueError(f"unknown config key {key!r}")
    declared = str(types[key])
    if "bool" in declared:
        return str(value).lower() in ("1", "true", "yes", "on")
    if value.lower() in ("none", "null"):
        return None
    if "int" in declared and "float" not in declared:
        return int(value)
    if "float" in declared:
        return float(value)
    return value


def load_config(model_yaml: str, train_yaml: str, overrides=None) -> Config:
    """model_yaml + train_yaml -> Config, then apply `section.key=value` strings."""
    model_raw = _load_yaml(model_yaml)
    train_raw = _load_yaml(train_yaml)

    # Allow a model file to pin training defaults it cannot work without
    # (e.g. a 1B config asking for gradient checkpointing); the train file wins.
    for key, value in (model_raw.pop("train_defaults", None) or {}).items():
        train_raw.setdefault(key, value)

    cfg = Config(
        model=_build(ModelArgs, model_raw, model_yaml),
        train=_build(TrainArgs, train_raw, train_yaml),
    )

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        dotted, value = item.split("=", 1)
        section, _, key = dotted.partition(".")
        if section not in ("model", "train") or not key:
            raise ValueError(f"--set key must start with 'model.' or 'train.', got {dotted!r}")
        target = getattr(cfg, section)
        setattr(target, key, _coerce(type(target), key, value))

    # Re-run validation/derivation after the overrides landed.
    cfg.model.__post_init__()

    # One source of truth for context length: the model owns it.
    if cfg.train.block_size != cfg.model.block_size:
        cfg.train.block_size = cfg.model.block_size

    return cfg
