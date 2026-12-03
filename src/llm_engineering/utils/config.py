"""Typed experiment configuration: YAML in, dataclasses out, one fingerprint.

Every hyperparameter a run needs lives in one of the sections below. `load_config` is the
boundary where a YAML file becomes typed values: it is the only place that rejects an
unknown key or an inconsistent combination, so nothing downstream re-checks them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class ChatTemplateRef:
    """A course-owned chat template pinned by digest. Week 12 reads it."""

    logical_id: str
    locator: str
    sha256: str


@dataclass
class ModelConfig:
    d_model: int = 512
    n_heads: int = 4
    n_kv_heads: int | None = None
    n_layers: int = 8
    vocab_size: int = 8192
    d_ff: int | None = None
    max_context_length: int = 1024
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    pos_encoding: Literal["sinusoidal", "rope", "nope"] = "rope"
    rope_theta: float = 10000.0
    attention: Literal["mha", "mla"] = "mha"
    # Multi-head latent attention's two widths: the stored latent and the shared rotary key.
    # The names are the Week 4 lecture's. HuggingFace calls the same two `kv_lora_rank` and
    # `qk_rope_head_dim`, which do not map onto the lecture's derivation.
    d_c: int | None = None
    d_r: int | None = None
    # Inclusive causal window: query i attends keys max(0, i-w+1)..i. None is unbounded.
    sliding_window: int | None = None
    # Which layers use `sliding_window`, one entry per layer, in HuggingFace's names:
    # `sliding_attention` reads the window, `full_attention` its whole prefix. None means
    # every layer uses `sliding_window` when it is set.
    layer_types: list[Literal["sliding_attention", "full_attention"]] | None = None
    # qk-norm: normalize each head's queries and keys with their own RMSNorm before RoPE.
    qk_norm: bool = False
    # the nanochat shape recipe this configuration follows
    architecture_recipe_revision: str = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"

    def __post_init__(self) -> None:
        if self.d_ff is None:
            self.d_ff = 3 * self.d_model
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads

    @property
    def head_dim(self) -> int:
        """Width of one attention head, and the number of dimensions RoPE rotates."""
        return self.d_model // self.n_heads


@dataclass
class DataConfig:
    tokenizer_name: str = "PleIAs/Monad"
    tokenizer_revision: str = "d8fce6b01ee5c5575bf00a74f6e6463ab5796112"
    tokens_path: str = "assets/synth_monad_v1.npy"
    chat_template: ChatTemplateRef | None = None
    sequence_length: int = 1024
    num_workers: int = 0


@dataclass
class TrainingConfig:
    microbatch_size_per_rank: int = 32
    max_steps: int = 1000
    log_interval: int = 10
    # Week 5. Every default reproduces the Week 2-4 loop: fp32, unscaled, unclipped.
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    loss_scale: Literal["none", "static", "dynamic"] = "none"
    grad_clip: float | None = None
    z_loss_weight: float = 0.0
    # Write checkpoint-step-{step}.pt every this many steps; a decay leg branches from one.
    checkpoint_interval: int | None = None
    spike_window: int = 128
    spike_sigma: float = 6.0


@dataclass
class OptimizerConfig:
    name: Literal["adamw", "muon"] = "adamw"
    lr: float = 3e-4
    # A list, not a tuple: the resolved config is written back as YAML, which has no tuple.
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    weight_decay: float = 0.1
    # Muon's own three; required under name muon and rejected otherwise. Muon's embedded
    # AdamW group uses lr, betas, eps and weight_decay above, as one hyperparameter set.
    momentum: float | None = None
    ns_steps: int | None = None
    update_rms_scale: float | None = None


@dataclass
class ScheduleConfig:
    schedule: Literal["cosine", "wsd"] = "cosine"
    warmup_steps: int = 100
    # WSD only: where the linear decay starts, as a fraction of max_steps (1.0: no decay),
    # and the multiplier it ends at. Required under wsd and rejected under cosine.
    decay_start_frac: float | None = None
    min_lr_frac: float | None = None


@dataclass
class RngConfig:
    seed: int = 42
    deterministic: bool = False


@dataclass
class DistributedConfig:
    # Week 6. `none` trains one process. The others need a process group, which torchrun
    # starts: one process per rank.
    strategy: Literal["none", "ddp", "zero1", "fsdp2"] = "none"
    # DDP only: the largest gradient bucket, in bytes. null makes one bucket.
    bucket_size: int | None = None
    # null picks NCCL on a GPU and gloo on the CPU.
    backend: Literal["nccl", "gloo"] | None = None


@dataclass
class ExperimentConfig:
    run_name: str = "default"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    rng: RngConfig = field(default_factory=RngConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)


_SECTIONS = {
    "model": ModelConfig,
    "data": DataConfig,
    "training": TrainingConfig,
    "optimizer": OptimizerConfig,
    "schedule": ScheduleConfig,
    "rng": RngConfig,
    "distributed": DistributedConfig,
}
_POSITIVE = (
    ("model.d_model", "model", "d_model"),
    ("model.n_heads", "model", "n_heads"),
    ("model.n_kv_heads", "model", "n_kv_heads"),
    ("model.n_layers", "model", "n_layers"),
    ("model.vocab_size", "model", "vocab_size"),
    ("model.d_ff", "model", "d_ff"),
    ("model.max_context_length", "model", "max_context_length"),
    ("data.sequence_length", "data", "sequence_length"),
    ("training.microbatch_size_per_rank", "training", "microbatch_size_per_rank"),
    ("training.max_steps", "training", "max_steps"),
    ("training.log_interval", "training", "log_interval"),
)


def _build(cls: type, mapping: dict[str, Any], where: str):
    allowed = sorted(entry.name for entry in fields(cls))
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {unknown}; allowed keys are {allowed}"
        )
    return cls(**mapping)


def load_config(path: str | Path) -> ExperimentConfig:
    """Decode one YAML file into a resolved `ExperimentConfig`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the top level must be a mapping of sections")
    sections: dict[str, Any] = {}
    for name, cls in _SECTIONS.items():
        payload = dict(raw.pop(name, {}) or {})
        if name == "data":
            reference = payload.get("chat_template")
            if isinstance(reference, dict):
                payload["chat_template"] = _build(
                    ChatTemplateRef, reference, f"{path}: data.chat_template"
                )
        sections[name] = _build(cls, payload, f"{path}: {name}")
    config = _build(ExperimentConfig, {**raw, **sections}, str(path))
    for label, section, name in _POSITIVE:
        value = getattr(getattr(config, section), name)
        if value < 1:
            raise ValueError(f"{path}: {label} must be at least 1; got {value}")
    if config.model.d_model % config.model.n_heads != 0:
        raise ValueError(
            f"{path}: model.d_model ({config.model.d_model}) must be divisible by "
            f"model.n_heads ({config.model.n_heads})"
        )
    if config.model.n_heads % config.model.n_kv_heads != 0:
        raise ValueError(
            f"{path}: model.n_heads ({config.model.n_heads}) must be divisible by "
            f"model.n_kv_heads ({config.model.n_kv_heads})"
        )
    if config.model.pos_encoding == "rope" and config.model.head_dim % 2 != 0:
        raise ValueError(
            f"{path}: model.pos_encoding 'rope' needs an even head dimension; "
            f"model.d_model // model.n_heads is {config.model.head_dim}"
        )
    window = config.model.sliding_window
    if window is not None and window < 1:
        raise ValueError(
            f"{path}: model.sliding_window must be null or at least 1; got {window}"
        )
    layer_types = config.model.layer_types
    if layer_types is not None:
        if len(layer_types) != config.model.n_layers:
            raise ValueError(
                f"{path}: model.layer_types has {len(layer_types)} entries; "
                f"model.n_layers is {config.model.n_layers}"
            )
        unknown = sorted(set(layer_types) - {"sliding_attention", "full_attention"})
        if unknown:
            raise ValueError(
                f"{path}: model.layer_types allows 'sliding_attention' and "
                f"'full_attention'; got {unknown}"
            )
        if "sliding_attention" in layer_types and window is None:
            raise ValueError(
                f"{path}: model.layer_types has a 'sliding_attention' layer, so "
                f"model.sliding_window must be set"
            )
        if "sliding_attention" not in layer_types and window is not None:
            raise ValueError(
                f"{path}: model.sliding_window is set, but model.layer_types has no "
                f"'sliding_attention' layer to use it"
            )
    if config.model.attention == "mla":
        if config.model.d_c is None or config.model.d_c < 1:
            raise ValueError(
                f"{path}: model.attention 'mla' needs model.d_c at least 1; "
                f"got {config.model.d_c}"
            )
        if config.model.d_r is None or config.model.d_r < 2 or config.model.d_r % 2:
            raise ValueError(
                f"{path}: model.attention 'mla' needs an even model.d_r of at least 2; "
                f"got {config.model.d_r}"
            )
        if config.model.pos_encoding != "rope":
            raise ValueError(
                f"{path}: model.attention 'mla' needs model.pos_encoding 'rope'; "
                f"got {config.model.pos_encoding}"
            )
    elif config.model.d_c is not None or config.model.d_r is not None:
        raise ValueError(
            f"{path}: model.attention 'mha' does not use model.d_c or model.d_r; "
            f"remove them or set model.attention to 'mla'"
        )
    if config.data.sequence_length > config.model.max_context_length:
        raise ValueError(
            f"{path}: data.sequence_length ({config.data.sequence_length}) must not exceed "
            f"model.max_context_length ({config.model.max_context_length})"
        )
    for label, value, allowed in (
        ("optimizer.name", config.optimizer.name, ("adamw", "muon")),
        ("schedule.schedule", config.schedule.schedule, ("cosine", "wsd")),
        ("training.precision", config.training.precision, ("fp32", "bf16", "fp16")),
        ("training.loss_scale", config.training.loss_scale, ("none", "static", "dynamic")),
        ("distributed.strategy", config.distributed.strategy, ("none", "ddp", "zero1", "fsdp2")),
    ):
        if value not in allowed:
            raise ValueError(f"{path}: {label} must be one of {list(allowed)}; got {value!r}")
    optimizer = config.optimizer
    if not isinstance(optimizer.betas, list) or len(optimizer.betas) != 2:
        raise ValueError(f"{path}: optimizer.betas needs two values; got {optimizer.betas}")
    muon_fields = ("momentum", "ns_steps", "update_rms_scale")
    if optimizer.name == "muon":
        missing = [name for name in muon_fields if getattr(optimizer, name) is None]
        if missing:
            raise ValueError(
                f"{path}: optimizer.name 'muon' needs "
                + ", ".join(f"optimizer.{name}" for name in missing)
            )
    else:
        present = [name for name in muon_fields if getattr(optimizer, name) is not None]
        if present:
            listed = ", ".join(f"optimizer.{name}" for name in present)
            raise ValueError(
                f"{path}: optimizer.name 'adamw' does not use {listed}; remove "
                f"{'it' if len(present) == 1 else 'them'} or set optimizer.name to 'muon'"
            )
    schedule = config.schedule
    if schedule.schedule == "wsd":
        if schedule.decay_start_frac is None or schedule.min_lr_frac is None:
            raise ValueError(
                f"{path}: schedule.schedule 'wsd' needs schedule.decay_start_frac and "
                f"schedule.min_lr_frac"
            )
        if not 0 < schedule.decay_start_frac <= 1:
            raise ValueError(
                f"{path}: schedule.decay_start_frac must be in (0, 1]; got {schedule.decay_start_frac}"
            )
        if not 0 <= schedule.min_lr_frac <= 1:
            raise ValueError(
                f"{path}: schedule.min_lr_frac must be in [0, 1]; got {schedule.min_lr_frac}"
            )
    else:
        present = [
            name for name in ("decay_start_frac", "min_lr_frac")
            if getattr(schedule, name) is not None
        ]
        if present:
            listed = ", ".join(f"schedule.{name}" for name in present)
            raise ValueError(
                f"{path}: schedule.schedule 'cosine' does not use {listed}; remove "
                f"{'it' if len(present) == 1 else 'them'} or set schedule.schedule to 'wsd'"
            )
    training = config.training
    if training.loss_scale != "none" and training.precision != "fp16":
        raise ValueError(
            f"{path}: training.loss_scale '{training.loss_scale}' needs training.precision "
            f"'fp16'; got '{training.precision}'"
        )
    if training.grad_clip is not None and training.grad_clip <= 0:
        raise ValueError(f"{path}: training.grad_clip must be null or positive; got {training.grad_clip}")
    if training.checkpoint_interval is not None and training.checkpoint_interval < 1:
        raise ValueError(
            f"{path}: training.checkpoint_interval must be null or at least 1; "
            f"got {training.checkpoint_interval}"
        )
    if training.spike_window < 2:
        raise ValueError(f"{path}: training.spike_window must be at least 2; got {training.spike_window}")
    if config.schedule.warmup_steps > config.training.max_steps:
        raise ValueError(
            f"{path}: schedule.warmup_steps ({config.schedule.warmup_steps}) must not "
            f"exceed training.max_steps ({config.training.max_steps})"
        )
    distributed = config.distributed
    if distributed.backend not in (None, "nccl", "gloo"):
        raise ValueError(
            f"{path}: distributed.backend must be null, 'nccl' or 'gloo'; got {distributed.backend!r}"
        )
    if distributed.bucket_size is not None:
        if distributed.strategy != "ddp":
            raise ValueError(
                f"{path}: distributed.bucket_size is read only by distributed.strategy 'ddp'. "
                f"Remove it or set the strategy to 'ddp'"
            )
        if distributed.bucket_size < 1:
            raise ValueError(
                f"{path}: distributed.bucket_size must be null or at least 1 byte; got {distributed.bucket_size}"
            )
    if distributed.strategy in ("zero1", "fsdp2") and config.optimizer.name == "muon":
        raise ValueError(
            f"{path}: distributed.strategy {distributed.strategy!r} shards the parameters' state "
            f"into flat slices, and Muon's Newton-Schulz step needs whole matrices: use "
            f"optimizer.name 'adamw' instead of 'muon', or distributed.strategy 'ddp'"
        )
    if distributed.strategy != "none" and config.training.checkpoint_interval is not None:
        raise ValueError(
            f"{path}: training.checkpoint_interval needs distributed.strategy 'none': a "
            f"distributed run writes one weights-only checkpoint at the end"
        )
    return config


def _as_dict(config: ExperimentConfig) -> dict:
    """The resolved configuration as plain data. A run that does not distribute leaves the
    `distributed` section out, so every config written before Week 6 keeps its YAML and its
    fingerprint."""
    data = asdict(config)
    if config.distributed == DistributedConfig():
        del data["distributed"]
    return data


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Write the resolved configuration back as YAML, section order preserved."""
    Path(path).write_text(yaml.safe_dump(_as_dict(config), sort_keys=False), encoding="utf-8")


def config_fingerprint(config: ExperimentConfig) -> str:
    """SHA-256 of the resolved configuration: the run's identity in one string."""
    payload = json.dumps(_as_dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
