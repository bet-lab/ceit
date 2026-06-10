"""Dataclass-based configuration with YAML support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """CEiT model architecture hyperparameters (paper Table 5)."""

    d_model: int = 768  # d_model
    num_layers: int = 3  # N_layer
    num_heads: int = 8  # N_head (mapped to ``nhead`` in model __init__)
    dropout: float = 0.27  # p_dropout
    value_mlp_layers: int = 3  # N_VP
    output_mlp_layers: int = 2  # N_OL
    sigma: float = 1.37  # σ (position encoder)
    use_gff: bool = False  # Paper uses learnable linear projection (Eq. 3)
    use_type_embed: bool = True
    # Perceiver-specific (ignored for CEiT)
    num_latents: int = 32
    latent_dim: int = 384
    cross_heads: int = 1  # Jaegle 2022 reference value
    decoder_ff: bool = True  # Optional decoder FFN from the original paper


@dataclass
class DataConfig:
    """Data loading and preprocessing."""

    path: str = "dataset/SmartFarmData"
    window: int = 48  # T (timesteps, = 24 h at 30 min interval)
    batch_size: int = 128  # B_train
    train_start: str = "2023-01-01"
    train_end: str = "2023-04-09"
    val_start: str = "2023-04-14"
    val_end: str = "2023-04-20"
    test_start: str = "2023-04-21"
    test_end: str = "2023-05-14"


@dataclass
class TrainingConfig:
    """Training loop hyperparameters."""

    learning_rate: float = 0.00013  # lr
    epochs: int = 10000
    srt_prob: float = 0.435  # p_self (Self-Reference Training)
    seed: int = 42
    deterministic: bool = True  # cudnn.deterministic for reproducibility
    device: str = "cuda"
    # Early stopping
    patience: int = 10
    min_delta: float = 0.0
    val_interval: int = 100  # steps between validations
    # SWA
    swa_patience: int = 5
    swa_lr: float = 0.00005
    # Logging
    log_interval: int = 100
    save_dir: str = "outputs/checkpoints"
    run_name: str = ""  # Empty = auto-timestamp; set to override for idempotent runs


@dataclass
class TuneConfig:
    """Optuna HPO settings."""

    n_trials: int = 100
    max_steps: int = 100000
    output_dir: str = "outputs/hyperparameter_tuning"
    study_name: str | None = None
    db_name: str | None = None


@dataclass
class EvalConfig:
    """Evaluation settings."""

    checkpoint: str = ""
    start_date: str = "2023-04-21"
    end_date: str = "2023-05-14"
    # Placement-specific
    grid_n: int = 15
    # Removal-specific
    k_remove: int = 3
    output_dir: str = "outputs/eval"
    sensor_types: list | None = None


@dataclass
class Config:
    """Top-level configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # -- serialization --

    def to_dict(self) -> dict:
        """Return the configuration as a nested dictionary."""
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        """Serialize the configuration to ``path`` as YAML."""
        Path(path).write_text(
            yaml.dump(self.to_dict(), default_flow_style=False, allow_unicode=True)
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load a configuration from a YAML file at ``path``."""
        raw = yaml.safe_load(Path(path).read_text())
        if raw is None:
            return cls()
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, d: dict) -> Config:
        cfg = cls()
        for section_name in ("model", "data", "training", "tune", "eval"):
            if section_name in d:
                section_cls = type(getattr(cfg, section_name))
                section_obj = section_cls(
                    **{
                        k: v
                        for k, v in d[section_name].items()
                        if k in {f.name for f in fields(section_cls)}
                    }
                )
                setattr(cfg, section_name, section_obj)
        return cfg

    # -- CLI override --

    def apply_overrides(self, overrides: list[str]) -> None:
        """Apply ``--section.key value`` CLI overrides.

        Example: ``["--model.d_model", "512", "--training.seed", "123"]``
        """
        i = 0
        while i < len(overrides):
            key = overrides[i].lstrip("-")
            if "." not in key:
                i += 1
                continue
            section, attr = key.split(".", 1)
            value = overrides[i + 1]
            i += 2

            section_obj = getattr(self, section, None)
            if section_obj is None:
                raise ValueError(f"Unknown config section: {section}")
            if not hasattr(section_obj, attr):
                raise ValueError(f"Unknown config key: {section}.{attr}")

            # Infer type from default
            current = getattr(section_obj, attr)
            if isinstance(current, bool):
                parsed = value.lower() in ("true", "1", "yes")
            elif isinstance(current, int):
                parsed = int(value)
            elif isinstance(current, float):
                parsed = float(value)
            else:
                parsed = value
            setattr(section_obj, attr, parsed)
