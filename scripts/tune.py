"""Optuna hyperparameter tuning script.

Usage:
    uv run python scripts/tune.py --config configs/tune_ceit.yaml
    uv run python scripts/tune.py --config configs/tune_perceiver.yaml --model-type perceiver
"""

import argparse
import gc
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import optuna
import torch
import torch.nn as nn
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from torch.utils.data import DataLoader

from ceit.config import Config
from ceit.data import QuantileNormalizer, SensorDataset, collate_fn, load_from_data_path
from ceit.model import CEiT
from ceit.perceiver import PerceiverBaseline

log = logging.getLogger(__name__)


def _clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible HPO trials.

    Duplicated from ``scripts.train.set_seed`` to avoid a cross-script import;
    keep the two in sync. Called at the start of every trial so that the
    weight initialisation and DataLoader shuffling are reproducible across
    HPO runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _create_datasets(cfg: Config, batch_size: int, srt_prob: float):
    df = load_from_data_path(cfg.data.path)
    normalizer = QuantileNormalizer()
    normalizer.fit(df, start_date=cfg.data.train_start, end_date=cfg.data.train_end)

    train_ds = SensorDataset(
        data_path=cfg.data.path,
        window=cfg.data.window,
        start_date=cfg.data.train_start,
        end_date=cfg.data.train_end,
        normalizer=normalizer,
        deterministic=False,
        teacher_forcing_prob=srt_prob,
        min_sensors=10,
    )
    val_ds = SensorDataset(
        data_path=cfg.data.path,
        window=cfg.data.window,
        start_date=cfg.data.val_start,
        end_date=cfg.data.val_end,
        normalizer=normalizer,
        deterministic=True,
        teacher_forcing_prob=0.0,
        min_sensors=10,
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_dl, val_dl, normalizer


def _validate(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        if device == "cuda":
            batch = {k: v.cuda() for k, v in batch.items()}
        out = model(batch)
        factor = batch["query_mask"].numel() / batch["query_mask"].sum()
        total += (criterion(out["query_values"], batch["query_values"]) * factor).item()
        n += 1
    model.train()
    return total / n if n else 0.0


def objective(trial: optuna.Trial, cfg: Config, model_type: str, device: str) -> float:
    """Optuna objective function."""
    # Reset RNGs at the start of every trial so weight init / DataLoader
    # shuffle are reproducible. Without this the same hyperparameters can
    # yield different validation losses across HPO runs.
    set_seed(cfg.training.seed, cfg.training.deterministic)

    # Shared hyperparameters (same search space for both models). Perceiver IO
    # used to inherit CEiT's tuned values, which made "fair comparison" claims
    # untenable — now both models tune the full set independently.
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    bs = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    d_model = trial.suggest_categorical("d_model", [256, 512, 768, 1024])
    num_layers = trial.suggest_int("num_layers", 2, 8)
    nhead = trial.suggest_categorical("nhead", [4, 8, 16])
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    vml = trial.suggest_int("value_mlp_layers", 1, 3)
    oml = trial.suggest_int("output_mlp_layers", 1, 3)
    srt = trial.suggest_float("srt_prob", 0.0, 0.5)
    # ``sigma`` only matters when ``use_gff=True``; with the learnable linear
    # position encoder it is unused, so sampling it would waste a TPE axis.
    if cfg.model.use_gff:
        sigma = trial.suggest_float("sigma", 0.5, 2.0)
    else:
        sigma = 1.0

    if model_type == "perceiver":
        num_latents = trial.suggest_categorical("num_latents", [4, 8, 16, 32, 64])
        latent_dim = trial.suggest_categorical("latent_dim", [128, 256, 384, 512, 768])
        cross_heads = trial.suggest_categorical("cross_heads", [1, 2, 4, 8])
        decoder_ff = trial.suggest_categorical("decoder_ff", [True, False])
    else:
        num_latents, latent_dim = 32, 384
        cross_heads, decoder_ff = 1, True

    if d_model % nhead != 0:
        raise optuna.TrialPruned()

    try:
        train_dl, val_dl, _ = _create_datasets(cfg, bs, srt)

        if model_type == "perceiver":
            model = PerceiverBaseline(
                window=cfg.data.window,
                d_model=d_model,
                num_latents=num_latents,
                latent_dim=latent_dim,
                depth=num_layers,
                nhead=nhead,
                dropout=dropout,
                value_mlp_layers=vml,
                output_mlp_layers=oml,
                sigma=sigma,
                use_gff=cfg.model.use_gff,
                use_type_embed=cfg.model.use_type_embed,
                cross_heads=cross_heads,
                decoder_ff=decoder_ff,
            )
        else:
            model = CEiT(
                window=cfg.data.window,
                d_model=d_model,
                num_layers=num_layers,
                nhead=nhead,
                dropout=dropout,
                value_mlp_layers=vml,
                output_mlp_layers=oml,
                sigma=sigma,
                use_gff=cfg.model.use_gff,
                use_type_embed=cfg.model.use_type_embed,
            )

        if device == "cuda" and torch.cuda.is_available():
            model = model.cuda()

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        best_val = float("inf")
        patience_counter = 0
        step = 0
        max_steps = cfg.tune.max_steps
        val_interval = cfg.training.val_interval
        patience = cfg.training.patience

        for _epoch in range(cfg.training.epochs):
            model.train()
            for batch in train_dl:
                if device == "cuda":
                    batch = {k: v.cuda() for k, v in batch.items()}
                optimizer.zero_grad()
                out = model(batch)
                factor = batch["query_mask"].numel() / batch["query_mask"].sum()
                loss = criterion(out["query_values"], batch["query_values"]) * factor
                loss.backward()
                optimizer.step()
                step += 1

                if step % val_interval == 0:
                    vl = _validate(model, val_dl, criterion, device)
                    if vl < best_val - cfg.training.min_delta:
                        best_val = vl
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            return best_val

                    trial.report(vl, step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                    model.train()

                if step >= max_steps:
                    return best_val

        return best_val
    except Exception:
        raise
    finally:
        _clear_memory()


def main():
    """Parse CLI arguments and run an Optuna study with the chosen sampler."""
    parser = argparse.ArgumentParser(description="CEiT hyperparameter tuning")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model-type", type=str, default="ceit", choices=["ceit", "perceiver"])
    args, overrides = parser.parse_known_args()

    cfg = Config.from_yaml(args.config)
    if overrides:
        cfg.apply_overrides(overrides)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    device = cfg.training.device
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA unavailable, using CPU.")
        device = "cpu"

    out_dir = Path(cfg.tune.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "optuna.db"

    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)

    # Both model types now share the same TPE sampler and trial budget so that
    # tuning effort is symmetric. Perceiver IO previously used GridSampler with
    # n_trials=25 over only 2 axes while CEiT used TPE with n_trials=100 over
    # 10 axes — that asymmetry undermined fair-comparison claims.
    seed = int(time.time() * 1e6) % (2**31) + os.getpid() % 1000
    sampler = TPESampler(seed=seed)
    n_trials = cfg.tune.n_trials

    study_name = cfg.tune.study_name or f"ceit_tune_{args.model_type}"
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        direction="minimize",
        pruner=pruner,
        sampler=sampler,
    )

    study.optimize(
        lambda trial: objective(trial, cfg, args.model_type, device),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    log.info("Best value: %.6f", study.best_value)
    log.info("Best params: %s", study.best_params)

    (out_dir / "best_params.txt").write_text(
        f"Best value: {study.best_value:.6f}\nParams: {study.best_params}\n"
        f"Trials: {len(study.trials)}\n"
    )


if __name__ == "__main__":
    main()
