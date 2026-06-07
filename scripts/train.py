"""CEiT training script — YAML config driven.

Usage:
    uv run python scripts/train.py --config configs/train.yaml
    uv run python scripts/train.py --config configs/train.yaml --model.d_model 512
"""

import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import SWALR, AveragedModel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ceit.config import Config
from ceit.data import QuantileNormalizer, SensorDataset, collate_fn, load_from_data_path
from ceit.model import CEiT
from ceit.perceiver import PerceiverBaseline

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Early stopping helper that tracks validation loss improvements.

    Parameters
    ----------
    patience : int, default=7
        Number of consecutive non-improving validations to tolerate
        before signalling that training should stop.
    min_delta : float, default=0.0
        Minimum decrease in validation loss to count as an improvement.
    """

    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """Update internal state with a new validation loss.

        Parameters
        ----------
        val_loss : float
            The latest validation loss value.

        Returns
        -------
        bool
            ``True`` once the patience threshold has been exceeded,
            otherwise ``False``.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            log.info("Val loss improved: %.6f", val_loss)
        else:
            self.counter += 1
            log.info("No improvement (%d/%d)", self.counter, self.patience)
            if self.counter >= self.patience:
                self.early_stop = True
                log.info("Early stopping triggered. Best: %.6f", self.best_loss)
        return self.early_stop


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Parameters
    ----------
    seed : int
        Seed value applied to all RNGs.
    deterministic : bool, default=True
        If ``True``, force cuDNN and PyTorch into deterministic mode
        (with ``warn_only=True``) at the cost of some performance.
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


def worker_init_fn(worker_id: int) -> None:
    """Reseed Python and NumPy RNGs inside each DataLoader worker.

    Parameters
    ----------
    worker_id : int
        Identifier of the worker process supplied by the DataLoader.
    """
    np.random.seed(torch.initial_seed() % 2**32)
    random.seed(torch.initial_seed() % 2**32)


# ---------------------------------------------------------------------------
# Dataset / Model factories
# ---------------------------------------------------------------------------


def create_datasets(cfg: Config):
    """Build train/val/test datasets and DataLoaders from a config.

    Parameters
    ----------
    cfg : Config
        Resolved configuration providing data, training, and split fields.

    Returns
    -------
    tuple
        ``(train_dl, val_dl, test_dl, normalizer)`` where each ``*_dl`` is a
        ``torch.utils.data.DataLoader`` and ``normalizer`` is the fitted
        :class:`QuantileNormalizer`.
    """
    df = load_from_data_path(cfg.data.path)
    normalizer = QuantileNormalizer()
    normalizer.fit(df, start_date=cfg.data.train_start, end_date=cfg.data.train_end)

    gen = torch.Generator()
    gen.manual_seed(cfg.training.seed)

    common = {
        "data_path": cfg.data.path,
        "window": cfg.data.window,
        "normalizer": normalizer,
        "min_sensors": 10,
    }

    train_ds = SensorDataset(
        **common,
        start_date=cfg.data.train_start,
        end_date=cfg.data.train_end,
        deterministic=False,
        teacher_forcing_prob=cfg.training.srt_prob,
    )
    val_ds = SensorDataset(
        **common,
        start_date=cfg.data.val_start,
        end_date=cfg.data.val_end,
        deterministic=True,
        teacher_forcing_prob=0.0,
    )
    test_ds = SensorDataset(
        **common,
        start_date=cfg.data.test_start,
        end_date=cfg.data.test_end,
        deterministic=True,
        teacher_forcing_prob=0.0,
    )

    def mk_dl(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=cfg.data.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            worker_init_fn=worker_init_fn,
            generator=gen if shuffle else None,
        )

    log.info("Datasets — train: %d, val: %d, test: %d", len(train_ds), len(val_ds), len(test_ds))
    return mk_dl(train_ds, True), mk_dl(val_ds, False), mk_dl(test_ds, False), normalizer


def create_model(cfg: Config, model_type: str = "ceit") -> nn.Module:
    """Instantiate the requested model and move it to the configured device.

    Parameters
    ----------
    cfg : Config
        Resolved configuration providing model and training fields.
    model_type : {"ceit", "perceiver"}, default="ceit"
        Architecture to construct.

    Returns
    -------
    nn.Module
        The constructed model, on CUDA when available and requested.
    """
    m = cfg.model
    common = {
        "window": cfg.data.window,
        "d_model": m.d_model,
        "nhead": m.num_heads,
        "dropout": m.dropout,
        "value_mlp_layers": m.value_mlp_layers,
        "output_mlp_layers": m.output_mlp_layers,
        "sigma": m.sigma,
        "use_gff": m.use_gff,
        "use_type_embed": m.use_type_embed,
    }
    if model_type == "perceiver":
        model = PerceiverBaseline(
            **common,
            depth=m.num_layers,
            num_latents=m.num_latents,
            latent_dim=m.latent_dim,
            cross_heads=m.cross_heads,
            decoder_ff=m.decoder_ff,
        )
    else:
        model = CEiT(**common, num_layers=m.num_layers)

    device = cfg.training.device
    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
    total = sum(p.numel() for p in model.parameters())
    log.info("Model created — %s, %s params", type(model).__name__, f"{total:,}")
    return model


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate(model, loader, criterion, device):
    """Compute the mean masked validation loss over a loader.

    Parameters
    ----------
    model : nn.Module
        Model to evaluate; switched to ``eval`` mode and back to ``train``.
    loader : DataLoader
        Validation data loader.
    criterion : Callable
        Loss function applied to ``query_values`` predictions and targets.
    device : str
        Either ``"cuda"`` or ``"cpu"``.

    Returns
    -------
    float
        Average per-batch loss, scaled by the inverse mask density.
    """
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


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(cfg: Config, model_type: str = "ceit") -> dict:
    """Run the full training loop with SWA and early stopping.

    Parameters
    ----------
    cfg : Config
        Resolved configuration controlling data, model, and training.
    model_type : {"ceit", "perceiver"}, default="ceit"
        Architecture to train.

    Returns
    -------
    dict
        Summary with keys ``total_steps``, ``best_val_loss``,
        ``best_swa_val_loss``, ``swa_active``, and ``run_dir``.
    """
    device = cfg.training.device
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA unavailable, falling back to CPU.")
        cfg.training.device = device = "cpu"

    set_seed(cfg.training.seed, cfg.training.deterministic)
    train_dl, val_dl, _test_dl, _normalizer = create_datasets(cfg)
    model = create_model(cfg, model_type)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)

    # SWA
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=cfg.training.swa_lr)
    swa_active = False
    swa_stagnation = 0
    swa_trigger_best = float("inf")
    best_swa_val = float("inf")

    # Run dir — use run_name for idempotent runs, fallback to timestamp
    run_name = cfg.training.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.training.save_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(run_dir / "config.yaml")
    writer = SummaryWriter(log_dir=run_dir / "tensorboard")

    es = EarlyStopping(patience=cfg.training.patience, min_delta=cfg.training.min_delta)
    best_val = float("inf")
    train_losses, val_losses, swa_val_losses = [], [], []
    step = 0

    log.info(
        "Training starts — epochs=%d, lr=%.6f, save_dir=%s",
        cfg.training.epochs,
        cfg.training.learning_rate,
        run_dir,
    )

    for epoch in range(cfg.training.epochs):
        pbar = tqdm(train_dl, desc=f"Epoch {epoch + 1}")
        epoch_losses = []

        for batch in pbar:
            if device == "cuda":
                batch = {k: v.cuda() for k, v in batch.items()}

            optimizer.zero_grad()
            out = model(batch)
            factor = batch["query_mask"].numel() / batch["query_mask"].sum()
            loss = criterion(out["query_values"], batch["query_values"]) * factor
            loss.backward()
            optimizer.step()

            if swa_active:
                swa_model.update_parameters(model)
                swa_scheduler.step()

            train_losses.append(loss.item())
            epoch_losses.append(loss.item())
            writer.add_scalar("Loss/Train_Step", loss.item(), step)

            if step % cfg.training.log_interval == 0 and step > 0:
                avg = np.mean(epoch_losses[-cfg.training.log_interval :])
                pbar.set_postfix(loss=f"{avg:.6f}")
                log.info("Epoch %d Step %d Loss %.6f", epoch + 1, step, avg)

            # Validation
            if step % cfg.training.val_interval == 0 and step > 0:
                vl = validate(model, val_dl, criterion, device)
                val_losses.append(vl)
                writer.add_scalar("Loss/Validation", vl, step)
                log.info("Step %d — Val %.6f", step, vl)

                if vl < best_val:
                    best_val = vl
                    model.save_model(
                        run_dir / "best_model.pth", epoch=epoch, global_step=step, val_loss=vl
                    )
                    log.info("Saved best model (step %d)", step)

                # SWA trigger
                if not swa_active:
                    if vl < swa_trigger_best - cfg.training.min_delta:
                        swa_stagnation = 0
                        swa_trigger_best = vl
                    else:
                        swa_stagnation += 1
                        if swa_stagnation >= cfg.training.swa_patience:
                            swa_active = True
                            es.counter = 0
                            es.best_loss = float("inf")
                            log.info("SWA activated at step %d", step)

                if swa_active:
                    swa_vl = validate(swa_model, val_dl, criterion, device)
                    swa_val_losses.append(swa_vl)
                    writer.add_scalar("Loss/SWA_Validation", swa_vl, step)
                    if swa_vl < best_swa_val:
                        best_swa_val = swa_vl
                        torch.save(
                            {
                                "model_state_dict": swa_model.module.state_dict(),
                                "model_config": model.model_config,
                                "model_class": type(model).__name__,
                                "epoch": epoch,
                                "global_step": step,
                                "swa_val_loss": swa_vl,
                            },
                            run_dir / "best_swa_model.pth",
                        )
                        log.info("Saved best SWA model (step %d, loss %.6f)", step, swa_vl)

                es_loss = swa_vl if (swa_active and swa_val_losses) else vl
                if es(es_loss):
                    break

            step += 1

        if es.early_stop:
            break
        writer.add_scalar("Loss/Train_Epoch", np.mean(epoch_losses), epoch)

    # SWA BN update
    if swa_active:
        log.info("Updating SWA BatchNorm statistics...")
        torch.optim.swa_utils.update_bn(train_dl, swa_model, device=torch.device(device))
        torch.save(
            {
                "model_state_dict": swa_model.module.state_dict(),
                "model_config": model.model_config,
                "model_class": type(model).__name__,
                "global_step": step,
            },
            run_dir / "swa_model_final.pth",
        )

    writer.close()

    result = {
        "total_steps": step,
        "best_val_loss": best_val,
        "best_swa_val_loss": best_swa_val if swa_active else None,
        "swa_active": swa_active,
        "run_dir": str(run_dir),
    }
    (run_dir / "train_result.json").write_text(json.dumps(result, indent=2, default=str))
    log.info("Training complete. Results in %s", run_dir)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    """Parse CLI arguments, build the config, and launch a training run."""
    parser = argparse.ArgumentParser(description="CEiT training")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument("--model-type", type=str, default="ceit", choices=["ceit", "perceiver"])
    args, overrides = parser.parse_known_args()

    cfg = Config.from_yaml(args.config)
    if overrides:
        cfg.apply_overrides(overrides)

    # Setup logging
    datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )

    train(cfg, model_type=args.model_type)


if __name__ == "__main__":
    main()
