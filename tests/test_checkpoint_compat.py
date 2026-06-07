"""Verify that legacy smartfarm checkpoints load into the renamed CEiT class."""

import os

import pytest
import torch

from ceit.model import CEiT
from ceit.perceiver import PerceiverBaseline

# Path to the original smartfarm-uos-itransformer checkpoints.
# Set via env var to run legacy compatibility checks.
_CKPT_ROOT = os.environ.get(
    "LEGACY_CHECKPOINT_DIR",
    "",
)

FULL_MODEL = os.path.join(_CKPT_ROOT, "20260411_175441", "best_swa_model.pth") if _CKPT_ROOT else ""
NO_TYPE_MODEL = os.path.join(_CKPT_ROOT, "20260411_114003", "best_swa_model.pth") if _CKPT_ROOT else ""
NO_SRT_MODEL = os.path.join(_CKPT_ROOT, "20260411_121928", "best_swa_model.pth") if _CKPT_ROOT else ""
PERCEIVER_MODEL = os.path.join(_CKPT_ROOT, "20260411_150835", "best_swa_model.pth") if _CKPT_ROOT else ""


def _skip_if_missing(path: str):
    if not os.path.exists(path):
        pytest.skip(f"Checkpoint not found: {path}")


class TestCEiTCheckpointCompat:
    """Checks that legacy CEiT checkpoints load under the renamed class."""

    def test_load_full_model(self):
        """Load the full CEiT checkpoint and verify it has parameters."""
        _skip_if_missing(FULL_MODEL)
        model, _meta = CEiT.load_model(FULL_MODEL, use_custom_encoder=True, device="cpu")
        assert model is not None
        assert sum(p.numel() for p in model.parameters()) > 0

    def test_load_no_type_model(self):
        """Load the no-type ablation checkpoint."""
        _skip_if_missing(NO_TYPE_MODEL)
        model, _meta = CEiT.load_model(NO_TYPE_MODEL, use_custom_encoder=True, device="cpu")
        assert model is not None

    def test_load_no_srt_model(self):
        """Load the no-SRT ablation checkpoint."""
        _skip_if_missing(NO_SRT_MODEL)
        model, _meta = CEiT.load_model(NO_SRT_MODEL, use_custom_encoder=True, device="cpu")
        assert model is not None

    def test_full_model_config(self):
        """Verify that the full model's config matches the expected hyperparameters."""
        _skip_if_missing(FULL_MODEL)
        model, _ = CEiT.load_model(FULL_MODEL, use_custom_encoder=True, device="cpu")
        assert model.model_config["d_model"] == 768
        assert model.model_config["num_layers"] == 3
        assert model.model_config["nhead"] == 8

    def test_forward_pass(self):
        """Loaded model can run a forward pass with dummy data."""
        _skip_if_missing(FULL_MODEL)
        model, _ = CEiT.load_model(FULL_MODEL, use_custom_encoder=True, device="cpu")
        model.eval()
        B, Ns, Nq, T = 2, 5, 3, 48
        batch = {
            "input_values": torch.randn(B, Ns, T),
            "input_positions": torch.rand(B, Ns, 3),
            "input_types": torch.randint(1, 5, (B, Ns)),
            "input_mask": torch.ones(B, Ns, dtype=torch.long),
            "query_positions": torch.rand(B, Nq, 3),
            "query_types": torch.randint(1, 5, (B, Nq)),
            "query_mask": torch.ones(B, Nq, dtype=torch.long),
        }
        with torch.no_grad():
            out = model(batch)
        assert out["query_values"].shape == (B, Nq, T)


class TestPerceiverCheckpointCompat:
    """Checks that legacy Perceiver baseline checkpoints load correctly."""

    def test_load_perceiver(self):
        """Load the Perceiver baseline checkpoint and verify it has parameters."""
        _skip_if_missing(PERCEIVER_MODEL)
        model, _meta = PerceiverBaseline.load_model(PERCEIVER_MODEL, device="cpu")
        assert model is not None
        assert sum(p.numel() for p in model.parameters()) > 0
