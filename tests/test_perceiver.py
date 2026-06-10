import sys
from pathlib import Path

import pytest
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ceit.perceiver import PerceiverBaseline


@pytest.fixture
def mock_batch():
    """Provide a random batch dict matching the Perceiver baseline's input schema."""
    B = 2
    N_in = 15
    N_out = 5
    T = 48

    input_mask = torch.ones(B, N_in)
    query_mask = torch.ones(B, N_out)

    input_values = torch.randn(B, N_in, T)

    input_positions = torch.randn(B, N_in, 3)
    query_positions = torch.randn(B, N_out, 3)

    input_types = torch.randint(0, 4, (B, N_in))
    query_types = torch.randint(0, 4, (B, N_out))

    return {
        "input_values": input_values,
        "input_positions": input_positions,
        "input_types": input_types,
        "query_positions": query_positions,
        "query_types": query_types,
        "query_mask": query_mask,
        "input_mask": input_mask,
    }


def test_perceiver_shapes(mock_batch):
    """Verify the Perceiver baseline produces outputs with the expected shape."""
    model = PerceiverBaseline(
        window=48, d_model=128, num_latents=16, latent_dim=64, depth=2, nhead=4
    )

    out = model(mock_batch)

    assert "query_values" in out
    preds = out["query_values"]

    B, N_out = mock_batch["query_positions"].shape[:2]
    T = 48
    assert preds.shape == (B, N_out, T)


def test_perceiver_data_leakage(mock_batch):
    """Verify gradients flow back to the input values, indicating they are used."""
    model = PerceiverBaseline(window=48, d_model=64, num_latents=8, latent_dim=32, depth=1, nhead=2)
    mock_batch["input_values"].requires_grad = True

    out = model(mock_batch)
    loss = out["query_values"].sum()
    loss.backward()

    assert mock_batch["input_values"].grad is not None
    assert mock_batch["input_values"].grad.abs().sum() > 0


def test_perceiver_overfitting(mock_batch):
    """Overfit the Perceiver baseline on a single batch to confirm it can learn."""
    model = PerceiverBaseline(
        window=48, d_model=128, num_latents=32, latent_dim=64, depth=2, nhead=4
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    target = torch.randn(2, 5, 48)

    # Train for 500 steps
    for _ in range(500):
        optimizer.zero_grad()
        out = model(mock_batch)
        loss = torch.nn.functional.mse_loss(out["query_values"], target)
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    print(f"Final overfitting loss: {final_loss}")
    assert final_loss < 0.1, f"Model failed to overfit, final loss: {final_loss}"


def test_perceiver_input_mask():
    """Verify that masked (padded) input sensors do not affect output."""
    B, N_in, N_out, T = 2, 10, 3, 48
    model = PerceiverBaseline(window=T, d_model=64, num_latents=8, latent_dim=32, depth=1, nhead=2)
    model.eval()

    batch = {
        "input_values": torch.randn(B, N_in, T),
        "input_positions": torch.randn(B, N_in, 3),
        "input_types": torch.randint(0, 4, (B, N_in)),
        "query_positions": torch.randn(B, N_out, 3),
        "query_types": torch.randint(0, 4, (B, N_out)),
        "query_mask": torch.ones(B, N_out),
        "input_mask": torch.ones(B, N_in),
    }

    # Only first 5 sensors are valid
    batch["input_mask"][:, 5:] = 0

    with torch.no_grad():
        out_a = model(batch)["query_values"].clone()

    # Change masked sensor values — output should be identical
    batch["input_values"][:, 5:] = torch.randn(B, N_in - 5, T) * 100
    with torch.no_grad():
        out_b = model(batch)["query_values"]

    assert torch.allclose(out_a, out_b, atol=1e-5), (
        f"Masked inputs affected output. Max diff: {(out_a - out_b).abs().max().item()}"
    )
