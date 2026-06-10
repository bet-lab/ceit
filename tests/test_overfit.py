import sys
from pathlib import Path

import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))
from ceit.perceiver import PerceiverBaseline


@torch.no_grad()
def get_batch():
    """Construct a random mock batch for the Perceiver overfitting script."""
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


def run_overfit():
    """Overfit a Perceiver baseline on a single mock batch as a sanity check."""
    mock_batch = get_batch()
    model = PerceiverBaseline(
        window=48, d_model=128, num_latents=32, latent_dim=64, depth=2, nhead=4
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    target = torch.randn(2, 5, 48)

    for i in range(500):
        optimizer.zero_grad()
        out = model(mock_batch)
        loss = torch.nn.functional.mse_loss(out["query_values"], target)
        loss.backward()
        optimizer.step()
        if i % 100 == 0:
            print(f"Step {i} loss {loss.item()}")
    print(f"Final loss {loss.item()}")


if __name__ == "__main__":
    run_overfit()
