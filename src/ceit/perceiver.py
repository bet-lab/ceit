"""Perceiver IO baseline model for sensor time-series prediction."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from perceiver_pytorch import PerceiverIO

from .model import GaussianFourierEncoder, LinearPositionEncoder


class PerceiverBaseline(nn.Module):
    """Perceiver IO baseline that mirrors the CEiT input/query interface."""

    def __init__(
        self,
        window,
        d_model,
        num_types=20,
        num_latents=32,
        latent_dim=256,
        depth=4,
        nhead=8,
        sigma=1,
        value_mlp_layers=2,
        output_mlp_layers=2,
        dropout=0.1,
        use_gff=True,
        use_type_embed=True,
        cross_heads=1,
        decoder_ff=True,
    ):
        """Initialize the Perceiver IO baseline.

        Parameters
        ----------
        window : int
            Time window length ``T``.
        d_model : int
            Embedding dimension shared by tokens and queries.
        num_types : int, optional
            Number of sensor types, by default 20.
        num_latents : int, optional
            Number of Perceiver latent vectors, by default 32.
        latent_dim : int, optional
            Latent dimension inside the Perceiver, by default 256.
        depth : int, optional
            Number of self-attention blocks in the latent stack, by default 4.
        nhead : int, optional
            Number of attention heads in the latent stack, by default 8.
        sigma : float, optional
            Sigma for the Gaussian Fourier encoder, by default 1.
        value_mlp_layers : int, optional
            Number of MLP layers used to embed input values, by default 2.
        output_mlp_layers : int, optional
            Number of MLP layers used to project queries to outputs, by default 2.
        dropout : float, optional
            Dropout rate applied inside ``value_mlp`` and ``output_mlp``. The
            underlying ``perceiver-pytorch`` library does not expose dropout
            hooks for its attention/feedforward blocks, so dropout here is
            confined to the wrapper MLPs. By default 0.1.
        use_gff : bool, optional
            Use Gaussian Fourier positional encoding when True, otherwise a
            linear projection, by default True.
        use_type_embed : bool, optional
            Use a learnable sensor-type embedding, by default True.
        cross_heads : int, optional
            Number of heads in the encoder/decoder cross-attention blocks of
            Perceiver IO, by default 1 (Jaegle 2022 reference value).
        decoder_ff : bool, optional
            Enable the decoder feedforward block after the decoder
            cross-attention (Jaegle 2022 optional component), by default True.
        """
        super().__init__()
        self.window = window
        self.value_mlp = self._build_mlp(window, d_model, value_mlp_layers, dropout)

        self.use_gff = use_gff
        if use_gff:
            self.pos_encoder = GaussianFourierEncoder(d_model, sigma=sigma)
        else:
            self.pos_encoder = LinearPositionEncoder(d_model)

        self.use_type_embed = use_type_embed
        if use_type_embed:
            self.type_embed = nn.Embedding(num_types, d_model)

        # Perceiver IO core bottleneck
        self.perceiver = PerceiverIO(
            dim=d_model,
            queries_dim=d_model,
            logits_dim=None,
            depth=depth,
            num_latents=num_latents,
            latent_dim=latent_dim,
            cross_heads=cross_heads,
            latent_heads=nhead,
            cross_dim_head=64,
            latent_dim_head=latent_dim // nhead if latent_dim % nhead == 0 else 64,
            weight_tie_layers=False,
            decoder_ff=decoder_ff,
        )

        self.output_mlp = self._build_mlp(d_model, window, output_mlp_layers, dropout)

        self.model_config = {
            "window": window,
            "d_model": d_model,
            "num_types": num_types,
            "num_latents": num_latents,
            "latent_dim": latent_dim,
            "depth": depth,
            "nhead": nhead,
            "sigma": sigma,
            "value_mlp_layers": value_mlp_layers,
            "output_mlp_layers": output_mlp_layers,
            "dropout": dropout,
            "use_gff": use_gff,
            "use_type_embed": use_type_embed,
            "cross_heads": cross_heads,
            "decoder_ff": decoder_ff,
        }

    def _build_mlp(
        self,
        input_dim: int,
        output_dim: int,
        num_layers: int,
        dropout: float = 0.0,
    ) -> nn.Module:
        """Build an MLP with ``num_layers`` linear layers and ReLU activations.

        Parameters
        ----------
        input_dim : int
            Input feature dimension.
        output_dim : int
            Output feature dimension.
        num_layers : int
            Number of linear layers (must be at least 1).
        dropout : float, optional
            Dropout probability applied after each ReLU activation. No dropout
            is inserted when ``dropout <= 0`` or when ``num_layers == 1``.
            By default 0.0.

        Returns
        -------
        nn.Module
            Either a single ``nn.Linear`` or a ``nn.Sequential`` MLP.
        """
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")
        if num_layers == 1:
            return nn.Linear(input_dim, output_dim)

        layers = []
        hidden_dim = input_dim if input_dim == output_dim else max(input_dim, output_dim)
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, batch):
        """Run a forward pass through the Perceiver IO baseline.

        Parameters
        ----------
        batch : dict
            Dictionary containing ``input_values``, ``input_positions``,
            ``input_types``, ``query_positions``, ``query_types``,
            ``input_mask`` and ``query_mask``.

        Returns
        -------
        dict
            Dictionary with key ``query_values`` of shape ``(B, N_q, T)``.
        """
        input_values = batch["input_values"]
        input_positions = batch["input_positions"]
        input_types = batch["input_types"]
        query_positions = batch["query_positions"]
        query_types = batch["query_types"]
        query_mask = batch["query_mask"]

        # Embeddings
        input_val_emb = self.value_mlp(input_values)
        input_pos_emb = self.pos_encoder(input_positions)
        query_pos_emb = self.pos_encoder(query_positions)

        if self.use_type_embed:
            input_type_emb = self.type_embed(input_types)
            query_type_emb = self.type_embed(query_types)
            input_tokens = input_pos_emb + input_type_emb + input_val_emb
            query_tokens = query_pos_emb + query_type_emb
        else:
            input_tokens = input_pos_emb + input_val_emb
            query_tokens = query_pos_emb

        # Perceiver IO computation
        # input_tokens: [B, N_in, d_model] -> keys/values
        # query_tokens: [B, N_out, d_model] -> queries
        input_mask = batch["input_mask"].bool()  # [B, N_in], True=valid, False=pad
        perceiver_out = self.perceiver(
            input_tokens, mask=input_mask, queries=query_tokens
        )  # [B, N_out, d_model]

        # Final prediction
        predicted_query_values = self.output_mlp(perceiver_out)  # [B, N_out, window]
        predicted_query_values[query_mask == 0] = 0

        return {
            "query_values": predicted_query_values,
        }

    def save_model(self, filepath: str, **kwargs) -> None:
        """Save the model state and configuration to ``filepath``.

        Parameters
        ----------
        filepath : str
            Destination file path; parent directories are created if missing.
        **kwargs
            Additional metadata to be stored alongside the checkpoint.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        save_dict = {
            "model_state_dict": self.state_dict(),
            "model_config": self.model_config,
            "model_class": self.__class__.__name__,
            **kwargs,
        }
        torch.save(save_dict, filepath)

    @classmethod
    def load_model(cls, filepath: str, device: str | None = None) -> tuple:
        """Load a saved Perceiver baseline checkpoint.

        Parameters
        ----------
        filepath : str
            Path to the saved checkpoint.
        device : str, optional
            Device to move the model onto, by default ``"cpu"``.

        Returns
        -------
        tuple
            ``(model, metadata)`` where ``metadata`` excludes the model state
            and configuration entries.
        """
        if device is None:
            device = "cpu"
        checkpoint = torch.load(filepath, map_location="cpu")
        config = checkpoint["model_config"]
        model = cls(**config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.cuda() if device == "cuda" and torch.cuda.is_available() else model.cpu()
        metadata = {
            k: v for k, v in checkpoint.items() if k not in ["model_state_dict", "model_config"]
        }
        return model, metadata

    def get_model_info(self) -> dict[str, Any]:
        """Return model configuration plus parameter and device information.

        Returns
        -------
        dict
            Combined model configuration with ``total_params``,
            ``trainable_params``, ``device`` and ``training_mode``.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            **self.model_config,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "device": next(self.parameters()).device,
            "training_mode": self.training,
        }
