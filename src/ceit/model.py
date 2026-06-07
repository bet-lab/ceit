"""CEiT transformer model and Gaussian Fourier Features encoder.

Defines the Contextually Extended iTransformer (CEiT) along with its custom
encoder layers, positional encoders, and attention-mask helpers.
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


# 섹션 2.2에서 설명한 커스텀 TransformerEncoderLayer 정의
class CustomTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """Transformer encoder layer that exposes per-head attention weights."""

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation=F.relu,
        layer_norm_eps=1e-5,
        batch_first=False,
    ):
        """Initialize the custom encoder layer.

        Parameters
        ----------
        d_model : int
            Embedding dimension.
        nhead : int
            Number of attention heads.
        dim_feedforward : int, optional
            Feed-forward hidden dimension, by default 2048.
        dropout : float, optional
            Dropout probability, by default 0.1.
        activation : Callable, optional
            Activation used in the feed-forward block, by default ``F.relu``.
        layer_norm_eps : float, optional
            Epsilon for layer normalization, by default 1e-5.
        batch_first : bool, optional
            If True, expects ``(B, L, D)`` inputs, by default False.
        """
        # PyTorch 1.9.0 이상에서는 activation 인수가 문자열 또는 함수일 수 있습니다.
        # 이전 버전을 사용하는 경우 이 부분을 조정해야 할 수 있습니다.
        super().__init__(
            d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first
        )

    # self_attn을 호출하고 가중치를 반환하도록 forward 메서드 오버라이드
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        """Run the encoder layer and return attention weights.

        Parameters
        ----------
        src : torch.Tensor
            Input tensor of shape ``(B, L, d_model)`` (when ``batch_first``).
        src_mask : torch.Tensor, optional
            Attention mask of shape ``(L, L)`` or ``(B*nhead, L, L)``.
        src_key_padding_mask : torch.Tensor, optional
            Boolean mask of shape ``(B, L)`` marking padding positions.

        Returns
        -------
        tuple of torch.Tensor
            ``(output, attn_weights)`` where ``output`` has the same shape as
            ``src`` and ``attn_weights`` has shape ``(B, nhead, L, L)``.
        """
        # self-attention 부분
        # need_weights=True, average_attn_weights=False로 설정하여 헤드별 가중치 획득
        sa_out, sa_weights = self.self_attn(
            src,
            src,
            src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )

        src = src + self.dropout1(sa_out)
        src = self.norm1(src)

        # feed-forward 부분
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(ff_out)
        src = self.norm2(src)

        # (레이어 출력, 어텐션 가중치) 튜플 반환
        return src, sa_weights


# 커스텀 레이어를 사용하여 어텐션 가중치를 수집하는 커스텀 TransformerEncoder 정의
class CustomTransformerEncoder(nn.TransformerEncoder):
    """Transformer encoder that collects per-layer attention weights."""

    def __init__(self, encoder_layer, num_layers, norm=None):
        """Initialize the custom encoder.

        Parameters
        ----------
        encoder_layer : nn.Module
            A single encoder layer (typically ``CustomTransformerEncoderLayer``).
        num_layers : int
            Number of stacked encoder layers.
        norm : nn.Module, optional
            Optional normalization applied to the final output.
        """
        super().__init__(encoder_layer, num_layers, norm)

    def forward(self, src, mask=None, src_key_padding_mask=None):
        """Run all encoder layers and collect attention weights.

        Parameters
        ----------
        src : torch.Tensor
            Input tensor of shape ``(B, L, d_model)`` (when ``batch_first``).
        mask : torch.Tensor, optional
            Attention mask passed to every layer.
        src_key_padding_mask : torch.Tensor, optional
            Key padding mask passed to every layer.

        Returns
        -------
        tuple
            ``(output, attention_weights)`` where ``attention_weights`` is a
            list of per-layer attention tensors.
        """
        output = src
        attention_weights = []

        for mod in self.layers:
            # 커스텀 레이어는 (출력, 가중치) 튜플을 반환
            output, weights = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
            attention_weights.append(weights)

        if self.norm is not None:
            output = self.norm(output)

        # (최종 출력, 모든 레이어의 어텐션 가중치 리스트) 반환
        return output, attention_weights


class GaussianFourierEncoder(nn.Module):
    """Gaussian Fourier Features Positional Encoding (3D version)."""

    def __init__(self, d_model=256, sigma=10.0):
        """Initialize the Gaussian Fourier positional encoder.

        Parameters
        ----------
        d_model : int, optional
            Output embedding dimension (must be even), by default 256.
        sigma : float, optional
            Scale of the Gaussian projection matrix, by default 10.0.
        """
        super().__init__()
        input_dim = 3
        assert d_model % 2 == 0, "d_model must be even"
        # 3D version
        self.d_model = d_model
        self.input_dim = input_dim
        self.num_features = d_model // 2
        self.sigma = sigma

        # Register W as a buffer so it is not updated by gradient descent but saved with the model
        W = torch.randn(input_dim, self.num_features) * sigma
        self.register_buffer("W", W)

        self.fallback = nn.Parameter(torch.zeros(d_model))

    def forward(self, pos):
        """Encode 3D positions with Gaussian Fourier features.

        Parameters
        ----------
        pos : torch.Tensor
            Position tensor of shape ``(B, N, 3)``; may contain NaNs marking
            missing entries.

        Returns
        -------
        torch.Tensor
            Position embeddings of shape ``(B, N, d_model)``. NaN positions
            are replaced by a learnable fallback embedding.
        """
        # pos: [B, N, 3] (may contain NaNs)
        _B, _N, _ = pos.shape
        mask = ~torch.isnan(pos).any(dim=-1)  # [B, N]

        pos = pos.clone()
        pos[~mask] = 0.0

        # [B, N, 3] x [3, F] -> [B, N, F]
        proj = 2 * torch.pi * pos @ self.W  # [B, N, num_features]
        pos_embed = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)  # [B, N, d_model]

        n_nan = (~mask).sum().item()
        if n_nan > 0:
            pos_embed[~mask] = self.fallback.expand(n_nan, -1)
        return pos_embed


class LinearPositionEncoder(nn.Module):
    """Raw 3D coordinate → linear projection (ablation: no GFF)."""

    def __init__(self, d_model=256):
        """Initialize the linear position encoder.

        Parameters
        ----------
        d_model : int, optional
            Output embedding dimension, by default 256.
        """
        super().__init__()
        self.linear = nn.Linear(3, d_model)
        self.fallback = nn.Parameter(torch.zeros(d_model))

    def forward(self, pos):
        """Project 3D positions through a linear layer.

        Parameters
        ----------
        pos : torch.Tensor
            Position tensor of shape ``(B, N, 3)``; may contain NaNs.

        Returns
        -------
        torch.Tensor
            Position embeddings of shape ``(B, N, d_model)``. NaN positions
            are replaced by a learnable fallback embedding.
        """
        # pos: [B, N, 3] (may contain NaNs)
        _B, _N, _ = pos.shape
        mask = ~torch.isnan(pos).any(dim=-1)  # [B, N]
        pos = pos.clone()
        pos[~mask] = 0.0
        pos_embed = self.linear(pos)  # [B, N, d_model]
        n_nan = (~mask).sum().item()
        if n_nan > 0:
            pos_embed[~mask] = self.fallback.expand(n_nan, -1)
        return pos_embed


def build_attention_mask(mask_type_batch: torch.Tensor) -> torch.Tensor:
    """Build a per-batch attention mask from token-type labels.

    ``mask_type_batch`` is shape ``(batch_size, seq_len)`` with values
    ``0 = pad``, ``1 = input``, ``2 = query``.

    Parameters
    ----------
    mask_type_batch : torch.Tensor
        Token-type labels of shape ``(batch_size, seq_len)``.

    Returns
    -------
    torch.Tensor
        Float attention mask of shape ``(batch_size, seq_len, seq_len)`` where
        ``-inf`` blocks attention and ``0`` allows it.
    """
    B, L = mask_type_batch.shape
    attention_mask = torch.full((B, L, L), float("-inf"))

    for b in range(B):
        m = mask_type_batch[b]
        input_idx = (m == 1).nonzero(as_tuple=True)[0]
        query_idx = (m == 2).nonzero(as_tuple=True)[0]

        # input → input (self-attention among inputs)
        for i in input_idx:
            attention_mask[b, i, input_idx] = 0

        # query → input (query reads from input)
        for i in query_idx:
            attention_mask[b, i, input_idx] = 0

        # query → self only
        for i in query_idx:
            attention_mask[b, i, i] = 0

        # pad rows (query or input cannot read from pad)
        # Already -inf for everyone else by default

    return attention_mask


def build_attention_mask_vectorized(mask_type_batch: torch.Tensor) -> torch.Tensor:
    """Build a batched attention mask using vectorized operations.

    Parameters
    ----------
    mask_type_batch : torch.Tensor
        Token-type labels of shape ``(B, L)`` with values ``0 = pad``,
        ``1 = input``, ``2 = query``.

    Returns
    -------
    torch.Tensor
        Float attention mask of shape ``(B, L, L)`` where ``-inf`` blocks
        attention and ``0`` allows it.
    """
    B, L = mask_type_batch.shape

    # 확장해서 (B, L, 1)와 (B, 1, L)로 쿼리 vs 키 비교
    query_type = mask_type_batch.unsqueeze(2)  # (B, L, 1)
    key_type = mask_type_batch.unsqueeze(1)  # (B, 1, L)

    # 기본: 모든 위치 -inf
    attn_mask = torch.full((B, L, L), float("-inf"), device=mask_type_batch.device)

    # input → input (1 → 1)
    input_to_input = (query_type == 1) & (key_type == 1)
    attn_mask[input_to_input] = 0.0

    # query → input (2 → 1)
    query_to_input = (query_type == 2) & (key_type == 1)
    attn_mask[query_to_input] = 0.0

    # query → self only (2 → 2 where i == j)
    is_query = mask_type_batch == 2  # (B, L)
    eye = torch.eye(L, device=mask_type_batch.device).unsqueeze(0)  # (1, L, L)
    query_self = is_query.unsqueeze(1) & is_query.unsqueeze(2) & eye.bool()
    attn_mask[query_self] = 0.0

    return attn_mask


def expand_attn_mask_for_heads(attn_mask: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Replicate an attention mask across multiple attention heads.

    Expands ``attn_mask`` of shape ``(N, S, S)`` into shape
    ``(N * num_heads, S, S)`` so it can be passed to multi-head attention.

    Parameters
    ----------
    attn_mask : torch.Tensor
        Attention mask of shape ``(N, S, S)``.
    num_heads : int
        Number of attention heads to replicate over.

    Returns
    -------
    torch.Tensor
        Expanded mask of shape ``(N * num_heads, S, S)``.

    Examples
    --------
    >>> from smartfarm.model import expand_attn_mask_for_heads
    >>> from torch.nn import TransformerEncoder, TransformerEncoderLayer
    >>> encoder_layer = TransformerEncoderLayer(d_model=256, nhead=8, batch_first=True)
    >>> transformer_encoder = TransformerEncoder(encoder_layer, num_layers=4)
    >>> transformer_encoder.eval()
    >>> tokens = torch.randn(1, 10, 256)
    >>> attn_mask_1 = torch.randn(10, 10)
    >>> attn_mask_2 = expand_attn_mask_for_heads(attn_mask_1.unsqueeze(0), 8)
    """
    N, S, _ = attn_mask.shape
    # (N, 1, S, S) → (N, num_heads, S, S) → (N*num_heads, S, S)
    return attn_mask.unsqueeze(1).expand(-1, num_heads, -1, -1).reshape(N * num_heads, S, S)


class CEiT(nn.Module):
    """Contextually Extended iTransformer for sensor time-series prediction.

    Combines learned value embeddings, positional encodings (Gaussian Fourier
    or linear), and optional sensor-type embeddings, then refines them with a
    Transformer encoder under a custom input/query attention mask.
    """

    def __init__(
        self,
        window,
        d_model,
        num_types=20,
        num_layers=4,
        nhead=8,
        sigma=1,
        value_mlp_layers=2,
        output_mlp_layers=2,
        dropout=0.1,
        use_custom_encoder=False,
        use_gff=True,
        use_type_embed=True,
    ):
        """
        Sensor Transformer model for time series prediction.

        Parameters
        ----------
        window : int
            Time window size
        d_model : int
            Model dimension
        num_types : int, optional
            Number of sensor types, by default 20
        num_layers : int, optional
            Number of transformer layers, by default 4
        nhead : int, optional
            Number of attention heads, by default 8
        sigma : float, optional
            Sigma for positional encoding, by default 10.0
        value_mlp_layers : int, optional
            Number of layers in value MLP, by default 2
        output_mlp_layers : int, optional
            Number of layers in output MLP, by default 2
        dropout : float, optional
            Dropout rate, by default 0.1
        use_gff : bool, optional
            Use GFF positional encoding. If False, use linear projection. By default True
        use_type_embed : bool, optional
            Use learnable sensor-type embedding. If False, type info is ignored. By default True
        """
        super().__init__()
        self.value_mlp = self._build_mlp(window, d_model, value_mlp_layers)

        # Ablation (b): GFF vs linear position encoding
        self.use_gff = use_gff
        if use_gff:
            self.pos_encoder = GaussianFourierEncoder(d_model, sigma=sigma)
        else:
            self.pos_encoder = LinearPositionEncoder(d_model)

        # Ablation (c): type embedding
        self.use_type_embed = use_type_embed
        if use_type_embed:
            self.type_embed = nn.Embedding(num_types, d_model)

        print(f"use_custom_encoder: {use_custom_encoder}")

        if use_custom_encoder:
            encoder_layer = CustomTransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                batch_first=True,
                dim_feedforward=d_model * 4,
                dropout=dropout,
            )
            self.transformer = CustomTransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                batch_first=True,
                dim_feedforward=d_model * 4,
                dropout=dropout,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_mlp = self._build_mlp(d_model, window, output_mlp_layers)

        self.window = window
        self.nhead = nhead
        self.use_custom_encoder = use_custom_encoder

        # 모델 하이퍼파라미터 저장 (save/load에 필요)
        self.model_config = {
            "window": window,
            "d_model": d_model,
            "num_types": num_types,
            "num_layers": num_layers,
            "nhead": nhead,
            "sigma": sigma,
            "value_mlp_layers": value_mlp_layers,
            "output_mlp_layers": output_mlp_layers,
            "dropout": dropout,
            "use_custom_encoder": use_custom_encoder,
            "use_gff": use_gff,
            "use_type_embed": use_type_embed,
        }

    def _build_mlp(self, input_dim: int, output_dim: int, num_layers: int) -> nn.Module:
        """
        Build MLP with specified number of layers.

        Parameters
        ----------
        input_dim : int
            Input dimension
        output_dim : int
            Output dimension
        num_layers : int
            Number of layers (minimum 1)

        Returns
        -------
        nn.Module
            MLP module

        Examples
        --------
        >>> mlp = _build_mlp(128, 256, 1)  # Single linear layer
        >>> mlp = _build_mlp(128, 256, 2)  # Linear -> ReLU -> Linear
        >>> mlp = _build_mlp(128, 256, 3)  # Linear -> ReLU -> Linear -> ReLU -> Linear
        """
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")

        if num_layers == 1:
            return nn.Linear(input_dim, output_dim)

        layers = []
        hidden_dim = input_dim if input_dim == output_dim else max(input_dim, output_dim)

        # First layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())

        # Middle layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # Last layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        return nn.Sequential(*layers)

    def forward(self, batch):
        """Run a forward pass and predict values at the query positions.

        Parameters
        ----------
        batch : dict
            Dictionary containing ``input_values`` ``(B, N_s, T)``,
            ``input_positions`` ``(B, N_s, 3)``, ``input_types`` ``(B, N_s)``,
            ``query_positions`` ``(B, N_q, 3)``, ``query_types`` ``(B, N_q)``,
            ``input_mask`` ``(B, N_s)`` and ``query_mask`` ``(B, N_q)``.

        Returns
        -------
        dict
            Dictionary with keys ``query_values``, ``all_tokens``,
            ``mask_seq``, ``attn_mask`` and ``attn_weights``.
        """
        # Shapes:
        # input_values: [B, N_s, T], query_values: [B, N_q, T]
        # positions: [B, N, 3], types: [B, N]

        input_values = batch["input_values"]
        input_positions = batch["input_positions"]
        input_types = batch["input_types"]
        # query_values = batch['query_values']
        query_positions = batch["query_positions"]
        query_types = batch["query_types"]
        input_mask = batch["input_mask"]
        query_mask = batch["query_mask"]

        _B, N_s, _T = input_values.shape
        # N_q = query_values.shape[1]
        # N_q = query_mask.sum(dim=1)

        # Step 1: Embed values
        input_val_emb = self.value_mlp(input_values)  # [B, N_s, d_model]
        # query_val_emb = self.value_mlp(query_values)  # [B, N_q, d_model]

        # Step 2: Positional encoding
        input_pos_emb = self.pos_encoder(input_positions)  # [B, N_s, d_model]
        query_pos_emb = self.pos_encoder(query_positions)  # [B, N_q, d_model]

        # Step 3: Type embedding (skipped in ablation variant c)
        if self.use_type_embed:
            input_type_emb = self.type_embed(input_types)  # [B, N_s, d_model]
            query_type_emb = self.type_embed(query_types)  # [B, N_q, d_model]

            # Step 4: Combine embeddings
            input_tokens = input_pos_emb + input_type_emb + input_val_emb  # [B, N_s, d_model]
            query_tokens = query_pos_emb + query_type_emb  # [B, N_q, d_model]
        else:
            input_tokens = input_pos_emb + input_val_emb  # [B, N_s, d_model]
            query_tokens = query_pos_emb  # [B, N_q, d_model]

        all_tokens = torch.cat([input_tokens, query_tokens], dim=1)  # [B, N_s + N_q, d_model]

        # Causal mask 예시.
        # tensor([[0., -inf, -inf, -inf, -inf],
        #         [0.,   0., -inf, -inf, -inf],
        #         [0.,   0.,   0., -inf, -inf],
        #         [0.,   0.,   0.,   0., -inf],
        #         [0.,   0.,   0.,   0.,   0.]])
        # 행이 인풋 토큰, 열이 참조 토큰임.

        mask_seq = torch.cat([input_mask, 2 * query_mask], dim=1)
        attn_mask = build_attention_mask_vectorized(mask_seq)
        attn_mask_ = attn_mask

        attn_mask = expand_attn_mask_for_heads(attn_mask, self.nhead)

        if self.use_custom_encoder:
            all_tokens, attn_weights = self.transformer(
                all_tokens, mask=attn_mask
            )  # [B, N_total, d_model]
        else:
            all_tokens = self.transformer(all_tokens, mask=attn_mask)  # [B, N_total, d_model]
            attn_weights = None

        query_output = all_tokens[:, N_s:, :]  # [B, N_q, d_model]
        predicted_query_values = self.output_mlp(query_output)  # [B, N_q, T]

        predicted_query_values[query_mask == 0] = 0

        return {
            "query_values": predicted_query_values,
            "all_tokens": all_tokens,
            "mask_seq": mask_seq,
            "attn_mask": attn_mask_,
            "attn_weights": attn_weights,
        }

    def save_model(self, filepath: str, **kwargs) -> None:
        """
        모델을 파일로 저장합니다.

        Parameters
        ----------
        filepath : str
            저장할 파일 경로
        **kwargs : dict
            추가로 저장할 메타데이터 (예: epoch, optimizer_state_dict, losses 등)

        Examples
        --------
        >>> model = CEiT(window=48, d_model=256)
        >>> model.save_model("model.pth", epoch=10, val_loss=0.001)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            "model_state_dict": self.state_dict(),
            "model_config": self.model_config,
            "model_class": self.__class__.__name__,
            **kwargs,  # 추가 메타데이터 (epoch, optimizer_state_dict, losses 등)
        }

        torch.save(save_dict, filepath)

    @classmethod
    def load_model(
        cls, filepath: str, device: str | None = None, use_custom_encoder: bool | None = None
    ) -> tuple:
        """
        저장된 모델을 불러옵니다.

        Parameters
        ----------
        filepath : str
            불러올 파일 경로
        device : str, optional
            모델을 로드할 디바이스 ('cuda', 'cpu' 등)

        Returns
        -------
        tuple
            (model, metadata) - 불러온 모델과 메타데이터

        Examples
        --------
        >>> model, metadata = CEiT.load_model("model.pth")
        >>> print(f"모델이 {metadata.get('epoch', 'N/A')} 에포크에서 저장됨")
        >>> print(f"검증 손실: {metadata.get('val_loss', 'N/A')}")
        """
        if device is None:
            device = "cpu"  # 기본적으로 CPU로 로드

        # CPU로 먼저 로드
        checkpoint = torch.load(filepath, map_location="cpu")

        # 모델 설정 확인
        if "model_config" not in checkpoint:
            raise ValueError("저장된 파일에 모델 설정 정보가 없습니다.")

        config = checkpoint["model_config"]
        print(f"config: {config}")

        if "use_custom_encoder" not in config:
            config["use_custom_encoder"] = False

        if use_custom_encoder is not None:
            config["use_custom_encoder"] = use_custom_encoder

        # 모델 인스턴스 생성
        model = cls(**config)

        # state_dict 로드
        model.load_state_dict(checkpoint["model_state_dict"])

        # 지정된 디바이스로 이동
        model = model.cuda() if device == "cuda" and torch.cuda.is_available() else model.cpu()

        # 메타데이터 추출 (model_state_dict와 model_config 제외)
        metadata = {
            k: v for k, v in checkpoint.items() if k not in ["model_state_dict", "model_config"]
        }

        return model, metadata

    def get_model_info(self) -> dict[str, Any]:
        """
        모델 정보를 반환합니다.

        Returns
        -------
        Dict[str, Any]
            모델 설정 및 상태 정보

        Examples
        --------
        >>> model = CEiT(window=48, d_model=256)
        >>> info = model.get_model_info()
        >>> print(f"총 파라미터 수: {info['total_params']:,}")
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
