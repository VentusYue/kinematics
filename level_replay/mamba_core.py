"""
Minimal Mamba-style selective SSM recurrent core (pure PyTorch).

This module is designed to act like a recurrent "cell" in PPO/RL^2 code:
  - step(x_t, h_t) -> (y_t, h_{t+1})
  - state is stored flattened in RolloutStorage as recurrent_hidden_states

State layout (flattened), per layer:
  - SSM state:     (B, D, N)  -> D*N scalars
  - Conv cache:    (B, D, K-1)-> D*(K-1) scalars
Total per-layer state size: D*(N + K - 1)
Total state size: n_layers * D*(N + K - 1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MambaConfig:
    d_model: int
    d_state: int = 4  # per-channel SSM state size
    d_conv: int = 4  # depthwise conv kernel size
    n_layers: int = 1  # stacked blocks
    dt_min: float = 1e-3
    dt_max: float = 1e-1


class _SelectiveSSMCell(nn.Module):
    """
    Mamba-style selective SSM cell (single layer) with:
      - in_proj -> split (u, z)
      - depthwise conv over time (implemented via conv cache state)
      - selective SSM parameters dt, B, C from conv_out
      - diagonal A (learned), skip D
      - gate with sigmoid(z)
      - out_proj
    """

    def __init__(self, cfg: MambaConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        N = cfg.d_state
        K = cfg.d_conv

        self.in_proj = nn.Linear(D, 2 * D)
        self.out_proj = nn.Linear(D, D)

        # depthwise conv weights: (D, K)
        self.conv_weight = nn.Parameter(torch.empty(D, K))
        self.conv_bias = nn.Parameter(torch.zeros(D))
        nn.init.xavier_uniform_(self.conv_weight)

        # selective params
        self.dt_proj = nn.Linear(D, D)
        self.B_proj = nn.Linear(D, D * N)
        self.C_proj = nn.Linear(D, D * N)

        # A is negative exp for stability (diagonal in state dim)
        self.A_log = nn.Parameter(torch.randn(D, N) * 0.1)
        self.D_skip = nn.Parameter(torch.ones(D))

    @property
    def per_layer_state_size(self) -> int:
        D, N, K = self.cfg.d_model, self.cfg.d_state, self.cfg.d_conv
        return D * N + D * max(0, K - 1)

    def _unpack_state(self, state_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        state_flat: (B, D*N + D*(K-1))
        returns:
          ssm_state: (B, D, N)
          conv_cache: (B, D, K-1)  (K==1 -> (B,D,0))
        """
        B = state_flat.size(0)
        D, N, K = self.cfg.d_model, self.cfg.d_state, self.cfg.d_conv
        ssm_sz = D * N
        ssm_state = state_flat[:, :ssm_sz].view(B, D, N)
        conv_cache = state_flat[:, ssm_sz:].view(B, D, max(0, K - 1))
        return ssm_state, conv_cache

    def _pack_state(self, ssm_state: torch.Tensor, conv_cache: torch.Tensor) -> torch.Tensor:
        B = ssm_state.size(0)
        return torch.cat([ssm_state.reshape(B, -1), conv_cache.reshape(B, -1)], dim=-1)

    def step(self, x: torch.Tensor, state_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, D)
        state_flat: (B, state_size)
        returns:
          y: (B, D)
          new_state_flat: (B, state_size)
        """
        D, N, K = self.cfg.d_model, self.cfg.d_state, self.cfg.d_conv
        ssm_state, conv_cache = self._unpack_state(state_flat)

        # in_proj -> u, z
        u, z = self.in_proj(x).chunk(2, dim=-1)  # (B,D), (B,D)

        # depthwise conv via cache
        if K <= 1:
            conv_out = u * self.conv_weight[:, 0] + self.conv_bias  # (B,D)
            new_conv_cache = conv_cache  # empty
        else:
            # buffer = [u_t, u_{t-1}, ..., u_{t-(K-1)}]
            buf = torch.cat([u.unsqueeze(-1), conv_cache], dim=-1)  # (B,D,K)
            conv_out = (buf * self.conv_weight.unsqueeze(0)).sum(dim=-1) + self.conv_bias  # (B,D)
            new_conv_cache = buf[:, :, :-1]  # keep newest K-1

        # selective dt, B, C from conv_out
        dt = F.softplus(self.dt_proj(conv_out))
        dt = dt.clamp(min=float(self.cfg.dt_min), max=float(self.cfg.dt_max))  # (B,D)

        B_t = self.B_proj(conv_out).view(-1, D, N)  # (B,D,N)
        C_t = self.C_proj(conv_out).view(-1, D, N)  # (B,D,N)

        # A: (D,N), negative
        A = -torch.exp(self.A_log)  # (D,N)
        # broadcast to (B,D,N)
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))  # (B,D,N) in (0,1]

        # SSM update
        ssm_state = ssm_state * dA + (dt.unsqueeze(-1) * B_t) * conv_out.unsqueeze(-1)

        # output projection from state
        y = (ssm_state * C_t).sum(dim=-1) + self.D_skip * conv_out  # (B,D)
        y = y * torch.sigmoid(z)  # gated

        y = self.out_proj(y)  # (B,D)

        new_state = self._pack_state(ssm_state, new_conv_cache)
        return y, new_state


class _MambaBlock(nn.Module):
    """Pre-norm + selective SSM cell + residual."""

    def __init__(self, cfg: MambaConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d_model)
        self.cell = _SelectiveSSMCell(cfg)

    @property
    def per_layer_state_size(self) -> int:
        return self.cell.per_layer_state_size

    def step(self, x: torch.Tensor, state_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_n = self.norm(x)
        y, new_state = self.cell.step(x_n, state_flat)
        x_out = x + y
        return x_out, new_state


class MambaStack(nn.Module):
    """Stack of MambaBlocks. Exposes state_size and step(x, state_flat)."""

    def __init__(self, cfg: MambaConfig):
        super().__init__()
        assert cfg.n_layers >= 1
        self.cfg = cfg
        self.blocks = nn.ModuleList([_MambaBlock(cfg) for _ in range(cfg.n_layers)])

        self._per_layer_state = self.blocks[0].per_layer_state_size
        self._state_size = cfg.n_layers * self._per_layer_state

    @property
    def state_size(self) -> int:
        return self._state_size

    @property
    def per_layer_state_size(self) -> int:
        return self._per_layer_state

    def init_state(self, batch_size: int, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros(batch_size, self.state_size, device=device, dtype=dtype)

    def step(self, x: torch.Tensor, state_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, D)
        state_flat: (B, state_size)
        returns x_out, new_state_flat
        """
        B = x.size(0)
        new_states = []
        offset = 0
        x_out = x

        for blk in self.blocks:
            sz = blk.per_layer_state_size
            s = state_flat[:, offset : offset + sz]
            x_out, s_new = blk.step(x_out, s)
            new_states.append(s_new)
            offset += sz

        new_state = torch.cat(new_states, dim=-1).view(B, -1)
        return x_out, new_state
