import math
import torch
import torch.nn as nn


class NoComm(nn.Module):
    def __init__(self, hid_dim: int):
        super().__init__()
        self.hid_dim = hid_dim

    def forward(self, h: torch.Tensor):
        c = torch.zeros_like(h)
        return c, {"attn_entropy": 0.0, "msg_load": 0.0, "attn_weights": None}


class BroadcastComm(nn.Module):
    def __init__(self, hid_dim: int):
        super().__init__()
        self.proj = nn.Linear(hid_dim, hid_dim)

    def forward(self, h: torch.Tensor):
        # h: (B, N, D)
        B, N, D = h.shape
        msgs = torch.tanh(self.proj(h))
        mask = (~torch.eye(N, dtype=torch.bool, device=h.device)).float().unsqueeze(0)  # (1, N, N)
        weights = (mask / max(N - 1, 1)).expand(B, N, N)
        c = torch.bmm(weights, msgs)
        ent = math.log(max(N - 1, 1))
        return c, {"attn_entropy": float(ent), "msg_load": 1.0, "attn_weights": weights}


class AttentionComm(nn.Module):
    """TarMAC-style Key-Query-Value attention with optional bandwidth gating threshold tau."""

    def __init__(self, hid_dim: int, gate_tau: float = 0.0):
        super().__init__()
        self.hid_dim = hid_dim
        self.gate_tau = gate_tau
        self.w_q = nn.Linear(hid_dim, hid_dim, bias=False)
        self.w_k = nn.Linear(hid_dim, hid_dim, bias=False)
        self.w_v = nn.Linear(hid_dim, hid_dim, bias=False)

    def forward(self, h: torch.Tensor):
        # h: (B, N, D)
        B, N, D = h.shape
        q = self.w_q(h)
        k = self.w_k(h)
        v = torch.tanh(self.w_v(h))

        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(D)  # (B, N, N)
        diag_mask = torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        scores = scores.masked_fill(diag_mask, -1e9)

        alpha = torch.softmax(scores, dim=-1)
        alpha = alpha.masked_fill(diag_mask, 0.0)

        # Entropy of pre-gated attention distribution
        eps = 1e-8
        ent = -(alpha * torch.log(alpha + eps)).sum(dim=-1).mean().item()

        # Threshold gating: drop links with weight <= gate_tau (if all <= tau, context -> 0)
        if self.gate_tau > 0.0:
            active_mask = (alpha > self.gate_tau) & (~diag_mask)
            alpha_routed = alpha * active_mask.float()
            msg_load = active_mask.float().sum(dim=-1).mean().item() / max(N - 1, 1)
        else:
            alpha_routed = alpha
            msg_load = 1.0

        c = torch.bmm(alpha_routed, v)
        return c, {"attn_entropy": float(ent), "msg_load": float(msg_load), "attn_weights": alpha}
