import torch
import torch.nn as nn

class NoComm(nn.Module):
    """ Baseline1: No communication c_t^i == 0 """

    def __init__(self, hid_dim: int):
        super().__init__()
        self.hid_dim = hid_dim

    def forward(self, h: torch.Tensor):
        c = torch.zeros_like(h)
        metrics = {"attn_weights": None, "attn_entropy": 0.0, "msg_load": 0.0 }
        return c, metrics

class BroadcastComm(nn.Module):
    def __init__(self, hid_dim: int):
        super().__init__()
        self.proj = nn.Linear(hid_dim, hid_dim)

    def forward(self, h: torch.Tensor):
        B, N, D = h.shape
        msgs = torch.tanh(self.proj(h))

        alpha = torch.ones((N, N), device=h.device)
        alpha.fill_diagonal_(0.0)
        alpha = alpha / max(N - 1, 1)
        alpha = alpha.unsqueeze(0).expand(B, N, N)

        c = alpha @ msgs
        entropy = -(alpha.clamp_min(1e-9) * alpha.clamp_min(1e-9).log()).sum(dim=-1).mean().item()
        metrics = {"attn_weights": alpha, "attn_entropy": entropy, "msg_load": 1.0}
        return c, metrics

class AttentionComm(nn.Module):
    def __init__(self, hid_dim: int):
        super().__init__()
        self.W_q = nn.Linear(hid_dim, hid_dim, bias=False)
        self.W_k = nn.Linear(hid_dim, hid_dim, bias=False)
        self.W_v = nn.Linear(hid_dim, hid_dim, bias=False)

    def forward(self, h: torch.Tensor):
        B, N, D = h.shape
        Q, K, V = self.W_q(h), self.W_k(h), self.W_v(h)

        scores = (Q @ K.transpose(-2, -1)) / (D ** 0.5)
        diag_mask = torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        scores = scores.masked_fill(diag_mask, -1e9)

        alpha = torch.softmax(scores, dim=-1)
        c = alpha @ V  # (B, N, D)

        entropy = -(alpha.clamp_min(1e-9) * alpha.clamp_min(1e-9).log()).sum(dim=-1).mean().item()
        metrics = {"attn_weights": alpha, "attn_entropy": entropy, "msg_load": 1.0}
        return c, metrics





