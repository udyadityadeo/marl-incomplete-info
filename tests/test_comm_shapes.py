import torch
from src.comm.comm_modules import NoComm, BroadcastComm, AttentionComm


def test_comm_modules_shapes_and_scaling():
    for n_agents in (3, 5):  # Verifies team-size N invariance
        h = torch.randn(4, n_agents, 16)  # (Batch=4, N agents, Hid=16)

        for comm in (NoComm(16), BroadcastComm(16), AttentionComm(16)):
            c, metrics = comm(h)
            assert c.shape == (4, n_agents, 16)

            if metrics["attn_weights"] is not None:
                alpha = metrics["attn_weights"]
                assert alpha.shape == (4, n_agents, n_agents)
                # Diagonal must be 0 (no self-attention)
                diag = torch.diagonal(alpha, dim1=-2, dim2=-1)
                assert torch.allclose(diag, torch.zeros_like(diag), atol=1e-6)
                # Rows must sum to 1
                assert torch.allclose(alpha.sum(dim=-1), torch.ones(4, n_agents), atol=1e-5)
