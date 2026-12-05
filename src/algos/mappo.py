import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.comm.comm_modules import NoComm, BroadcastComm, AttentionComm


class SharedActor(nn.Module):
    """Parameter-shared decentralized actor supporting MLP or GRU memory + pluggable comm."""

    def __init__(
        self,
        obs_dim: int,
        n_agents: int,
        act_dim: int,
        comm_type: str = "attention",
        encoder_type: str = "mlp",
        hid_dim: int = 32,
        state_dim: int | None = None,
        gate_tau: float = 0.0,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.comm_type = comm_type
        self.encoder_type = encoder_type
        self.hid_dim = hid_dim
        self.state_dim = state_dim if state_dim is not None else obs_dim * n_agents

        in_dim = obs_dim + n_agents
        if encoder_type == "mlp":
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hid_dim),
                nn.Tanh(),
                nn.Linear(hid_dim, hid_dim),
                nn.Tanh(),
            )
            self.gru = None
        elif encoder_type == "gru":
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hid_dim),
                nn.Tanh(),
            )
            self.gru = nn.GRU(hid_dim, hid_dim, batch_first=True)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        if comm_type == "no_comm":
            self.comm = NoComm(hid_dim)
        elif comm_type == "broadcast":
            self.comm = BroadcastComm(hid_dim)
        elif comm_type in ("attention", "belief_attention"):
            self.comm = AttentionComm(hid_dim, gate_tau=gate_tau)
        else:
            raise ValueError(f"Unknown comm_type: {comm_type}")

        self.policy_head = nn.Linear(hid_dim * 2, act_dim)
        self.belief_head = (
            nn.Linear(hid_dim * 2, self.state_dim)
            if comm_type == "belief_attention"
            else None
        )

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros(1, batch_size * self.n_agents, self.hid_dim, device=device)

    def encode_and_comm(
        self,
        obs: torch.Tensor,
        h_gru: torch.Tensor | None = None,
    ):
        """
        Supports two input shapes:
          - Step mode:     obs (B, N, obs_dim), h_gru (1, B*N, D)
          - Sequence mode: obs (E, T, N, obs_dim), h_gru None (initializes zeros at t=0)
        """
        if obs.dim() == 3:
            B, N, _ = obs.shape
            ids = torch.eye(N, device=obs.device).unsqueeze(0).expand(B, N, N)
            x = self.encoder(torch.cat([obs, ids], dim=-1))  # (B, N, D)

            if self.encoder_type == "gru":
                if h_gru is None:
                    h_gru = self.init_hidden(B, obs.device)
                x_seq = x.reshape(B * N, 1, self.hid_dim)
                out_seq, next_h_gru = self.gru(x_seq, h_gru)
                h = out_seq.reshape(B, N, self.hid_dim)
            else:
                next_h_gru = None
                h = x

            c, comm_metrics = self.comm(h)
            post_comm = torch.cat([h, c], dim=-1)
            return post_comm, next_h_gru, comm_metrics

        elif obs.dim() == 4:
            E, T, N, _ = obs.shape
            ids = torch.eye(N, device=obs.device).view(1, 1, N, N).expand(E, T, N, N)
            x = self.encoder(torch.cat([obs, ids], dim=-1))  # (E, T, N, D)

            if self.encoder_type == "gru":
                x_seq = x.permute(0, 2, 1, 3).reshape(E * N, T, self.hid_dim)
                out_seq, next_h_gru = self.gru(x_seq)
                h = out_seq.reshape(E, N, T, self.hid_dim).permute(0, 2, 1, 3)
            else:
                next_h_gru = None
                h = x

            h_flat = h.reshape(E * T, N, self.hid_dim)
            c_flat, comm_metrics = self.comm(h_flat)
            post_comm_flat = torch.cat([h_flat, c_flat], dim=-1)
            return post_comm_flat.reshape(E, T, N, self.hid_dim * 2), next_h_gru, comm_metrics

        else:
            raise ValueError(f"Expected 3D or 4D obs tensor, got {obs.shape}")

    def forward(self, obs: torch.Tensor, h_gru: torch.Tensor | None = None):
        post_comm, next_h_gru, comm_metrics = self.encode_and_comm(obs, h_gru)
        logits = self.policy_head(post_comm)
        return logits, next_h_gru, comm_metrics

    def predict_belief(self, obs: torch.Tensor) -> torch.Tensor:
        if self.belief_head is None:
            raise RuntimeError("predict_belief called on actor without belief_head.")
        post_comm, _, _ = self.encode_and_comm(obs)
        return self.belief_head(post_comm)


class CentralizedCritic(nn.Module):
    def __init__(self, state_dim: int, hid_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hid_dim),
            nn.Tanh(),
            nn.Linear(hid_dim, hid_dim),
            nn.Tanh(),
            nn.Linear(hid_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class MAPPOTrainer:
    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_agents: int,
        act_dim: int,
        comm_type: str = "attention",
        encoder_type: str = "mlp",
        lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        belief_coef: float = 0.5,
        gate_tau: float = 0.0,
        ppo_epochs: int = 4,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.belief_coef = belief_coef
        self.ppo_epochs = ppo_epochs

        self.actor = SharedActor(
            obs_dim=obs_dim,
            n_agents=n_agents,
            act_dim=act_dim,
            comm_type=comm_type,
            encoder_type=encoder_type,
            state_dim=state_dim,
            gate_tau=gate_tau,
        )
        self.critic = CentralizedCritic(state_dim=state_dim)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr,
        )

    def compute_gae(self, rewards: list[float], values: list[float], last_value: float = 0.0):
        T = len(rewards)
        advs = torch.zeros(T, dtype=torch.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_val - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advs[t] = gae
        rets = advs + torch.tensor(values, dtype=torch.float32)
        return rets, advs

    def update(
        self,
        obs_seq: torch.Tensor,       # (E, T, N, obs_dim)
        state_seq: torch.Tensor,     # (E, T, state_dim)
        act_seq: torch.Tensor,       # (E, T, N)
        old_logp_seq: torch.Tensor,  # (E, T, N)
        returns_seq: torch.Tensor,   # (E, T)
        advantages_seq: torch.Tensor,# (E, T)
    ) -> dict[str, float]:
        advantages_seq = (advantages_seq - advantages_seq.mean()) / (advantages_seq.std() + 1e-8)

        actor_loss_val = 0.0
        critic_loss_val = 0.0
        belief_loss_val = 0.0
        last_comm_metrics = {"attn_entropy": 0.0, "msg_load": 0.0}

        for _ in range(self.ppo_epochs):
            logits, _, comm_metrics = self.actor(obs_seq)  # (E, T, N, act_dim)
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(act_seq)
            entropy = dist.entropy().mean()

            ratio = torch.exp((new_logp - old_logp_seq).sum(dim=-1))  # (E, T)
            surr1 = ratio * advantages_seq
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages_seq
            actor_loss = -torch.min(surr1, surr2).mean() - self.ent_coef * entropy

            values = self.critic(state_seq)  # (E, T)
            critic_loss = F.mse_loss(values, returns_seq)

            belief_loss = torch.tensor(0.0, device=obs_seq.device)
            if self.actor.belief_head is not None:
                pred_state = self.actor.predict_belief(obs_seq)  # (E, T, N, state_dim)
                target_state = state_seq.unsqueeze(2).expand_as(pred_state)
                belief_loss = F.mse_loss(pred_state, target_state)

            loss = actor_loss + self.vf_coef * critic_loss + self.belief_coef * belief_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                max_norm=0.5,
            )
            self.optimizer.step()

            actor_loss_val = float(actor_loss.item())
            critic_loss_val = float(critic_loss.item())
            belief_loss_val = float(belief_loss.item())
            last_comm_metrics = comm_metrics

        return {
            "actor_loss": actor_loss_val,
            "critic_loss": critic_loss_val,
            "belief_loss": belief_loss_val,
            "attn_entropy": last_comm_metrics["attn_entropy"],
            "msg_load": last_comm_metrics["msg_load"],
        }
