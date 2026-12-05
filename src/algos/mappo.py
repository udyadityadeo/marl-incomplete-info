import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.comm.comm_modules import NoComm, BroadcastComm, AttentionComm


class SharedActor(nn.Module):
    """Parameter-shared decentralized actor with pluggable communication and optional CTDE belief head."""

    def __init__(
        self,
        obs_dim: int,
        n_agents: int,
        act_dim: int,
        comm_type: str = "attention",
        hid_dim: int = 32,
        state_dim: int | None = None,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.comm_type = comm_type
        self.hid_dim = hid_dim
        self.state_dim = state_dim if state_dim is not None else obs_dim * n_agents

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim + n_agents, hid_dim),
            nn.Tanh(),
            nn.Linear(hid_dim, hid_dim),
            nn.Tanh(),
        )

        if comm_type == "no_comm":
            self.comm = NoComm(hid_dim)
        elif comm_type == "broadcast":
            self.comm = BroadcastComm(hid_dim)
        elif comm_type in ("attention", "belief_attention"):
            self.comm = AttentionComm(hid_dim)
        else:
            raise ValueError(f"Unknown comm_type: {comm_type}")

        self.policy_head = nn.Linear(hid_dim * 2, act_dim)

        # Auxiliary centralized state-decoder head (discarded at decentralized test time)
        self.belief_head = (
            nn.Linear(hid_dim * 2, self.state_dim)
            if comm_type == "belief_attention"
            else None
        )

    def encode_and_comm(self, obs: torch.Tensor):
        """
        Args:
            obs: (B, N, obs_dim)
        Returns:
            post_comm: (B, N, 2 * hid_dim)
            comm_metrics: dict
        """
        B, N, _ = obs.shape
        ids = torch.eye(N, device=obs.device).unsqueeze(0).expand(B, N, N)
        h = self.encoder(torch.cat([obs, ids], dim=-1))
        c, comm_metrics = self.comm(h)
        post_comm = torch.cat([h, c], dim=-1)
        return post_comm, comm_metrics

    def forward(self, obs: torch.Tensor):
        post_comm, comm_metrics = self.encode_and_comm(obs)
        logits = self.policy_head(post_comm)
        return logits, comm_metrics

    def predict_belief(self, obs: torch.Tensor) -> torch.Tensor:
        """Predicts global state s_t from post-communication embedding [h_t^i || c_t^i]."""
        if self.belief_head is None:
            raise RuntimeError("predict_belief called on actor without belief_head.")
        post_comm, _ = self.encode_and_comm(obs)
        return self.belief_head(post_comm)


class CentralizedCritic(nn.Module):
    """Centralized value function V_phi(s_t) conditioned on global state during training."""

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
    """Multi-Agent PPO trainer with GAE and optional auxiliary belief-grounding loss."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_agents: int,
        act_dim: int,
        comm_type: str = "attention",
        lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        belief_coef: float = 0.5,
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
            state_dim=state_dim,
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
        obs_batch: torch.Tensor,       # (M, N, obs_dim)
        state_batch: torch.Tensor,     # (M, state_dim)
        act_batch: torch.Tensor,       # (M, N)
        old_logp_batch: torch.Tensor,  # (M, N)
        returns: torch.Tensor,         # (M,)
        advantages: torch.Tensor,      # (M,)
    ) -> dict[str, float]:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_loss_val = 0.0
        critic_loss_val = 0.0
        belief_loss_val = 0.0
        last_comm_metrics = {"attn_entropy": 0.0, "msg_load": 0.0}

        for _ in range(self.ppo_epochs):
            logits, comm_metrics = self.actor(obs_batch)
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(act_batch)
            entropy = dist.entropy().mean()

            # Joint team policy ratio across agents (sum of log-probs)
            ratio = torch.exp((new_logp - old_logp_batch).sum(dim=-1))
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            actor_loss = -torch.min(surr1, surr2).mean() - self.ent_coef * entropy

            values = self.critic(state_batch)
            critic_loss = F.mse_loss(values, returns)

            belief_loss = torch.tensor(0.0, device=obs_batch.device)
            if self.actor.belief_head is not None:
                pred_state = self.actor.predict_belief(obs_batch)  # (M, N, state_dim)
                target_state = state_batch.unsqueeze(1).expand_as(pred_state)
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
