import itertools
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algos.mappo import SharedActor, CentralizedCritic

ACTIONS_T = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.long)


class ExactAlignedGrid4x4:
    """
    100% identical MDP & cost structure to src/dp/exact_voi.py:
      - 4x4 grid, N=2 agents, horizon H=6, r_vis=1 (L_inf norm)
      - Landmarks at (0,0) and (3,3)
      - Bipartite stage cost g(p1, p2) summed over k = 0, 1, ..., H (7 stages total)
    """
    def __init__(self, B: int, grid_size: int = 4, horizon: int = 6, r_vis: int = 1):
        self.B = B
        self.G = grid_size
        self.H = horizon
        self.r_vis = r_vis
        self.obs_dim = 6
        self.state_dim = 4
        self.act_dim = 5

    def _stage_cost(self) -> torch.Tensor:
        p0, p1 = self.pos[:, 0], self.pos[:, 1]
        g = self.G - 1
        d_assign1 = (p0[:, 0] + p0[:, 1]) + ((g - p1[:, 0]) + (g - p1[:, 1]))
        d_assign2 = ((g - p0[:, 0]) + (g - p0[:, 1])) + (p1[:, 0] + p1[:, 1])
        return torch.minimum(d_assign1, d_assign2).float()

    def reset(self, rng: np.random.Generator | None = None, init_pos: torch.Tensor | None = None):
        self.t = 0
        if init_pos is not None:
            self.pos = init_pos.clone()
        else:
            idx = rng.integers(0, self.G * self.G, size=(self.B, 2))
            self.pos = torch.stack([torch.tensor(idx // self.G), torch.tensor(idx % self.G)], dim=-1)
        return self._obs(), self._state(), self._stage_cost()

    def _state(self) -> torch.Tensor:
        return self.pos.reshape(self.B, 4).float() / float(self.G - 1)

    def _obs(self) -> torch.Tensor:
        norm = float(self.G - 1)
        p0, p1 = self.pos[:, 0], self.pos[:, 1]
        vis = (torch.amax(torch.abs(p0 - p1), dim=-1) <= self.r_vis).float()
        t_col = torch.full((self.B, 1), self.t / float(self.H))
        d01 = ((p1 - p0).float() / norm) * vis.unsqueeze(-1)
        d10 = ((p0 - p1).float() / norm) * vis.unsqueeze(-1)
        obs0 = torch.cat([p0.float() / norm, d01, vis.unsqueeze(-1), t_col], dim=-1)
        obs1 = torch.cat([p1.float() / norm, d10, vis.unsqueeze(-1), t_col], dim=-1)
        return torch.stack([obs0, obs1], dim=1)

    def step(self, acts: torch.Tensor):
        self.pos = torch.clamp(self.pos + ACTIONS_T[acts], 0, self.G - 1)
        self.t += 1
        return self._obs(), self._state(), self._stage_cost()


def train_and_eval_grid(comm: str, seed: int, updates: int = 500, B: int = 64) -> float:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = ExactAlignedGrid4x4(B=B)

    actor = SharedActor(obs_dim=6, act_dim=5, n_agents=2, hid_dim=32, comm_type=comm, encoder_type="mlp")
    critic = CentralizedCritic(state_dim=4, hid_dim=64)
    belief_head = nn.Linear(64, 4) if comm == "belief_attention" else None

    params = list(actor.parameters()) + list(critic.parameters()) + (list(belief_head.parameters()) if belief_head else [])
    opt = torch.optim.Adam(params, lr=3e-3)

    for _ in range(updates):
        obs, st, c0 = env.reset(rng)
        obs_l, st_l, act_l, logp_l, rew_l, val_l = [], [], [], [], [], []
        for step_idx in range(env.H):
            with torch.no_grad():
                logits, _, _ = actor(obs)
                dist = torch.distributions.Categorical(logits=logits)
                acts = dist.sample()
                logp = dist.log_prob(acts)
                val = critic(st).squeeze(-1)
            n_obs, n_st, c_next = env.step(acts)
            # Include c0 on step 0 so sum of rewards == -sum_{k=0..H} stage_cost(x_k)
            rew = -(c_next + (c0 if step_idx == 0 else 0.0))
            obs_l.append(obs); st_l.append(st); act_l.append(acts)
            logp_l.append(logp); rew_l.append(rew); val_l.append(val)
            obs, st = n_obs, n_st

        rews = torch.stack(rew_l, dim=1)
        vals = torch.stack(val_l, dim=1)
        rets = torch.flip(torch.cumsum(torch.flip(rews, dims=[1]), dim=1), dims=[1])
        advs = (rets - vals)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        b_obs = torch.stack(obs_l, dim=1).reshape(B * env.H, 2, 6)
        b_st = torch.stack(st_l, dim=1).reshape(B * env.H, 4)
        b_act = torch.stack(act_l, dim=1).reshape(B * env.H, 2)
        b_old_lp = torch.stack(logp_l, dim=1).reshape(B * env.H, 2)
        b_ret = rets.reshape(B * env.H)
        b_adv = advs.reshape(B * env.H, 1)

        for _ in range(4):
            logits, _, info = actor(b_obs)
            dist = torch.distributions.Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(b_act) - b_old_lp)
            p_loss = -torch.min(ratio * b_adv, torch.clamp(ratio, 0.8, 1.2) * b_adv).mean()
            v_loss = F.mse_loss(critic(b_st).squeeze(-1), b_ret)
            loss = p_loss + 0.5 * v_loss - 0.01 * dist.entropy().mean()
            if belief_head is not None and "post_comm_emb" in info:
                loss = loss + 0.5 * F.mse_loss(belief_head(info["post_comm_emb"]), b_st.unsqueeze(1).expand(-1, 2, -1))
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Exact exhaustive evaluation over all 256 joint initial states (matching solve_belief_dp)
    all_states = list(itertools.product(range(4), repeat=4))
    init_pos = torch.tensor(all_states, dtype=torch.long).reshape(256, 2, 2)
    eval_env = ExactAlignedGrid4x4(B=256)
    obs, _, c0 = eval_env.reset(init_pos=init_pos)
    tot_cost = c0.clone()
    with torch.no_grad():
        for _ in range(eval_env.H):
            logits, _, _ = actor(obs)
            obs, _, c_next = eval_env.step(torch.argmax(logits, dim=-1))
            tot_cost += c_next
    return float(tot_cost.mean().item())


if __name__ == "__main__":
    t0 = time.time()
    DP_NOCOMM, DP_1BIT, DP_ORACLE = 13.11, 10.94, 8.27
    print(f"Exact DP Bounds -> NoComm: {DP_NOCOMM:.2f} | 1-Bit Gating: {DP_1BIT:.2f} | Full Oracle: {DP_ORACLE:.2f}\n", flush=True)
    print("| Protocol | Mean Cost J_MARL (5 seeds) | Gap vs. 1-Bit DP (10.94) | Gap vs. Full Oracle (8.27) |", flush=True)
    print("|---|---:|---:|---:|", flush=True)

    for comm in ("no_comm", "broadcast", "attention", "belief_attention"):
        costs = [train_and_eval_grid(comm, s) for s in (42, 43, 44, 45, 46)]
        mean_c, sd_c = np.mean(costs), np.std(costs, ddof=1)
        print(f"| `{comm}` | {mean_c:.2f} ± {sd_c:.2f} | {100.0*(mean_c-DP_1BIT)/DP_1BIT:+.1f}% | {100.0*(mean_c-DP_ORACLE)/DP_ORACLE:+.1f}% |", flush=True)
    print(f"\nFinished in {time.time() - t0:.1f}s", flush=True)
