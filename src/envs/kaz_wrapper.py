import numpy as np
from pettingzoo.butterfly import knights_archers_zombies_v11 as kaz


class KAZVisibilityWrapper:
    """
    Wraps PettingZoo Knights-Archers-Zombies v11 (obs_method='vector') with:
      1. Radius-based partial observability: zeros out entity rows 1..M where
         hypot(dx, dy) > vis_radius (leaving Row 0 self-state intact).
      2. Unmasked global_state s_t in infos for CTDE critic and belief probing.
      3. Fixed agent ordering (padding dead agents with 0s so batch shapes stay (N, obs_dim)).
    """

    def __init__(
        self,
        num_archers: int = 2,
        num_knights: int = 2,
        max_zombies: int = 6,
        max_cycles: int = 150,
        vis_radius: float = 0.35,
    ):
        self.env = kaz.parallel_env(
            num_archers=num_archers,
            num_knights=num_knights,
            max_zombies=max_zombies,
            max_cycles=max_cycles,
            obs_method="vector",
        )
        self.vis_radius = vis_radius
        self.possible_agents = list(self.env.possible_agents)
        self.n_agents = len(self.possible_agents)

        self.row_shape = self.env.observation_space(self.possible_agents[0]).shape  # (23, 5)
        self.obs_dim = int(np.prod(self.row_shape))  # 115
        self.state_dim = self.obs_dim * self.n_agents  # 460
        self.act_dim = int(self.env.action_space(self.possible_agents[0]).n)  # 6

    def _process_obs(self, raw_obs: dict):
        full_mats = {
            a: (
                raw_obs[a].astype(np.float32)
                if a in raw_obs
                else np.zeros(self.row_shape, dtype=np.float32)
            )
            for a in self.possible_agents
        }

        global_state = np.concatenate(
            [full_mats[a].reshape(-1) for a in self.possible_agents], axis=0
        )

        # Row 0 is self; Rows 1..22 have (dx, dy) in columns [0, 1]
        masked_obs = {}
        for a in self.possible_agents:
            mat = full_mats[a].copy()
            if a in raw_obs and mat.shape[0] > 1:
                dists = np.hypot(mat[1:, 0], mat[1:, 1])
                occluded = dists > self.vis_radius
                mat[1:][occluded] = 0.0
            masked_obs[a] = mat.reshape(-1)

        return masked_obs, global_state

    def reset(self, seed: int | None = None):
        raw_obs, raw_infos = self.env.reset(seed=seed)
        masked_obs, global_state = self._process_obs(raw_obs)
        infos = {
            a: {
                **raw_infos.get(a, {}),
                "global_state": global_state,
                "alive": float(a in raw_obs),
            }
            for a in self.possible_agents
        }
        return masked_obs, infos

    def step(self, actions: dict):
        active_actions = {a: actions[a] for a in self.env.agents if a in actions}
        raw_obs, raw_rews, raw_terms, raw_truncs, raw_infos = self.env.step(active_actions)

        masked_obs, global_state = self._process_obs(raw_obs)
        rews = {a: float(raw_rews.get(a, 0.0)) for a in self.possible_agents}
        terms = {a: bool(raw_terms.get(a, True)) for a in self.possible_agents}
        truncs = {a: bool(raw_truncs.get(a, False)) for a in self.possible_agents}
        infos = {
            a: {
                **raw_infos.get(a, {}),
                "global_state": global_state,
                "alive": float(a in raw_obs),
            }
            for a in self.possible_agents
        }
        return masked_obs, rews, terms, truncs, infos

    def close(self):
        self.env.close()
