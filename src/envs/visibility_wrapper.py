import numpy as np

class MPEVisibilityWrapper:
    """ Enforces local sensor radius masking on MPE SimpleSpread and
     saves unmasked global state s_t in `infos` for CTDE """

    def __init__(self, env, vis_radius: float = 0.8):
        self.env = env
        self.vis_radius = vis_radius
        self.agents = env.possible_agents

    def _mask_obs(self, raw_obs: dict):
        """ Save true unmasked global state s_t (N*18 floats) """
        global_state = np.concatenate([raw_obs[a] for a in self.agents], axis=0)

        masked_obs = {}

        rel_end = 4 + 2 * (2 * len(self.agents) - 1)

        for agent in self.agents:
            vec = raw_obs[agent].copy()
            for start in range(4, rel_end, 2):
                dx, dy  = vec[start], vec[start+1]
                if np.hypot(dx, dy) > self.vis_radius:
                    vec[start: start + 2] = 0.0
            masked_obs[agent] = vec
        return masked_obs, global_state

    def reset(self, seed = None):
        raw_obs, infos = self.env.reset(seed=seed)
        masked_obs, global_state = self._mask_obs(raw_obs)
        for a in self.agents:
            infos[a]["global_state"] = global_state
        return masked_obs, infos

    def step(self, actions: dict):
        raw_obs, rewards, terms, truncs, infos = self.env.step(actions)
        masked_obs, global_state = self._mask_obs(raw_obs)
        for a in self.agents:
            infos[a]["global_state"] = global_state
        return masked_obs, rewards, terms, truncs, infos

