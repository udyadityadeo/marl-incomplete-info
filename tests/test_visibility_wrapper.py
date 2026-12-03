from wandb import agents

import numpy as np
from mpe2.simple_spread import simple_spread
from src.envs.visibility_wrapper import MPEVisibilityWrapper

def test_blind_masking_and_global_state():
    base_env = simple_spread.parallel_env(N=3, max_cycles=15, continuous_actions = False)
    env = MPEVisibilityWrapper(base_env, vis_radius=0.0)

    obs, infos = env.reset(seed=42)
    for _ in range(10):
        """All relative 4:14 entries must be masked out"""
        for agent in env.agents:
            assert np.all(obs[agent][4:14] == 0.0), f"{agent} leaked out of range coordinates!"

        """Centralised global state must still retain all 54 floats"""
        g_state = infos["agent_0"]["global_state"]
        assert g_state.shape == (54,)
        assert np.any(g_state != 0.0)

        actions = {a: base_env.action_space(a).sample() for a in env.agents}
        obs, _, _, _, infos = env.step(actions)

    base_env.close()

def test_full_visibility_preserves_observations():
    base_env = simple_spread.parallel_env(N=3, max_cycles=15, continuous_actions=False)
    env = MPEVisibilityWrapper(base_env, vis_radius=100.0)  # Infinite visibility

    obs, _ = env.reset(seed=42)
    for agent in env.agents:
        """ With vis_radius=100, relative entity coordinates should not all be zero """
        assert np.any(obs[agent][4:14] != 0.0)

    base_env.close()





