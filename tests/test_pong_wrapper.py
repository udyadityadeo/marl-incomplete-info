import numpy as np

from src.envs.pong_wrapper import CoopPongVisibilityWrapper


def test_pong_masks_local_ball_but_preserves_global_state():
    env = CoopPongVisibilityWrapper(max_cycles=3, vis_radius=0.2)
    try:
        env.reset(seed=42)
        game = env._game
        game.ball.rect.center = (int(game.area.width * 0.8), int(game.area.height * 0.75))
        game.ball.speed = [0, 0]

        observations, _, _, _, infos = env.step({agent: 0 for agent in env.agents})

        assert np.all(observations["paddle_0"][2:5] == 0.0)
        assert np.any(observations["paddle_1"][2:4] != 0.0)
        assert observations["paddle_1"][4] == 1.0
        global_state = infos["paddle_0"]["global_state"]
        assert global_state[4] > 0.7
        assert global_state[5] > 0.7
        assert infos["paddle_1"]["global_state"].shape == (8,)
    finally:
        env.close()


def test_pong_wrapper_contract_and_dimensions_on_reset_and_step():
    env = CoopPongVisibilityWrapper(max_cycles=3, vis_radius=0.45)
    try:
        observations, infos = env.reset(seed=42)
        assert env.agents == ["paddle_0", "paddle_1"]
        assert (env.obs_dim, env.state_dim, env.act_dim) == (6, 8, 3)
        assert all(observations[agent].shape == (6,) for agent in env.agents)
        assert all(infos[agent]["global_state"].shape == (8,) for agent in env.agents)

        observations, rewards, terms, truncs, infos = env.step(
            {agent: 0 for agent in env.agents}
        )
        assert all(observations[agent].shape == (6,) for agent in env.agents)
        assert set(rewards) == set(terms) == set(truncs) == set(infos) == set(env.agents)
        assert all(infos[agent]["global_state"].shape == (8,) for agent in env.agents)
    finally:
        env.close()