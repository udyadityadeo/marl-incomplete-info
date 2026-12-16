import importlib
from pathlib import Path
import sys

import numpy as np

try:
    from pettingzoo.butterfly import cooperative_pong_v5
except ImportError:
    cooperative_pong_v5 = None

if getattr(cooperative_pong_v5, "__file__", None) is None:
    import pettingzoo.butterfly as butterfly

    local_pettingzoo = Path(__file__).resolve().parents[2] / ".local_deps/pettingzoo125"
    local_butterfly = local_pettingzoo / "pettingzoo/butterfly"
    if not local_butterfly.is_dir():
        raise ImportError(
            "PettingZoo cooperative_pong_v5 is unavailable; install the isolated "
            "PettingZoo 1.25.0/Pygame runtime under .local_deps/pettingzoo125"
        )
    if str(local_pettingzoo) not in sys.path:
        sys.path.append(str(local_pettingzoo))
    butterfly.__path__.insert(0, str(local_butterfly))
    cooperative_pong_v5 = importlib.import_module(
        "pettingzoo.butterfly.cooperative_pong_v5"
    )


class CoopPongVisibilityWrapper:
    """Expose compact, radius-masked Pong observations and the unmasked game state."""

    def __init__(self, max_cycles: int = 150, vis_radius: float = 0.45):
        self.env = cooperative_pong_v5.parallel_env(
            max_cycles=max_cycles,
            render_mode=None,
        )
        self.env.unwrapped.observe = lambda agent: None
        self.vis_radius = float(vis_radius)
        self.possible_agents = list(self.env.possible_agents)
        self.agents = list(self.possible_agents)
        self.n_agents = len(self.possible_agents)
        self.obs_dim = 6
        self.state_dim = 8
        self.act_dim = int(self.env.action_space(self.possible_agents[0]).n)
        self._previous_paddle_y = {}

    @property
    def _game(self):
        return self.env.unwrapped.env

    @staticmethod
    def _normalize_position(position: float, extent: int) -> float:
        return float(np.clip(position / extent, 0.0, 1.0))

    @staticmethod
    def _normalize_velocity(velocity: float, max_speed: float) -> float:
        if max_speed <= 0.0:
            return 0.0
        return float(np.clip(velocity / max_speed, -1.0, 1.0))

    def _observe(self, reset: bool = False):
        game = self._game
        width, height = game.area.width, game.area.height
        paddles = (game.p0, game.p1)
        paddle_y = [self._normalize_position(paddle.rect.centery, height) for paddle in paddles]
        paddle_vy = []
        for i, (agent, paddle) in enumerate(zip(self.possible_agents, paddles)):
            previous_y = self._previous_paddle_y.get(agent, paddle_y[i])
            displacement = 0.0 if reset else paddle_y[i] - previous_y
            paddle_vy.append(
                self._normalize_velocity(displacement, paddle.speed / height)
            )
        self._previous_paddle_y = dict(zip(self.possible_agents, paddle_y))

        ball_x = self._normalize_position(game.ball.rect.centerx, width)
        ball_y = self._normalize_position(game.ball.rect.centery, height)
        ball_speed = float(game.ball.speed_val)
        ball_vx = self._normalize_velocity(game.ball.speed[0], ball_speed)
        ball_vy = self._normalize_velocity(game.ball.speed[1], ball_speed)
        global_state = np.asarray(
            [paddle_y[0], paddle_vy[0], paddle_y[1], paddle_vy[1],
             ball_x, ball_y, ball_vx, ball_vy],
            dtype=np.float32,
        )

        local_obs = {}
        for i, agent in enumerate(self.possible_agents):
            self_x = self._normalize_position(paddles[i].rect.centerx, width)
            if abs(ball_x - self_x) > self.vis_radius:
                relative_ball = (0.0, 0.0, 0.0)
            else:
                relative_ball = (ball_x - self_x, ball_y - paddle_y[i], 1.0)
            local_obs[agent] = np.asarray(
                [paddle_y[i], paddle_vy[i], *relative_ball, float(i == 1)],
                dtype=np.float32,
            )
        return local_obs, global_state

    def reset(self, seed: int | None = None):
        raw_obs, raw_infos = self.env.reset(seed=seed)
        obs, global_state = self._observe(reset=True)
        infos = {
            agent: {
                **raw_infos.get(agent, {}),
                "global_state": global_state.copy(),
            }
            for agent in self.possible_agents
        }
        return obs, infos

    def step(self, actions: dict):
        active_actions = {
            agent: actions[agent]
            for agent in self.env.agents
            if agent in actions
        }
        _, rewards, terms, truncs, raw_infos = self.env.step(active_actions)
        obs, global_state = self._observe()
        rewards = {agent: float(rewards.get(agent, 0.0)) for agent in self.possible_agents}
        terms = {agent: bool(terms.get(agent, True)) for agent in self.possible_agents}
        truncs = {agent: bool(truncs.get(agent, False)) for agent in self.possible_agents}
        infos = {
            agent: {
                **raw_infos.get(agent, {}),
                "global_state": global_state.copy(),
            }
            for agent in self.possible_agents
        }
        return obs, rewards, terms, truncs, infos

    def close(self):
        self.env.close()