import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Categorical
from mpe2.simple_spread import simple_spread

from src.envs.visibility_wrapper import MPEVisibilityWrapper
from src.algos.mappo import MAPPOTrainer


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    set_seed(args.seed)
    base_env = simple_spread.parallel_env(
        N=args.n_agents,
        max_cycles=args.max_cycles,
        continuous_actions=False,
    )
    env = MPEVisibilityWrapper(base_env, vis_radius=args.vis_radius)

    obs_dim = base_env.observation_space("agent_0").shape[0]
    act_dim = base_env.action_space("agent_0").n
    state_dim = obs_dim * args.n_agents

    trainer = MAPPOTrainer(
        obs_dim=obs_dim,
        state_dim=state_dim,
        n_agents=args.n_agents,
        act_dim=act_dim,
        comm_type=args.comm,
        lr=args.lr,
        belief_coef=args.belief_coef,
    )

    out_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.comm}_N{args.n_agents}_r{args.vis_radius}_seed{args.seed}.csv"

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "update",
            "env_steps",
            "mean_return",
            "attn_entropy",
            "msg_load",
            "actor_loss",
            "critic_loss",
            "belief_loss",
        ])

        total_steps = 0
        for update in range(1, args.updates + 1):
            frac = 1.0 - (update - 1) / args.updates
            for pg in trainer.optimizer.param_groups:
                pg["lr"] = args.lr * max(frac, 0.2)

            obs_buf, state_buf, act_buf, logp_buf, ret_buf, adv_buf = [], [], [], [], [], []
            ep_returns = []

            for ep in range(args.episodes_per_update):
                obs_dict, infos = env.reset(seed=args.seed * 10000 + update * 100 + ep)
                ep_obs, ep_states, ep_acts, ep_logps, ep_rews, ep_vals = [], [], [], [], [], []

                for _ in range(args.max_cycles):
                    obs_t = torch.as_tensor(
                        np.stack([obs_dict[a] for a in env.agents]),
                        dtype=torch.float32,
                    )
                    state_t = torch.as_tensor(
                        infos["agent_0"]["global_state"],
                        dtype=torch.float32,
                    )

                    with torch.no_grad():
                        logits, _ = trainer.actor(obs_t.unsqueeze(0))
                        dist = Categorical(logits=logits.squeeze(0))
                        acts = dist.sample()
                        logps = dist.log_prob(acts)
                        val = trainer.critic(state_t.unsqueeze(0)).squeeze(0)

                    act_dict = {a: int(acts[i].item()) for i, a in enumerate(env.agents)}
                    next_obs_dict, rewards, _, _, infos = env.step(act_dict)
                    team_rew = sum(rewards.values()) / args.n_agents

                    ep_obs.append(obs_t)
                    ep_states.append(state_t)
                    ep_acts.append(acts)
                    ep_logps.append(logps)
                    ep_rews.append(team_rew)
                    ep_vals.append(val.item())
                    obs_dict = next_obs_dict
                    total_steps += 1

                ep_returns.append(sum(ep_rews))

                with torch.no_grad():
                    last_state_t = torch.as_tensor(
                        infos["agent_0"]["global_state"],
                        dtype=torch.float32,
                    )
                    last_val = trainer.critic(last_state_t.unsqueeze(0)).squeeze(0).item()

                rets, advs = trainer.compute_gae(ep_rews, ep_vals, last_value=last_val)

                obs_buf.extend(ep_obs)
                state_buf.extend(ep_states)
                act_buf.extend(ep_acts)
                logp_buf.extend(ep_logps)
                ret_buf.append(rets)
                adv_buf.append(advs)

            metrics = trainer.update(
                obs_batch=torch.stack(obs_buf),
                state_batch=torch.stack(state_buf),
                act_batch=torch.stack(act_buf),
                old_logp_batch=torch.stack(logp_buf),
                returns=torch.cat(ret_buf),
                advantages=torch.cat(adv_buf),
            )

            mean_ret = float(np.mean(ep_returns))
            writer.writerow([
                update,
                total_steps,
                round(mean_ret, 4),
                round(metrics["attn_entropy"], 4),
                round(metrics["msg_load"], 4),
                round(metrics["actor_loss"], 4),
                round(metrics["critic_loss"], 4),
                round(metrics["belief_loss"], 4),
            ])

            if update % 50 == 0 or update == 1:
                print(
                    f"[{args.comm} | r={args.vis_radius} | s={args.seed}] "
                    f"Update {update:03d}/{args.updates} | Return: {mean_ret:.2f} | "
                    f"AttnEntropy: {metrics['attn_entropy']:.3f} | BeliefMSE: {metrics['belief_loss']:.4f}"
                )

    print(f"Saved run log -> {csv_path}")

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.comm}_N{args.n_agents}_r{args.vis_radius}_seed{args.seed}.pt"
    torch.save({
        "config": vars(args),
        "obs_dim": obs_dim,
        "state_dim": state_dim,
        "act_dim": act_dim,
        "actor_state_dict": trainer.actor.state_dict(),
        "critic_state_dict": trainer.critic.state_dict(),
    }, ckpt_path)
    print(f"Saved model checkpoint -> {ckpt_path}")

    base_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--comm",
        type=str,
        default="attention",
        choices=["no_comm", "broadcast", "attention", "belief_attention"],
    )
    parser.add_argument("--vis_radius", type=float, default=0.8)
    parser.add_argument("--n_agents", type=int, default=3)
    parser.add_argument("--max_cycles", type=int, default=25)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--episodes_per_update", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--belief_coef", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=str, default="runs")
    args = parser.parse_args()
    train(args)
