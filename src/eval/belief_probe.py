import argparse
import numpy as np
import torch
import torch.nn as nn
from mpe2.simple_spread import simple_spread

from src.envs.visibility_wrapper import MPEVisibilityWrapper
from src.algos.mappo import SharedActor
from src.envs.kaz_wrapper import KAZVisibilityWrapper



def collect_probe_dataset(ckpt_path: str, n_episodes: int = 40, seed: int = 999):
    ckpt = torch.load(ckpt_path, weights_only=False)
    cfg = ckpt["config"]
    encoder_type = cfg.get("encoder", "mlp")

    actor = SharedActor(
        obs_dim=ckpt["obs_dim"],
        n_agents=cfg["n_agents"],
        act_dim=ckpt["act_dim"],
        comm_type=cfg["comm"],
        encoder_type=encoder_type,
        state_dim=ckpt["state_dim"],
        gate_tau=cfg.get("gate_tau", 0.0),
    )

    if encoder_type == "mlp" and "encoder.2.weight" not in ckpt["actor_state_dict"]:
        actor.encoder = nn.Sequential(
            nn.Linear(ckpt["obs_dim"] + cfg["n_agents"], actor.hid_dim),
            nn.Tanh(),
        )

    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    if cfg.get("env", "simple_spread") == "kaz":
        env = KAZVisibilityWrapper(
            num_archers=2,
            num_knights=2,
            max_zombies=6,
            max_cycles=cfg["max_cycles"],
            vis_radius=cfg["vis_radius"],
        )
        agent_ids = env.possible_agents
    else:
        base_env = simple_spread.parallel_env(
            N=cfg["n_agents"],
            max_cycles=cfg["max_cycles"],
            continuous_actions=False,
        )
        env = MPEVisibilityWrapper(base_env, vis_radius=cfg["vis_radius"])
        agent_ids = env.agents

    embeddings, states, entropies = [], [], []
    with torch.no_grad():
        for ep in range(n_episodes):
            obs_dict, infos = env.reset(seed=seed + ep)
            h_gru = actor.init_hidden(batch_size=1) if encoder_type == "gru" else None

            for _ in range(cfg["max_cycles"]):
                obs_t = torch.as_tensor(
                    np.stack([obs_dict[a] for a in agent_ids]),
                    dtype=torch.float32,
                ).unsqueeze(0)

                post_comm, h_gru, comm_metrics = actor.encode_and_comm(obs_t, h_gru)
                embeddings.append(post_comm.squeeze(0))

                global_state = torch.as_tensor(infos[agent_ids[0]]["global_state"], dtype=torch.float32)
                states.append(global_state.unsqueeze(0).expand(cfg["n_agents"], -1))
                entropies.append(comm_metrics["attn_entropy"])

                logits = actor.policy_head(post_comm).squeeze(0)
                acts = torch.argmax(logits, dim=-1)
                act_dict = {a: int(acts[i].item()) for i, a in enumerate(agent_ids)}

                obs_dict, _, terms, truncs, infos = env.step(act_dict)
                if all(terms.values()) or all(truncs.values()):
                    break

    if hasattr(env, "close"):
        env.close()
    else:
        env.env.close()

    X = torch.cat(embeddings, dim=0)
    Y = torch.cat(states, dim=0)
    return X, Y, float(np.mean(entropies)), cfg


def evaluate_belief_recovery(ckpt_path: str):
    X, Y, mean_ent, cfg = collect_probe_dataset(ckpt_path)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]

    probe = nn.Linear(X.shape[-1], Y.shape[-1])
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)

    for _ in range(500):
        pred = probe(X_train)
        loss = nn.functional.mse_loss(pred, Y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        test_mse = float(nn.functional.mse_loss(probe(X_test), Y_test).item())

    enc = cfg.get("encoder", "mlp")
    print(
        f"[{cfg['comm']:16s} | {enc} | N={cfg['n_agents']} | r={cfg['vis_radius']}] "
        f"Global-State Recovery MSE: {test_mse:.4f} | Mean AttnEntropy: {mean_ent:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()
    evaluate_belief_recovery(args.ckpt)
