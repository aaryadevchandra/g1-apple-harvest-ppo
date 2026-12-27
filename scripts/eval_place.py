"""Test the full pick-and-place policy: first episode of every environment, deterministic policy.

Same randomization as training (apple, basket, arm start pose, stem strength).

    isaaclab.bat -p <repo>\\scripts\\eval_place.py --checkpoint <repo>\\checkpoints\\place\\model_1899.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate the pick-and-place policy.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=512, help="Environments = episodes tested.")
parser.add_argument("--seed", type=int, default=123)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

from importlib import metadata  # noqa: E402

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402

from harvest_rl.place.agents import PlacePPORunnerCfg  # noqa: E402
from harvest_rl.place.env import PlaceEnv  # noqa: E402
from harvest_rl.place.env_cfg import PlaceEnvCfg  # noqa: E402
from harvest_rl.task_logic import FAILURE_NAMES  # noqa: E402


class EvalEnv(PlaceEnv):
    """Keeps the outcome of each environment's first episode, read just before its reset."""

    first = None

    def _reset_idx(self, env_ids):
        if self.first is not None:
            ids = torch.as_tensor(env_ids, device=self.device)
            ids = ids[~self.first["done"][ids]]
            f = self.first
            f["done"][ids] = True
            f["grasped"][ids], f["plucked"][ids], f["placed"][ids] = self._grasped[ids], self._plucked[ids], self._placed[ids]
            f["success"][ids], f["failure"][ids] = self.harvest.success[ids], self.harvest.failure[ids].long()
            f["steps"][ids] = self.episode_length_buf[ids].long()
        super()._reset_idx(env_ids)


def main():
    torch.manual_seed(args.seed)
    cfg = PlaceEnvCfg()
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    env = EvalEnv(cfg)
    agent_cfg = handle_deprecated_rsl_rl_cfg(PlacePPORunnerCfg(), metadata.version("rsl-rl-lib"))
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=env.device)
    env.reset()
    n, dev = env.num_envs, env.device
    f = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("done", "grasped", "plucked", "placed", "success")}
    f.update(failure=torch.zeros(n, dtype=torch.long, device=dev), steps=torch.zeros(n, dtype=torch.long, device=dev))
    env.first = f
    obs = wrapped.get_observations()
    for _ in range(int(env.max_episode_length) + 5):
        with torch.inference_mode():
            obs, _, _, _ = wrapped.step(policy(obs))
        if bool(f["done"].all()):
            break
    print(f"\n[eval] {args.checkpoint}\n[eval] {n} episodes, {int((~f['done']).sum())} unfinished, seed {args.seed}")
    for k in ("grasped", "plucked", "placed", "success"):
        print(f"[eval]   {k:36s} {100.0 * f[k].float().mean().item():5.1f} %  ({int(f[k].sum())})")
    for i, name in enumerate(FAILURE_NAMES):
        c = int(((f["failure"] == i) & ~f["success"]).sum())
        print(f"[eval]   lost: {'timeout' if i == 0 else name:30s} {100.0 * c / n:5.1f} %  ({c})")
    if bool(f["success"].any()):
        print(f"[eval]   median time to success: {f['steps'][f['success']].float().median().item() * env.step_dt:.1f} s")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
