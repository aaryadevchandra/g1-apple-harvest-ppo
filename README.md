# Humanoid apple harvesting with PPO

A simulated Unitree G1 humanoid with Dex3 hands learns to pluck an apple from a tree and place it in a basket, using reinforcement learning (PPO) in Isaac Lab.

![Demo](docs/demo.gif)

## Result

Final policy, deterministic, 512 test episodes (first episode of each environment, seed 123) with random apple, basket, arm start pose and stem strength:

| Stage reached | Episodes |
|---|---|
| Grasped with all three fingers | 96.7 % |
| Plucked with a grip | 96.3 % |
| Placed in the basket | 93.0 % |
| **Full success (placed, released, stays at rest)** | **88.9 %** |

A successful pick and place takes about 4 seconds (median). The remaining episodes ran out of time (4.9 %), knocked the apple off without a firm grip (3.3 %) or dropped it (2.9 %).

![Success rate during training](docs/success_rate.png)

## How it works

Two policies are trained in sequence. Both control 14 joints (left arm and left hand); the rest of the body holds its home pose.

1. **Pluck**, from scratch: reach, grasp with thumb, index and middle finger, pluck, hold.
2. **Place**, continued from the pluck policy: carry the apple to the basket, let go, move the hand away.

The rewards pay for progress plus one-time bonuses. The equations are in [docs/reward_functions.tex](docs/reward_functions.tex), and a short write-up with lessons learned is in [docs/SUMMARY.md](docs/SUMMARY.md).

- **Trainer:** rsl_rl PPO, 1,024 parallel environments, one RTX 5060 Ti
- **Physics:** 120 Hz, policy at 30 Hz
- **Stem:** a spring-damper that snaps at 12 to 25 N, so the robot really has to pull the apple off
- **Randomized every episode:** apple (8 cm sideways, 5 cm up or down), basket (6 cm), arm start pose, stem strength

## Run it

Needs Isaac Sim 6.1 and Isaac Lab 3.0. Install this package into the same Python environment with `pip install -e .`, then run from the Isaac Lab folder, with `<repo>` as the path to this repository.

```bat
:: watch the final policy
isaaclab.bat -p <repo>\scripts\record_episode.py --checkpoint <repo>\checkpoints\place\model_1899.pt --output episode.mp4

:: test the final policy (the table above)
isaaclab.bat -p <repo>\scripts\eval_place.py --checkpoint <repo>\checkpoints\place\model_1899.pt

:: test the pluck policy
isaaclab.bat -p <repo>\scripts\eval_pluck.py --checkpoint <repo>\checkpoints\pluck\model_400.pt

:: check the environment's physics (no policy)
isaaclab.bat -p <repo>\scripts\check_env.py
```

Training:

```bat
isaaclab.bat -p scripts\reinforcement_learning\train.py --rl_library rsl_rl ^
    --external_callback harvest_rl.pluck.register --task Harvest-Orchard-Pluck-v0

isaaclab.bat -p scripts\reinforcement_learning\train.py --rl_library rsl_rl ^
    --external_callback harvest_rl.place.register --task Harvest-Orchard-Place-v0 ^
    --checkpoint <repo>\checkpoints\pluck\model_400.pt
```

`record_episode.py` needs `ffmpeg` on the PATH.

## Layout

| Path | Contents |
|---|---|
| `harvest_rl/orchard_env.py`, `task_logic.py`, `tree.py`, `robot.py` | base environment, stem model, success and failure rules, robot |
| `harvest_rl/random_apple/` | random apple and basket positions |
| `harvest_rl/pluck/`, `harvest_rl/place/` | the two tasks: rewards, settings, PPO configuration |
| `harvest_rl/baseline/` | earlier single-policy version; the tasks above build on it |
| `checkpoints/` | pluck and place policies with their training settings |
| `logs/` | TensorBoard logs of both training runs |
| `videos/demos/` | 20 recorded successes (from 23 attempts) |

## Limitations

- Simulation only, with one pickable apple on one fixed tree. The other apples are visual, and leaves do not collide.
- The robot's base is fixed in place.
- Results are from one training run per policy.

## Credits

- The orchard task, its success and failure rules, and the scene come from [anid5294/harvest_isaac](https://github.com/anid5294/harvest_isaac), ported here to Isaac Lab 3.0. `tests/test_task_logic.py` checks the rules against that code (set `HARVEST_ISAAC_DIR` to a checkout).
- Tree: [OrchardBench](https://github.com/humphreymunn/orchardbench), Apache-2.0.
- Apple: [YCB Object and Model Set](https://www.ycbbenchmarks.com), `013_apple`.
- Robot model: [Unitree Robotics](https://huggingface.co/datasets/unitreerobotics/unitree_sim_isaaclab_usds).

Each asset folder has a `SOURCE.md` with its origin.
