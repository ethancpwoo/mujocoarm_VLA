"""Generate reproducible MuJoCo demonstrations. Run from the repository root."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from src.agent.mpc import PickupMPC, held, observe
from src.sim.sim import ArmEnv

ROOT = Path("data/pickup")
COMMAND = "pick up red block"
LIMIT = 32
SEED = 21707


def placement(index, attempt=0):
    rng = np.random.default_rng([SEED, index, attempt])
    return rng.uniform([.37, -.10], [.47, .10])


def split(index):
    # Interleave splits so a partial collection still has held-out episodes.
    return {0: "test", 1: "val"}.get(index % 20, "train")


def environment(camera=True):
    return ArmEnv(dict(logging=False, render=False, camera=camera, size=224, fast_camera=True))


def rollout(env, xy):
    env.reset_cube(xy)
    controller = PickupMPC()
    streak = 0
    rows = []
    for t in range(LIMIT):
        d = env.data
        image = env.get_image()
        mid, axis, cube = observe(d)
        action = controller.act(d)
        rows.append((image, action, controller.phase, d.qpos.copy(), d.qvel.copy(),
                     mid, axis.copy(), cube))
        env.step(action)
        streak = streak + 1 if held(env) else 0
        if streak == 3:
            keys = ("rgb", "action", "phase", "qpos", "qvel", "midpoint", "axis", "cube")
            result = {k: np.stack(v) for k, v in zip(keys, zip(*rows))}
            result.update(final_rgb=env.get_image(), final_qpos=d.qpos.copy(),
                          final_cube=d.body("cube").xpos.copy(), instruction=COMMAND,
                          hz=env.sample_hz)
            return result
    return None


def collect(count, root):
    root.mkdir(exist_ok=True, parents=True)
    env = environment()
    start = monotonic()
    try:
        for i in range(count):
            path = root / f"ep_{i:04d}.npz"
            if path.exists():
                continue
            for attempt in range(20):
                xy = placement(i, attempt)
                episode = rollout(env, xy)
                if episode is not None:
                    break
            else:
                raise RuntimeError(f"No successful grasp for slot {i}")
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, **episode, index=i, attempt=attempt, split=split(i), xy=xy)
            path.with_suffix(".tmp").replace(path)
            if i % 10 == 0 or i + 1 == count:
                print(f"{i+1}/{count} saved, {monotonic()-start:.1f}s elapsed", flush=True)
    finally:
        env.close()


def verify(count, root, replay=False):
    env = environment(camera=False) if replay else None
    manifest, training = [], []
    for i in range(count):
        path = root / f"ep_{i:04d}.npz"
        with np.load(path) as ep:
            a, rgb, xy, attempt = ep["action"], ep["rgb"], ep["xy"], int(ep["attempt"])
            n = len(a)
            assert np.array_equal(xy, placement(i, attempt))
            assert ep["index"] == i and ep["split"] == split(i) and ep["instruction"] == COMMAND
            assert rgb.shape == (n, 224, 224, 3) and rgb.dtype == np.uint8
            assert not np.array_equal(rgb[0], ep["final_rgb"])
            assert a.shape == (n, 7) and np.isfinite(a).all()
            assert np.all(np.abs(a[:, :3]) <= .025) and np.all(np.isin(a[:, 6], [0, 1]))
            assert ep["final_cube"][2] >= .12 and np.all(ep["cube"][-2:, 2] >= .12)
            if replay:
                env.reset_cube(xy)
                streak = 0
                states = ep["qpos"]
                for j, action in enumerate(a):
                    np.testing.assert_allclose(env.data.qpos, states[j], atol=1e-7)
                    env.step(action)
                    streak = streak + 1 if held(env) else 0
                assert streak >= 3
                np.testing.assert_allclose(env.data.qpos, ep["final_qpos"], atol=1e-7)
            if split(i) == "train":
                training.append(a)
            manifest.append(dict(file=path.name, split=split(i), xy=xy.tolist(), steps=n,
                                 attempts=attempt+1, lift_cm=float(100*(ep["final_cube"][2]-.02))))
    if env:
        env.close()
    assert len({tuple(m["xy"]) for m in manifest}) == count
    if training:
        actions = np.concatenate(training)
        stats = {k: v.tolist() for k, v in dict(mean=actions.mean(0), std=actions.std(0),
                 min=actions.min(0), max=actions.max(0), q01=np.quantile(actions,.01,0),
                 q99=np.quantile(actions,.99,0)).items()}
        stats["mask"] = [bool(h > l) for l,h in zip(stats["q01"], stats["q99"])]
        stats["mask"][-1] = False
        (root/"stats.json").write_text(json.dumps({"xarm_pickup":{"action":stats}}, indent=2))
    (root/"manifest.json").write_text(json.dumps(manifest, indent=2))
    print(count, "episodes,", sum(m["attempts"] for m in manifest), "attempts,",
          sum(m["steps"] for m in manifest), "transitions, replay =", replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replay", action="store_true", help="Replay each saved action in physics")
    args = parser.parse_args()
    collect(args.count, args.root)
    verify(args.count, args.root, args.replay)
