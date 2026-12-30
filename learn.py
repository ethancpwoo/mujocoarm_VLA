"""Train and evaluate a frozen-OpenVLA action head on the collected episodes."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image

from collect import ROOT, COMMAND, LIMIT, environment, held, split
from src.agent.chunk import encode, fit, chunks, cache_vision


def episode(i):
    return np.load(ROOT / f"ep_{i:04d}.npz")


def features(policy, count, batch):
    dest = ROOT / "features"
    dest.mkdir(exist_ok=True)
    indices = [i for i in range(count) if not (dest/f"{i:04d}.npy").exists()]
    start = monotonic()
    for k in range(0, len(indices), batch):
        group = indices[k:k+batch]
        cached = np.stack([np.load(ROOT/"patches"/f"{i:04d}.npy") for i in group])
        x = encode(policy, None, COMMAND, cached)
        if not np.isfinite(x).all():
            raise ValueError("Invalid OpenVLA embedding")
        for i, row in zip(group, x):
            path = dest/f"{i:04d}.npy"
            with path.with_suffix(".tmp").open("wb") as f:
                np.save(f, row)
            path.with_suffix(".tmp").replace(path)
        if k % (batch*5) == 0 or k + batch >= len(indices):
            print(f"{k+len(group)}/{len(indices)} features in {monotonic()-start:.1f}s", flush=True)


def run_episode(env, xy, actions, capture=False):
    env.reset_cube(xy)
    frames = []
    streak = 0
    for t, a in enumerate(actions):
        if capture:
            frames.append(env.get_image())
        env.step(a)
        streak = streak + 1 if held(env) else 0
        if streak == 3:
            break
    if capture:
        frames.append(env.get_image())
    return dict(success=bool(streak == 3), steps=t+1,
                lift_cm=float(100*(env.data.body("cube").xpos[2]-.02))), frames


def gif(name, frames):
    images = [Image.fromarray(im) for im in frames]
    images[0].save(ROOT/f"{name}.gif", save_all=True, append_images=images[1:],
                   duration=[200]*(len(images)-1)+[1000], loop=0)


def native(policy, cases, name="native"):
    from src.agent.baseline import evaluate
    env = environment()
    placements = []
    try:
        for i in range(0, 20*cases, 20):
            with episode(i) as ep:
                placements.append(ep['xy'])
        results, trace = evaluate(policy, env, COMMAND, placements, LIMIT)
        (ROOT/f"{name}.json").write_text(json.dumps(results, indent=2))
        gif(name, trace)
    finally:
        env.close()


def train(count):
    groups = {key: [i for i in range(count) if split(i)==key] for key in ('train','val','test')}
    def load(indices):
        return np.stack([np.load(ROOT/"features"/f"{i:04d}.npy") for i in indices])
    x = load(groups["train"])
    y = []
    for i in groups["train"]:
        with episode(i) as ep:
            y.append(ep["action"])
    xv = load(groups["val"])
    def placements(indices):
        result = []
        for i in indices:
            with episode(i) as ep:
                result.append(ep['xy'])
        return result
    val_xy = placements(groups["val"])
    env = environment(False)
    best, best_score, selection = None, (-1, -np.inf), []
    try:
        for width, ridge, weight in [(0.25,.01,.1), (1.,.01,.1), (2.,.001,.5), (1.,.01,1.)]:
            head = fit(x, y, width, ridge, weight)
            val = [run_episode(env, xy, a)[0] for xy, a in zip(val_xy, chunks(head,xv))]
            score = sum(r["success"] for r in val), np.mean([r["lift_cm"] for r in val])
            selection.append(dict(width=width,ridge=ridge,prompt_weight=weight,
                                  successes=score[0],mean_lift_cm=score[1]))
            print("validation",selection[-1],flush=True)
            if score > best_score:
                best, best_score = head,score
                chosen = selection[-1]
        np.savez(ROOT/"head.npz", **best)
        report = dict(splits={k:len(v) for k,v in groups.items()}, validation=selection, selected=chosen)
        test = []
        sequences = chunks(best,load(groups["test"]))
        for i, xy, actions in zip(groups["test"], placements(groups["test"]), sequences):
            record, _ = run_episode(env,xy,actions)
            test.append(dict(index=i, **record))
        report.update(test=test, test_successes=sum(r["success"] for r in test))
        (ROOT/"results.json").write_text(json.dumps(report, indent=2))
        print("test",report["test_successes"],"/",len(test))
    finally:
        env.close()
    env = environment()
    try:
        _, frames = run_episode(env, placements([0])[0], sequences[0], True)
        gif("trained",frames)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["vision","encode","train","native","demo"])
    parser.add_argument("--count",type=int,default=1000)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--cases",type=int,default=5)
    parser.add_argument("--gpu-mib",type=int,default=4600)
    parser.add_argument("--xy",nargs=2,type=float,default=[.40,0.])
    parser.add_argument("--checkpoint", type=Path, help="Trusted local OpenVLA export for native evaluation")
    args = parser.parse_args()
    if args.checkpoint and args.mode != "native":
        parser.error("--checkpoint requires native mode")
    if args.mode == "native" and not 1 <= args.cases <= 50:
        parser.error("Expected 1 to 50 test cases")
    if args.mode=="vision":
        cache_vision(ROOT, args.count, args.batch, episode)
    elif args.mode=="train":
        train(args.count)
    else:
        from src.agent.openvla import load_policy
        policy = load_policy(args.checkpoint,args.gpu_mib)
        if args.mode=="encode":
            features(policy,args.count,args.batch)
        elif args.mode=="native":
            name = f"native-{args.checkpoint.parent.name}-{args.checkpoint.name}" if args.checkpoint else "native"
            native(policy,args.cases,name)
        else:
            env = environment()
            try:
                env.reset_cube(args.xy)
                x = encode(policy,[env.get_image()],COMMAND)
                with np.load(ROOT/"head.npz") as head:
                    actions = chunks(head,x)[0]
                result,frames = run_episode(env,args.xy,actions,True)
                print(result)
                gif("demo",frames)
            finally:
                env.close()
