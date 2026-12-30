"""Negative controls for the pickup head, using only the held-out positions."""
import json
import numpy as np

from learn import ROOT, chunks, environment, episode, run_episode


def main():
    report = json.loads((ROOT/"results.json").read_text())
    indices = [case["index"] for case in report["test"]]
    xy = []
    for i in indices:
        with episode(i) as ep:
            xy.append(ep['xy'])
    x = np.stack([np.load(ROOT/"features"/f"{i:04d}.npy") for i in indices])
    with np.load(ROOT/"head.npz") as head:
        sequences = chunks(head,x)
    env = environment(False)
    tests = {"matched":np.arange(len(x)), "shifted_by_one":np.roll(np.arange(len(x)),1),
             "same_first_image":np.zeros(len(x),dtype=int)}
    results = {}
    try:
        for name, order in tests.items():
            runs = [run_episode(env,p,sequences[j])[0] for p,j in zip(xy,order)]
            results[name] = {"successes":sum(r["success"] for r in runs), "count":len(runs),
                             "mean_lift_cm":float(np.mean([r["lift_cm"] for r in runs]))}
            print(name,results[name],flush=True)
    finally:
        env.close()
    (ROOT/"controls.json").write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
