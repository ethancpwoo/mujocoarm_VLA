from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from src.agent.openvla import MIB, load_policy, predict
from src.sim.sim import ArmEnv


def run(args):
    env = ArmEnv(args)
    frames = []
    try:
        policy = load_policy(args["checkpoint"], args["gpu_mib"])
        start = env.data.body("cube").xpos.copy()
        frame = Image.fromarray(env.get_image())
        frames.append(frame)
        for step in range(args["num_evals"]):
            t0 = perf_counter()
            action = predict(policy, frame, args["command"])
            print(f"Step {step+1} ({perf_counter()-t0:.2f}s): "
                  f"{np.array2string(action, precision=5)}", flush=True)
            env.step(action)
            frame = Image.fromarray(env.get_image())
            frames.append(frame)
        delta = env.data.body("cube").xpos - start
        print(f"Cube displacement (cm): {100 * delta}")
        print(f"Peak PyTorch CUDA allocation: {torch.cuda.max_memory_allocated() / MIB:.0f} MiB")
        path = Path("data/img/openvla.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=200, loop=0)
        print(f"Saved {path}")
    finally:
        env.close()
