"""Deterministic MuJoCo pickup check. Uses simulator state, not OpenVLA."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.sim.sim import ArmEnv


def run(args):
    env = ArmEnv(args)
    frames = []
    try:
        data = env.data
        left = data.geom("left_finger_pad_2")
        right = data.geom("right_finger_pad_2")
        wrist = data.body("xarm_gripper_base_link")
        cube = data.body("cube")
        x, y, start_z = cube.xpos.copy()
        frames.append(Image.fromarray(env.get_image()))
        # Approach above the cube, descend, close the jaws, then lift.
        for height, steps, openness in [
            (0.088, 10, 1), (0.022, 6, 1), (0.024, 4, 0), (0.16, 12, 0)
        ]:
            for _ in range(steps):
                midpoint = (left.xpos + right.xpos) / 2
                delta = np.clip([x, y, height] - midpoint, -0.02, 0.02)
                tilt = np.cross(wrist.xmat.reshape(3, 3)[:, 2], [0, 0, -1])
                env.step(np.r_[delta, tilt, openness])
                frames.append(Image.fromarray(env.get_image()))
        lift = cube.xpos[2] - start_z
        path = Path("data/img/pickup.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=[200] * (len(frames) - 1) + [1000], loop=0)
        print(f"Scripted pickup lifted the cube {100 * lift:.1f} cm. Saved {path}")
        if lift < 0.10:
            raise RuntimeError("Cube did not reach the 10 cm lift threshold")
    finally:
        env.close()
