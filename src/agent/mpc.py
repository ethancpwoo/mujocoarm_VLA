"""Receding-horizon Cartesian control for the simulated xArm7."""
import numpy as np


def observe(data):
    left, right = (data.geom(side + "_finger_pad_2").xpos for side in ("left", "right"))
    axis = data.body("xarm_gripper_base_link").xmat.reshape(3, 3)[:, 2]
    return (left + right) / 2, axis, data.body("cube").xpos.copy()


class PickupMPC:
    # Local pad-midpoint model per 200 ms control interval: p' = p + B u + drift.
    # Penalize tracking error and control effort, with independent box constraints.
    def __init__(self, horizon=5):
        self.phase = 0
        self.age = 0
        self.drift = np.array([-.005, 0., -.007])
        self.gain = np.array([.88, .86, .87])
        self.prev = None
        self.plan = np.zeros((horizon, 3))
        self.S = np.tril(np.ones((horizon, horizon)))
        self.H = self.S.T @ self.S
        self.t = np.arange(1, horizon+1)[:, None]

    def optimize(self, error):
        # Minimize sum ||p_k-goal||² + 0.12 ||u_k||². Cyclic coordinate
        # descent solves the bounded quadratic with a shifted warm start.
        u = self.plan
        u[:-1] = u[1:]
        u[-1] = 0
        linear = self.gain * (self.S.T @ (self.t * self.drift - error))
        gain2 = self.gain ** 2
        for _ in range(4):
            for k, row in enumerate(self.H):
                grad = gain2 * (row @ u) + .12 * u[k] + linear[k]
                u[k] = np.clip(u[k] - grad / (gain2 * row[k] + .12), -.025, .025)
        return u[0].copy()

    def act(self, data):
        mid, axis, cube = observe(data)
        if self.prev is not None and self.age > 1:
            p, u = self.prev
            residual = mid - p - self.gain * u
            self.drift = np.clip(.7 * self.drift + .3 * residual, -.012, .012)
        dist = np.linalg.norm(cube[:2] - mid[:2])
        if ((self.phase == 0 and dist < .009 and mid[2] > .063) or
            (self.phase == 1 and dist < .006 and mid[2] < .021) or
            (self.phase == 2 and self.age >= 3)):
            self.phase += 1
            self.age = 0
            if self.phase == 2:
                self.anchor = cube[:2].copy()
        xy = cube[:2] if self.phase < 2 else self.anchor
        target = np.array([*xy, (.088, .016, .017, .155)[self.phase]])
        move = self.optimize(target - mid)
        self.prev = mid, move
        self.age += 1
        tilt = np.cross(axis, [0., 0., -1.])
        return np.r_[move, tilt, float(self.phase < 2)]


def held(env):
    d, m = env.data, env.model
    if d.body("cube").xpos[2] < .12:
        return False
    cube = m.body("cube").id
    touching = set()
    for a, b in d.contact.geom:
        if m.geom_bodyid[a] == cube:
            touching.add(m.geom(b).name)
        if m.geom_bodyid[b] == cube:
            touching.add(m.geom(a).name)
    return all(any(name.startswith(side + "_finger_pad") for name in touching)
               for side in ("left", "right"))
