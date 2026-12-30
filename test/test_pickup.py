"""Physics and data-contract tests. No CUDA, model download or GL context."""
import unittest

import mujoco
import numpy as np

from collect import environment, placement, split, LIMIT
from src.agent.mpc import PickupMPC, held
from src.agent.chunk import fit, chunks, PATCH_DIM


class PickupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment(camera=False)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def pickup(self, xy, disturb=False):
        env = self.env
        env.reset_cube(xy)
        controller = PickupMPC()
        actions = []
        streak = 0
        for t in range(LIMIT):
            if disturb and t == 3:
                # Move the target during approach, before physical contact.
                start = env.model.jnt_qposadr[env.model.body('cube').jntadr[0]]
                env.data.qpos[start+1] += .045
                mujoco.mj_forward(env.model, env.data)
            a = controller.act(env.data)
            self.assertLessEqual(np.abs(a[:3]).max(), .025)
            actions.append(a)
            env.step(a)
            streak = streak+1 if held(env) else 0
            if streak >= 3:
                return np.array(actions)
        self.fail(f"Failed to lift at {xy}")

    def test_corners_and_disturbance(self):
        for x in (.37, .47):
            for y in (-.10, .10):
                self.pickup([x, y])
        self.pickup([.41, -.02], True)

    def test_seed_and_splits(self):
        xy = np.stack([placement(i) for i in range(1000)])
        self.assertEqual(len(np.unique(xy, axis=0)),1000)
        np.testing.assert_equal(xy[501], placement(501))
        splits = [split(i) for i in range(1000)]
        self.assertEqual([splits.count(k) for k in ('train','val','test')], [900,50,50])

    def test_head_reconstructs_alignment(self):
        # Two distinct synthetic features isolate trajectory alignment from perception.
        actions = [self.pickup([x,.01]) for x in (.39,.46)]
        features = np.stack([np.zeros(PATCH_DIM+8),np.ones(PATCH_DIM+8)])
        head = fit(features, actions, 1., 1e-8, .1)
        for expected, pred in zip(actions, chunks(head, features)):
            np.testing.assert_allclose(pred[:len(expected)],expected,atol=1e-6)


if __name__ == "__main__":
    unittest.main()
