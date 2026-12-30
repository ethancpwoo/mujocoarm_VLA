# Learning a red cube pickup

Run from the repository root in the Python environment described in README.md.
The default experiment uses the local OpenVLA checkpoint and a 224×224 RGB camera
with shadows, reflections and multisampling disabled. Both policies get the same
camera and the instruction “pick up red block”.

## Reproduce the experiment

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python collect.py --count 1000 --replay
python learn.py vision --batch 16
python learn.py encode --batch 8
python learn.py train
python learn.py native --cases 8
python learn.py demo --xy 0.40 0.00
```

The first command after setup needs MuJoCo rendering but no neural network.
Collection resumes by episode number. Verification replays every stored control
in a fresh physics reset and compares robot and cube positions. The vision and
encode commands cache intermediate arrays to avoid transferring the two vision
encoders between GPU and CPU on every call. The encode, native and demo commands
accept a lower GPU memory target, for example `--gpu-mib 3000`. On a different
machine or with other apps open, reduce the batch size as well.

The experiment writes locally to `data/pickup/`. Use a fresh output directory
or move existing results aside before changing the camera, scene, seed, model or
collection code. Episode and feature caches are keyed by episode number.
The demo command uses the requested coordinates only to initialize MuJoCo. Its
action head sees a camera image and the fixed instruction.

## What the expert does

At 5 Hz, the controller reads the cube and gripper poses. It tracks approach,
descent, grasp and lift waypoints. During approach and descent it follows the
current cube position. It fixes the horizontal target when the fingers close.
At each step it predicts five successive pad-midpoint positions using a local
linear model with an online estimate of drift. A box-constrained quadratic
optimization trades off tracking error and translational control effort. Only
the first move is applied, with separate feedback to keep the wrist vertical.
Orientation and binary jaw control are outside the optimizer. The simulator
advances 100 physics steps per action. No object attachment or teleportation is
used for grasping.

A rollout succeeds when the cube center is at least 0.12 m high (a 0.10 m lift)
and both fingers contact the cube at three consecutive control samples. Failed
attempts are excluded from training and counted in the manifest. Placements
are independently sampled from x in [0.37, 0.47] m and y in [-0.10, 0.10] m.
The cube orientation, starting arm configuration, camera and instruction stay
fixed. The split tests interpolation across positions only.

## Data format

Each `ep_NNNN.npz` holds one successful trajectory. Read it with
`np.load(path, allow_pickle=False)`. These are local NumPy episodes, not an
RLDS export. For a frame-level learning example use the following pairing.

```python
import numpy as np

with np.load("data/pickup/ep_0002.npz") as ep:
    instruction = str(ep["instruction"])
    for rgb, action in zip(ep["rgb"], ep["action"]):
        assert rgb.shape == (224, 224, 3) and action.shape == (7,)
```

- `rgb[t]` is uint8 RGB **before** `action[t]`. The seven values are
  world-frame delta x/y/z in meters, a small rotation vector in radians and
  gripper openness (1 open, 0 closed). The first six values drive wrist IK.
- `qpos`, `qvel`, `midpoint`, `axis`, `cube` and `phase` describe the same
  pre-action state. Phases 0–3 represent approach through lift. These are
  diagnostic labels and are not policy inputs.
- `final_rgb`, `final_qpos` and `final_cube` follow the last action.
  `xy`, `index`, `attempt` (zero-based), `split`, `instruction` and `hz`
  describe the episode.
- `manifest.json` lists the episodes. `stats.json` gives training-only action
  statistics. A constant dimension is excluded from percentile scaling.
  Every twentieth episode starting at 0 is test, starting at 1 is validation,
  and the rest are training. All frames of each episode stay together.

## What gets trained

OpenVLA-7B runs with a frozen NF4 decoder and BF16 vision encoders. A fixed
random projection compresses its final contextual image tokens. The resulting
spatial features and the prompt-end hidden state feed a kernel ridge regression
head. It predicts the time to close and a sequence of actions aligned around
closure from **one initial frame**. All demonstrated actions provide targets.
No simulator coordinates are used for prediction. The head runs open loop
after observing the scene, so it cannot correct for a cube moved mid-grasp.
The learned parameters and training feature bank are in `head.npz`.
This experiment does not update OpenVLA's pretrained weights or token decoder.

Validation selects the kernel settings by grasp count, then mean lift. The
test report in `results.json` uses the selected head and held-out images.
`native.json` evaluates the original greedy seven-token decoder with BridgeData
scaling. It observes fresh images for up to 32 steps, batching independent
rollouts for efficiency. Compare the same episode indices across the reports.
An observed success on this fixed task does not test language generalization.

## Local run and checks

The saved run used MuJoCo 3.3.5, seed 21707 and the GPU requirements in
`requirements-gpu.txt`. All 1,000 expert episodes succeeded on their first
attempt and reproduced the grasp in physics replay. There are 23,521 paired
frames and actions, including 21,213 training pairs, 1,144 validation pairs
and 1,164 test pairs. The raw episodes occupy about 3.71 GB.

The learned head completed 50/50 held-out grasps (mean lift 13.37 cm).
`python check_policy.py` repeats this evaluation and two negative controls
using the saved head. Rotating the 50 starting images by one position gave
5/50 successes. Reusing the first test image for all placements also gave
5/50. These checks use only cached initial RGB features for prediction.
They measure position dependence in a single deterministic scene.

For controller, alignment and split tests, run
`python -m unittest test.test_pickup -v`. The tests include a target moved
during approach. This disturbance test applies to the MPC expert only.

On the first eight test placements the trained head scored 8/8. The original
OpenVLA token decoder using batched greedy generation scored 0/8 after 32
steps per placement. Both used the local NF4 model. The batched path
calls the underlying Llama generator directly because the upstream wrapper
accepts only one image. On the first step, two rotation values differed
between the batch and single-image predictions. Treat this as a batched
baseline. A separate end-to-end demo using a live image at (0.40, 0.00) m
lifted the cube 13.93 cm in 22 steps.

Replays in `data/pickup/` include `mpc.gif` for four expert examples,
`trained.gif` and `native.gif` for the same first test placement, and
`demo.gif` for the fresh image.

## Evaluate a local OpenVLA export

With the test episodes in place, run the following from the simulator root.
Replace the path with your trusted local checkpoint if needed. The loader
executes Python code from that directory.

```bash
python learn.py native --cases 8 --gpu-mib 3000 \
  --checkpoint ../swapgrad/runs/openvla-pickup-01/step-0006
```

The sixth continuation update is global step eight. The simulator uses NF4
decoder weights and fresh images for each of 32 actions. It writes the first
episode's GIF and all eight action and pose traces to
`data/pickup/native-openvla-pickup-01-step-0006.{gif,json}`.
The episode 40 clip in the README replays the third trace in MuJoCo.
