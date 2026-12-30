# mujocoarm_VLA
Zero-Shot Vision-Language-Action Model Evaluation in MuJoCo (OpenVLA).

## Cube pickup in MuJoCo

![Episode 40 showing the gripper lifting the red cube](docs/pickup-episode-0040.gif)

On episode 40, the step-8 checkpoint lifted the cube **9.4 cm** and held it through the final frame. Both the original and adapted OpenVLA scored **0/8** on the same held-out placements. Success required a 10 cm lift with both fingers touching the cube for three consecutive samples.

[Compare both policies with the MPC demonstration on episode 0](docs/pickup-comparison.gif) · [Run the pickup evaluation](PICKUP.md)

## Running OpenVLA on an 8 GB NVIDIA GPU

Use Python 3.11 on Linux or WSL with an NVIDIA driver that supports CUDA 12.1.
Run these commands from the project root for a fresh environment.

```shell
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
```

For an existing installation, activate the environment and run one control step.

```shell
source .venv/bin/activate
python run.py --mode eval --num-evals 1
```

The loader uses the local checkpoint in `.models/openvla-7b` if present.
Otherwise it downloads revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`
of `openvla/openvla-7b` from Hugging Face (about 15 GB). It runs the model's
custom Python code, so only specify a trusted directory with `--checkpoint`.

The decoder uses 4-bit NF4 weights. Vision encoders, embeddings, the projector
and output head use BF16. When VRAM is limited, some weights stream from system
RAM to the GPU. This saves VRAM and can make each action slow. The loader
estimates available VRAM at startup. Use `--gpu-mib 3000` to request a smaller
budget. It is a target, not a hard cap.

- `python run.py --mode eval --num-evals 5 --command "pick up red block"` runs five consecutive predictions from the simulator camera. Each prediction advances physics by 0.2 simulated seconds. The replay is saved in `data/img/openvla.gif`.
- `python run.py --mode test` predicts one action from `test/image.png`.
- `python run.py --mode demo` runs a scripted pickup without loading OpenVLA. It saves `data/img/pickup.gif`.

## Simulation

The xArm7 uses inverse kinematics for the first six action values and the final
value for gripper openness. The simulation interprets the pose deltas in world
coordinates. The BridgeData camera and robot differ from this simulation, so a
valid prediction does not establish successful grasping. Evaluation reports
cube displacement for a single rollout.

<p align="center">
  <img src="./data/test_imgs/2025-09-03 10:49:20.423581_rgb.png" />
</p>

## Improvements

With VLAs, requires heavy resources to fine-tune to new data. Exploring new options like LoRA could be interesting in the future if have access to A100 GPUs.

Could add different robots, different objects and make the evaluation more customizable.




## Pickup demonstrations and learning

See [PICKUP.md](PICKUP.md) for MPC data collection, replay checks, OpenVLA feature extraction, action-head training and evaluation.
