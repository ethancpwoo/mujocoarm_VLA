"""Batch greedy OpenVLA decoding over independent MuJoCo episodes."""
import numpy as np
from PIL import Image


def actions(policy, frames, command):
    # The upstream OpenVLA wrapper hardcodes batch size one. Fuse its image
    # and prompt here and batch the same Llama greedy generation and decoder.
    import torch
    from src.agent.openvla import DEVICE
    processor, model = policy
    prompt = f"In: What action should the robot take to {command}?\nOut:"
    n = len(frames)
    with torch.inference_mode():
        inputs = processor([prompt]*n, [Image.fromarray(im) for im in frames])
        inputs = inputs.to(DEVICE, dtype=torch.bfloat16)
        ids = inputs.input_ids
        if ids[0, -1] != 29871:
            ids = torch.cat((ids, ids.new_full((n, 1),29871)), 1)
        words = model.get_input_embeddings()(ids)
        patches = model.projector(model.vision_backbone(inputs.pixel_values))
        fused = torch.cat([words[:, :1], patches, words[:, 1:]], 1)
        tokens = model.language_model.generate(
            inputs_embeds=fused, max_new_tokens=7, do_sample=False,
            pad_token_id=model.config.pad_token_id, use_cache=True)
        if tokens.size(1) != 7:
            raise RuntimeError("OpenVLA stopped before emitting seven action tokens")
        bins = np.clip(model.vocab_size - tokens.cpu().numpy() - 1, 0, len(model.bin_centers)-1)
        normalized = model.bin_centers[bins]
        stats = model.get_action_stats("bridge_orig")
        lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
        return np.where(stats["mask"], lo + (normalized+1)*(hi-lo)/2, normalized)


def evaluate(policy, env, command, placements, limit):
    import mujoco
    from src.agent.mpc import held, observe
    from src.agent.openvla import predict

    # Use a shared renderer, restoring each rollout's full integration state.
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    states = np.empty((len(placements), mujoco.mj_stateSize(env.model, spec)))
    images = []
    for state, xy in zip(states,placements):
        env.reset_cube(xy)
        mujoco.mj_getState(env.model, env.data, state, spec)
        images.append(env.get_image())
    first = predict(policy,Image.fromarray(images[0]),command)
    trace = [images[0]]
    streaks = np.zeros(len(states), dtype=int)
    success = np.zeros(len(states), dtype=bool)
    heights = np.zeros(len(states))
    diagnostics = [[] for _ in placements]
    for t in range(limit):
        a = actions(policy, images, command)
        if not t:
            print("First single-image prediction",first,"batched",a[0],flush=True)
        for j, state in enumerate(states):
            mujoco.mj_setState(env.model, env.data, state, spec)
            mujoco.mj_forward(env.model, env.data)
            env.step(a[j])
            mujoco.mj_getState(env.model, env.data, state, spec)
            mid, _, cube = observe(env.data)
            diagnostics[j].append(dict(action=a[j].tolist(), midpoint=mid.tolist(), cube=cube.tolist()))
            streaks[j] = streaks[j]+1 if held(env) else 0
            success[j] |= streaks[j] >= 3
            heights[j] = max(heights[j],env.data.body("cube").xpos[2]-.02)
            images[j] = env.get_image()
        trace.append(images[0])
        print("Native step",t+1,"successes",success.sum(),flush=True)
    return [dict(index=20*j,success=bool(s),peak_lift_cm=float(h*100), steps=diagnostics[j])
            for j,(s,h) in enumerate(zip(success,heights))],trace
