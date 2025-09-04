from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

import os
import torch

from src.sim.sim import ArmEnv

NUM_EPISODES = 100
IM_SAVE_INTERVAL = 10

def run(args):
    # Allows for model to fit in 8GB VRAM
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Load Processor & VLA
    processor = AutoProcessor.from_pretrained(
        "openvla/openvla-7b",
        trust_remote_code=True
    )
    vla = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True
    ).to("cuda:0")

    # Predict Action (7-DoF)
    env = ArmEnv(args['render'])
    command = "pick up red block"
    prompt = f"In: What action should the robot take to {command}?\nOut:"

    for i in range(NUM_EPISODES):
        im = Image.fromarray(env.get_image())
        if i % IM_SAVE_INTERVAL == 0:
            env.camera.save()
        inputs = processor(prompt, im).to("cuda:0", dtype=torch.bfloat16)
        action = vla.predict_action(
            **inputs, 
            unnorm_key="bridge_orig",
            do_sample=False
        )
        env.step(action)
        
    env.close()
