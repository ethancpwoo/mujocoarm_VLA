from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

import os
import torch

from src.sim.sim import ArmEnv

def run():
    
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    # Load Processor & VLA
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        attn_implementation="sdpa",  # [Optional] Requires `flash_attn`
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True
    ).to("cuda:0")

    # Predict Action (7-DoF; un-normalize for BridgeData V2)
    env = ArmEnv()
    prompt = "In: What action should the robot take to pick up red block?\nOut:"

    for i in range(100):
        im = Image.fromarray(env.get_image())
        if i % 10 == 0:
            env.camera.save()
        inputs = processor(prompt, im).to("cuda:0", dtype=torch.bfloat16)
        action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
        env.step(action)
        
    env.close()
