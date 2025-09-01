from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

import os
import torch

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

    # Grab image input & format prompt
    image: Image.Image = Image.open('test/image.png')
    prompt = "In: What action should the robot take to {flip pot}?\nOut:"

    # Predict Action (7-DoF; un-normalize for BridgeData V2)
    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)

    # Execute...
    print(action)