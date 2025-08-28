from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

import torch

def run():
    # Load Processor & VLA
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True
    )

    # Grab image input & format prompt
    image: Image.Image = Image.open('image.png')
    prompt = "In: What action should the robot take to flip pot}?\nOut:"

    # Predict Action (7-DoF; un-normalize for BridgeData V2)
    inputs = processor(prompt, image)
    action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)

    # Execute...
    print(action)