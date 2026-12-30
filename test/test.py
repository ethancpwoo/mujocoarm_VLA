from PIL import Image

from src.agent.openvla import load_policy, predict


def run(args):
    policy = load_policy(args["checkpoint"], args["gpu_mib"])
    with Image.open("test/image.png") as image:
        print(predict(policy, image.convert("RGB"), args["command"]))
