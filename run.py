import argparse


def main():
    parser = argparse.ArgumentParser(description="Run the xArm7 simulation or OpenVLA.")
    parser.add_argument("--mode", choices=["demo", "eval", "test"], default="demo",
                        help="Scripted pickup, OpenVLA control, or single-image prediction")
    parser.add_argument("--render", action="store_true", help="Show the MuJoCo viewer")
    parser.add_argument("--logging", action="store_true", help="Log actions and contacts")
    parser.add_argument("--num-evals", type=int, default=1, help="OpenVLA control steps (default: 1)")
    parser.add_argument("--checkpoint", help="Local OpenVLA-7B checkpoint (default: .models/openvla-7b or Hugging Face)")
    parser.add_argument("--gpu-mib", type=int, help="Target VRAM in MiB (default: auto)")
    parser.add_argument("--command", help="Instruction for the robot")
    args = parser.parse_args()
    if args.command is None:
        args.command = "flip pot" if args.mode == "test" else "pick up red block"
    if args.gpu_mib is not None and args.gpu_mib < 1400:
        parser.error("--gpu-mib must be at least 1400")
    if args.num_evals < 1:
        parser.error("--num-evals must be positive")

    if args.mode == "test":
        from test import test
        test.run(vars(args))
    elif args.mode == "eval":
        from src.agent import eval
        eval.run(vars(args))
    else:
        from src.agent import demo
        demo.run(vars(args))


if __name__ == "__main__":
    main()
