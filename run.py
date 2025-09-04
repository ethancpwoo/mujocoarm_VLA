import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# from src.agent import evaluate
# from src.agent import train
from test import test
from src.agent import eval

def main():
    parser = argparse.ArgumentParser(
        description="Run VLA based on arguments."
    )

    parser.add_argument(
        '--mode', 
        type=str, 
        default='test', 
        help='Options to run: eval, test'
    )

    parser.add_argument(
        '--render', 
        type=bool, 
        default=False, 
        help='To show MuJoCo Viewer, only if you have powerful system'
    )

    parser.add_argument(
        '--logging', 
        type=bool, 
        default=False, 
        help='To include parsing log.'
    )

    args = parser.parse_args()

    render_flag = args.render
    logging_flag = args.render

    if args.mode == 'test':
        print("[TEST] Running in test mode")
        test.run()
    elif args.mode == 'eval':
        print("[EVAL] Running in eval mode")
        eval.run(logging_flag, render_flag)
    else:
        print(f"[ERROR] Unknown mode: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main()