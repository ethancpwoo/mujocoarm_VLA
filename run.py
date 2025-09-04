import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from test import test
from src.agent import eval

def main():
    parser = argparse.ArgumentParser(
        description="Run VLA based on arguments."
    )

    parser.add_argument(
        '--mode', 
        type=str, 
        default='pick', 
        help='Options to run: pick, push and turn.'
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

    parser.add_argument(
        '--num-evals',
        type=bool, 
        default=10, 
        help='How many evaluation loops will run.'
    )

    args = parser.parse_args()

    render_flag = args.render
    logging_flag = args.render
    arg_flags = {'render': render_flag, 'logging': logging_flag}

    if args.mode == 'test':
        print("[TEST] Running in test mode")
        test.run()
    elif args.mode == 'eval':
        print("[EVAL] Running in eval mode")
        eval.run(arg_flags)
    else:
        print(f"[ERROR] Unknown mode: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main()