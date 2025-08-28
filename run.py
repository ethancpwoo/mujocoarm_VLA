import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# from src.agent import evaluate
# from src.agent import train
from test import test

def main():
    parser = argparse.ArgumentParser(
        description="Run typed teleop logic based on arguments."
    )

    parser.add_argument(
        '--mode', 
        type=str, 
        default='test', 
        help='Options to run: seq-typed, pose-typed, record, train, eval'
    )
    parser.add_argument('--log', action='store_true', help='Enable logs')
    
    args = parser.parse_args()

    if args.mode == 'test':
        print("[TEST] Running in test mode")
        test.run()
    else:
        print(f"[ERROR] Unknown mode: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main()