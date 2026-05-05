import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="РЕГИОНГАЗ CLI")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples", type=int, default=100)
    return parser.parse_args()