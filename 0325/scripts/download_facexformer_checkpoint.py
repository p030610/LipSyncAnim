from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the official FaceXFormer inference checkpoint.")
    parser.add_argument("--output-root", type=Path, default=Path("0325/vendor/facexformer"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = hf_hub_download(
        repo_id="kartiknarayan/facexformer",
        filename="ckpts/model.pt",
        local_dir=args.output_root.resolve(),
    )
    print(path)


if __name__ == "__main__":
    main()
