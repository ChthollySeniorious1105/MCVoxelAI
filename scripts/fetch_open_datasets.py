"""
Optional helper to download public Minecraft building datasets from Hugging Face
(e.g., Hack337/Minecraft-Schematics, mattismegevand/minecraft_builds).

Note: Users are responsible for verifying upstream dataset & individual creator licenses
before training, redistributing, or using third-party schematics commercially.
"""

from __future__ import annotations

import argparse
import os
from huggingface_hub import snapshot_download


OPEN_DATASETS = {
    "hack337": {
        "repo_id": "Hack337/Minecraft-Schematics",
        "license": "MIT",
        "allow_patterns": ["*.schem", "*.litematic", "*.nbt", "**/*.schem", "**/*.litematic"],
    },
    "minecraft_builds": {
        "repo_id": "mattismegevand/minecraft_builds",
        "license": "Open (HuggingFace Parquet)",
        "allow_patterns": ["*.parquet", "**/*.parquet"],
    },
}


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Fetch public Minecraft schematic datasets from Hugging Face.")
    parser.add_argument("--dataset", choices=list(OPEN_DATASETS.keys()) + ["all"], default="hack337")
    parser.add_argument("--output", default=os.path.join(root, "data", "open_schematics"))
    args = parser.parse_args()

    keys = list(OPEN_DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for k in keys:
        info = OPEN_DATASETS[k]
        dest = os.path.join(args.output, k)
        os.makedirs(dest, exist_ok=True)
        print(f"Downloading {info['repo_id']} (License: {info['license']}) -> {dest} ...")
        snapshot_download(
            repo_id=info["repo_id"],
            repo_type="dataset",
            local_dir=dest,
            allow_patterns=info["allow_patterns"],
        )
        print(f"Finished: {dest}")


if __name__ == "__main__":
    main()
