
"""Download the Amazon Reviews 2023 files used in the paper.

    python -m src.download_data --categories All_Beauty
    HF_ENDPOINT=https://hf-mirror.com python -m src.download_data --categories All_Beauty

The files are placed in data/raw/ with the names expected by src.data_prep:
    <Category>.jsonl          (review records)
    meta_<Category>.jsonl     (item metadata)
"""
from __future__ import annotations

import argparse
import os

from huggingface_hub import hf_hub_download

REPO = "McAuley-Lab/Amazon-Reviews-2023"
FILES = {
    "review": "raw/review_categories/{cat}.jsonl",
    "meta": "raw/meta_categories/meta_{cat}.jsonl",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["All_Beauty"])
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for cat in args.categories:
        for kind, template in FILES.items():
            remote = template.format(cat=cat)
            local_name = os.path.basename(remote)
            target = os.path.join(args.out_dir, local_name)
            if os.path.exists(target):
                print("[skip] " + target + " already exists")
                continue
            print("[download] " + remote)
            path = hf_hub_download(repo_id=REPO, filename=remote,
                                   repo_type="dataset", revision=args.revision)
            if not os.path.exists(target):
                os.symlink(path, target)
            print("  -> " + path)


if __name__ == "__main__":
    main()
