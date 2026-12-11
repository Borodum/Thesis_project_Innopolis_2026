"""Preload CoQA and the semantic similarity model into the local cache."""

import argparse

from datasets import load_dataset
from sentence_transformers import SentenceTransformer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="stanfordnlp/coqa")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--semantic-model", default="sentence-transformers/nli-roberta-large")
    parser.add_argument("--skip-semantic", action="store_true")
    args = parser.parse_args()

    print(f"[1/2] Preloading dataset {args.dataset}:{args.split} ...")
    ds = load_dataset(args.dataset, split=args.split)
    print(f"      {len(ds)} stories cached.")

    if not args.skip_semantic:
        print(f"[2/2] Preloading semantic model {args.semantic_model} ...")
        SentenceTransformer(args.semantic_model, device="cpu")
        print("      Cached.")
    else:
        print("[2/2] Skipped semantic model.")


if __name__ == "__main__":
    main()
