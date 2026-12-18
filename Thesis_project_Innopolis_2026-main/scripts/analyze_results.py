"""Post-hoc analysis of a completed (or partial) run directory."""

import argparse
import json
import os

import pandas as pd

from src.evaluation import CorrectnessEvaluator, evaluate_scorer
from src.evaluation.correctness import CorrectnessResult


def _ensure_semantic(df: pd.DataFrame, threshold: float, model: str) -> pd.DataFrame:
    if "greedy_similarity" in df.columns:
        return df
    if "greedy_answer" not in df.columns:
        return df
    evaluator = CorrectnessEvaluator(
        semantic_threshold=threshold, semantic_model=model,
    )
    result: CorrectnessResult = evaluator.score(
        df["greedy_answer"].fillna("").astype(str).tolist(),
        df["reference"].fillna("").astype(str).tolist(),
        compute_semantic=True,
    )
    df["greedy_similarity"] = result.similarity
    df["correct_semantic"] = result.correct_semantic
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--semantic-model", default="sentence-transformers/nli-roberta-large")
    parser.add_argument("--semantic-threshold", type=float, default=0.9)
    args = parser.parse_args()

    results_path = os.path.join(args.run_dir, "question_results.jsonl")
    if not os.path.exists(results_path):
        raise FileNotFoundError(results_path)

    df = pd.read_json(results_path, lines=True)
    score_col = "score" if "score" in df.columns else "eigenscore"
    if score_col not in df.columns:
        raise KeyError("No score column found.")

    df = _ensure_semantic(df, args.semantic_threshold, args.semantic_model)

    metrics_rouge = evaluate_scorer(
        df[score_col].to_numpy(),
        df["greedy_rougeL"].to_numpy(),
        df["correct_rouge"].to_numpy(),
    )
    metrics_out = {
        "scorer": str(df["score_name"].iloc[0]) if "score_name" in df.columns else score_col,
        "ROUGE_L": metrics_rouge.__dict__,
        "n_questions": int(len(df)),
    }
    if "greedy_similarity" in df.columns:
        metrics_sem = evaluate_scorer(
            df[score_col].to_numpy(),
            df["greedy_similarity"].to_numpy(),
            df["correct_semantic"].to_numpy(),
        )
        metrics_out["semantic_similarity"] = metrics_sem.__dict__

    out_path = os.path.join(args.run_dir, "final_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics_out, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
