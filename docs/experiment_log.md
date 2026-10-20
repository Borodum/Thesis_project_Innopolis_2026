# Experiment Log

One row per launch. Update by hand after each Colab session.
Rows are ordered newest first.

## Table of runs

| Date | Run name | Config | Mode | K | N | GPU | Status | AUROC (R) | AUROC (S) | PCC | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-… | `inside_coqa_opt67b_full_fc_seq_v1` | `coqa_opt67b_sequential.yaml` | sequential | 10 | 7983 | T4 | in progress | — | — | — | Resumable on Drive |
| 2025-… | `inside_quickstart` | `coqa_opt67b_sequential.yaml` | sequential | 10 | 5 | T4 | smoke | — | — | — | Env sanity |

## Notes

- **Status** column: `smoke` | `in progress` | `done` | `failed` | `aborted`.
- **AUROC (R)** = ROUGE-L; **AUROC (S)** = semantic similarity.
- Failures should include a short log line pointing at the cause (OOM, model download, `run_signature` mismatch, etc.).

## Known issues

- **T4 OOM in batched mode with K=10.** Use sequential mode, or reduce
  `max_new_tokens` to 128, or split the run by `n_examples` and resume.
- **Drive disconnects.** Re-run the *Run (resumable)* cell; the runner
  truncates to the last committed offset automatically.
- **`run_signature` mismatch after editing a config.** Change
  `experiment.name` (or `run_dir`) instead of editing an existing
  config — this preserves the old run.
