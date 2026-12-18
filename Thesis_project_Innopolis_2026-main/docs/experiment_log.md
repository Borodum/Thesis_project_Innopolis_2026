# Experiment Log

One row per launch. Update by hand after each Colab session.
Rows are ordered newest first.

## Table of runs

| Date | Run name | Config | Mode | K | N | GPU | Status | AUROC (R) | AUROC (S) | PCC | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | `inside_coqa_opt67b_full_fc_batched_v1` | `coqa_opt67b_batched.yaml` | batched | 10 | 7983 | — | planned | — | — | — | Full run; start only after smoke test |
| — | `inside_coqa_opt67b_full_fc_seq_smoke100_v1` | `coqa_opt67b_sequential.yaml` | sequential | 10 | 100 | — | planned | — | — | — | Sequential is limited to smoke testing |

## Notes

- **Status** column: `smoke` | `in progress` | `done` | `failed` | `aborted`.
- **AUROC (R)** = ROUGE-L; **AUROC (S)** = semantic similarity.
- Failures should include a short log line pointing at the cause (OOM, model download, `run_signature` mismatch, etc.).

## Known issues

- **Batch OOM.** A T4 may not have enough VRAM for OPT-6.7B plus a 10-way KV cache at `max_new_tokens=256`. For a paper-comparable full run, prefer a stronger GPU rather than silently changing K or the token limit. Use sequential mode only for the 100-question smoke test.
- **Drive disconnects.** Re-run the *Run (resumable)* cell; the runner
  truncates to the last committed offset automatically.
- **`run_signature` mismatch after editing a config.** Change
  `experiment.name` (or `run_dir`) instead of editing an existing
  config — this preserves the old run.


## 100-question pilot (pre-final pipeline)

Previously reported by the researcher for `facebook/opt-6.7b` on the first 100 CoQA QA pairs with K=10, temperature=0.5, top_p=0.99, top_k=5, alpha=1e-3:

- ROUGE-L: 38 correct / 62 labelled incorrect, AUROC 0.809423, PCC 0.483894.
- Semantic similarity: 40 correct / 60 labelled incorrect, AUROC 0.786667, PCC 0.480648.

These values were produced before the final low-retention selected-layer capture and FC refresh-interval updates. They are a historical pilot, not validation of the final full-run implementation and should not be directly presented as the final reproduction result.
