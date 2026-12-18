# INSIDE-H: Hallucination Detection via Internal States

Reproduction and extension of **INSIDE** (Chen et al., ICLR 2024) for hallucination detection in LLM-generated answers, with a layer-wise analysis of internal representations and a comparative evaluation against output-level uncertainty measures. The repository is designed as a flexible pipeline that can be extended with alternative scorers (e.g. **LLM-Check**, Sriraman et al., NeurIPS 2024).

---

## Overview

Large Language Models produce fluent but sometimes factually incorrect answers (hallucinations). Output-level signals (token probabilities, self-consistency) do not fully capture the semantic information encoded in the model's internal hidden states.

This project:

1. **Reproduces** the INSIDE pipeline on `facebook/opt-6.7b` with CoQA development set.
2. **Extends** it with a layer-wise analysis to find the earliest transformer layer whose internal representations yield a reliable hallucination signal.
3. **Compares** internal-state scores with output-level baselines (token entropy, sequence log-probability, self-consistency).
4. **Analyzes robustness** to the number of sampled responses `K`, generation settings and evaluation data size.

## Research Questions

- **RQ1 (reproduction).** How effectively can EigenScore detect factual errors in LLM answers when the original approach is reproduced on CoQA?
- **RQ2 (primary extension).** What is the earliest transformer layer whose internal representations give a reliable hallucination signal?
- **RQ3 (comparison).** Do internal-state signals provide complementary information to output-level uncertainty measures?
- **RQ4 (robustness).** How sensitive is detection performance to `K`, generation settings, and evaluation data size?

## Target Values

Table 1 of INSIDE (OPT-6.7B / CoQA / EigenScore with Feature Clipping):

| Metric | Value |
|---|---|
| AUROC, semantic similarity (`AUC_s`) | **0.765** |
| AUROC, ROUGE-L (`AUC_r`) | **0.775** |
| PCC | **0.456** |

FC ablation (Table 2 of INSIDE):

| Setting | `AUC_s` | PCC |
|---|---|---|
| without FC | 0.753 | 0.431 |
| with FC | 0.765 | 0.456 |

- CoQA dev: **7,983 QA pairs**.
- Correctness labels (greedy answer) are evaluated independently: ROUGE-L F-measure `> 0.5` and cosine similarity with `sentence-transformers/nli-roberta-large` `> 0.9`.

## Installation

Python ≥ 3.10 and a compatible PyTorch/CUDA installation are required. For the full batched run (`K=10`, `max_new_tokens=256`), use a GPU with substantial VRAM; 24 GB is a more realistic starting point and 40–80 GB is preferable. A 16 GB T4 can still OOM depending on prompt lengths and Transformers/Accelerate versions.

```bash
git clone https://github.com/Borodum/Thesis_project_Innopolis_2026.git
cd Thesis_project_Innopolis_2026
pip install -r requirements.txt
pip install -e .
```

For Google Colab:

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/Borodum/Thesis_project_Innopolis_2026.git
%cd Thesis_project_Innopolis_2026
!pip install -r requirements.txt
!pip install -e .
```

## Quick Start

Run the full reproduction on CoQA with `facebook/opt-6.7b`:

```bash
bash run.sh                    # uses configs/experiments/coqa_opt67b_batched.yaml
```

Or via the Python entry point:

```bash
python scripts/run_experiment.py --config configs/experiments/coqa_opt67b_batched.yaml
```

To analyze an existing run:

```bash
python scripts/analyze_results.py --run-dir /content/drive/MyDrive/inside_coqa_opt67b_full_fc
```

## Data

- **CoQA** (`stanfordnlp/coqa`, `validation` split — the paper's development set).
- Expected: 7,983 QA pairs across 500 stories.
- Downloaded automatically by `datasets.load_dataset(...)`.

## Model

- **`facebook/opt-6.7b`** loaded in `float16` with `device_map="auto"`.
- `model.revision` may be set to an exact Hugging Face commit. When it is `null`, the loader resolves the current repository revision once and loads both tokenizer and weights from that same commit; the resolved commit is recorded in `run_config.json` and included in the run signature.
- `max_memory: null` lets Accelerate use detected device capacity. Set an explicit integer-keyed map only when you need to constrain GPU/CPU memory.
- Offload folder: `./offload` relative to the repository working directory.
- The full run uses **batched** generation; a 100-question **sequential** smoke test is available via `configs/experiments/coqa_opt67b_sequential.yaml`. Do not use sequential for the full dataset unless runtime is not a concern.

## Experimental Setup

Parameters used for the main reproduction:

| Parameter | Value |
|---|---|
| Model | `facebook/opt-6.7b` |
| Dataset | CoQA validation (7,983 QA) |
| `K_GENERATIONS` | 10 |
| `MAX_NEW_TOKENS` | 256 |
| `TEMPERATURE` | 0.5 |
| `TOP_P` | 0.99 |
| `TOP_K` | 5 |
| `ALPHA` (EigenScore covariance regularizer) | 1e-3 |
| `SEED` | 2026 |
| Feature Clipping | enabled |
| FC memory bank `N` | 3000 |
| FC percentile `p` | 0.2 % (quantiles 0.002 / 0.998) |
| Checkpoint every | 25 questions |

**EigenScore.** Computed over embeddings of the **last generated token** at the **middle layer**, following the authors' `metric.py` convention (`selected_layer = len(hidden_states[0]) // 2`, timestep index `num_tokens - 2`).

## Feature Clipping (FC) — Implementation Notes

The public `pipeline/generate.py` from the original repo does not ship a ready-to-plug FC hook for current HF OPT models. Our implementation is a **transparent adaptation** of the method described in the paper, not a bit-exact reproduction of the authors' unpublished FC code:

- Hook on `model.decoder.layers[-2]` (output of the penultimate decoder block, resolved from `OPTForCausalLM`).
- Rolling FIFO memory bank of **raw last-position activations** (`capacity = 3000`).
- Thresholds refreshed at the configured interval after the bank is full, and at question boundaries.
- Clipping applied only to the **last position** used for next-token prediction.
- During prefill: only the last prompt position is banked (not all prompt tokens), to avoid contaminating the bank with long stories.
- No clipping until the bank contains 3000 rows (warm-up).
- For throughput, the default refresh interval is 16 hook calls after the bank is full, with an additional refresh at question boundaries. The interval counter is included in checkpoints. Set `bounds_refresh_interval: 1` for the closest per-forward update convention in a paper-fidelity run; these settings are not methodologically identical.

## Generation Modes

Two modes are supported (both produce identical correctness labels; the sampled responses differ due to RNG ordering):

| Mode | Description | Trade-off |
|---|---|---|
| `batched` | `K` responses in **one** `model.generate(..., num_return_sequences=K)` call. Only the selected-layer vector at each generation step is retained; the full `output_hidden_states` history is disabled. | Recommended for the full run on a GPU with adequate VRAM; the K-way KV cache still raises peak memory. |
| `sequential` | `K` separate `generate()` calls, one selected-layer vector captured per step, and the full generation output is freed after each sample. | Use for a 100-question smoke test or low-memory debugging; much slower for all CoQA. FC bank updates and RNG consume in a different order, so results are **not bit-identical** to `batched`. |

Choose via `configs/experiments/coqa_opt67b_{batched,sequential}.yaml`.

## Checkpointing and Resume

Long runs are resumable on Google Drive:

- Results written to `question_results.jsonl` (one JSON object per completed question).
- Every `CHECKPOINT_EVERY` questions the run saves:
  - `checkpoint_meta.json` — commit pointer with byte offset + completed count.
  - `<run>_state_XXXXX.pt` — FC memory bank + Python/NumPy/Torch RNG states.
- On restart the notebook/script **truncates** the JSONL to the last committed offset, restores FC/RNG, and skips already-completed `question_id`s.
- A SHA-256 `run_signature` is stored in `run_config.json` to refuse silent mixing of different configs.

## Outputs

| File | Content |
|---|---|
| `question_results.jsonl` | Canonical per-question results (used for resume). |
| `checkpoint_meta.json` + `*_state_*.pt` | Commit pointer + FC/RNG state. |
| `question_results_summary.csv` | Tabular export (no responses). |
| `question_results_with_responses.jsonl` | Full table with every sampled response. |
| `final_metrics.json` | AUROC / PCC + deltas vs. the paper. |
| `run_config.json` | Full config + run signature. |

## Metrics

| Metric | Definition |
|---|---|
| `AUROC` (semantic) | ROC-AUC with label = `1[cosine_similarity(greedy, reference) ≤ 0.9]` |
| `AUROC` (ROUGE-L) | ROC-AUC with label = `1[ROUGE-L F ≤ 0.5]` |
| `PCC` | Pearson correlation between `−EigenScore` and the correctness score |

Correctness label uses the **greedy** answer (no sampling), as in the original pipeline.

## Repository Layout

```
configs/           YAML configs (default + per-experiment)
notebooks/         Colab-ready notebooks (thin wrappers around src/)
src/
  config.py        Pydantic-style dataclass for all hyperparameters
  data/            Dataset loaders and prompt builders
  models/          HF model loader + FeatureClippingHook
  generation/      Response sampling + hidden-state extraction
  scoring/         Base scorer + EigenScore + output-level baselines
  evaluation/      Correctness labels and AUROC/PCC
  checkpointing/   Atomic JSONL + state checkpointing
  pipeline/        End-to-end experiment runner
scripts/           CLI entry points
tests/             Unit tests (no GPU required)
docs/              proposal.md, methodology.md, experiment_log.md
data/              Local cache (.gitignore'd)
```

## Notebooks

- `00_quickstart.ipynb` — minimal end-to-end on 5 questions.
- `01_reproduce_inside_coqa_opt67b.ipynb` — full reproduction (thin wrapper around `src/pipeline/runner.py`).
- `02_layer_wise_analysis.ipynb` — RQ2 (planned).
- `03_baselines_comparison.ipynb` — RQ3 + RQ4 (planned).

## Roadmap

- [x] INSIDE / EigenScore reproduction on OPT-6.7B / CoQA
- [x] Sequential and batched generation modes with resumable checkpoints
- [x] Feature Clipping (rolling memory bank)
- [ ] Layer-wise analysis (RQ2)
- [ ] Output-level baselines: token entropy, sequence log-prob, self-consistency (RQ3)
- [ ] Robustness sweep: `K`, generation params, data size (RQ4)
- [ ] LLM-Check-style scorer (Sriraman et al., NeurIPS 2024)
- [ ] Multi-model / multi-dataset support (LLaMA, Mistral, TriviaQA, SQuAD)

## References

1. Chen, C., Liu, K., Chen, Z., Gu, Y., Wu, Y., Tao, M., Fu, Z., Ye, J. **INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection.** ICLR 2024. https://arxiv.org/abs/2402.03744
2. Sriraman, G. et al. **LLM-Check: Investigating Detection of Hallucinations in Large Language Models.** NeurIPS 2024.
3. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. **On Calibration of Modern Neural Networks.** ICML 2017.
4. Wang, X. et al. **Self-Consistency Improves Chain of Thought Reasoning in Language Models.** ICLR 2023.
5. Wei, J. et al. **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.** NeurIPS 2022.

Official INSIDE code: https://github.com/D2I-ai/eigenscore

## License

MIT — see `LICENSE`.
