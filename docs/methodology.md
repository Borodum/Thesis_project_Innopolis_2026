# Methodology

This document describes the algorithms, conventions and design decisions behind the reproduction and extension experiments. All numbers quoted from INSIDE are from Chen et al., ICLR 2024.

## 1. Problem setup

Given a model `M`, a prompt `p` (built from the CoQA story + question) and a reference answer `a_ref`, we produce:

- **one greedy answer** `r_g` — used only to define the correctness label.
- **K sampled answers** `r_1, …, r_K` — used to compute the hallucination score.

We define a scalar **score** `s(p)` with the convention:

> **higher `s(p)` ⇒ higher probability of hallucination.**

Detection quality is measured by treating `s(p)` as a ranking of questions and comparing it to a binary correctness label derived from `r_g`.

## 2. EigenScore (INSIDE)

Let `h_i ∈ ℝ^d` be the hidden-state embedding of the last generated token of `r_i`, taken at a fixed transformer layer `ℓ` and a fixed generation timestep `t` (see §2.2). Stack them as `X ∈ ℝ^{K × d}` and center each embedding by the mean across samples:

```
X̃ = X - 1_K μ^T, μ = (1/K) Σ_i h_i
```

The authors' `metric.py` (and the paper's Eq. for `Σ = Z^T J_d Z`) forms the covariance **across samples**, i.e. the `K × K` Gram matrix of the centered embeddings, not the `d × d` feature covariance:

```
G = (1 / (K - 1)) · X̃ X̃^T ∈ ℝ^{K × K}
Σ = G + α I_K, α = 1e-3
```

The **EigenScore** is the log-mean of the singular values of `Σ`:

```
EigenScore = (1 / K) · Σ_i log10( σ_i(Σ) )
```

In `src/scoring/eigenscore.py` this is computed as `torch.cov(X) + α·I`, where `torch.cov` on a `[K, d]` input treats rows as variables and returns the `K × K` matrix `G`. The `d × d` feature covariance has the same **nonzero** spectrum as `G` up to a constant factor, but it is a different matrix and would require `O(d²)` memory storage — so we deliberately follow the authors' `K × K` convention.

A low EigenScore corresponds to K answers whose internal representations are tightly packed — i.e. the model is **confident** in a single semantic direction. A high EigenScore corresponds to dispersed representations, which the paper correlates with hallucinations.

### 2.1. Feature Clipping (FC)

The paper proposes clipping extreme activations at the penultimate layer to reduce the variance contributed by a handful of outlier neurons. Our implementation:

1. Registers a forward hook on `model.decoder.layers[-2]` (the penultimate decoder block of `OPTForCausalLM`).
2. Keeps a FIFO memory bank of the **raw** last-position activations of shape `[N=3000, hidden]` in `float16` on CPU.
3. Once the bank is full, recomputes per-neuron percentile bounds on **every forward call** (`q = 0.002` and `1 - q = 0.998`, i.e. tails of `p = 0.2 %` each).
4. Applies clipping **only to the last token position** — the one whose activation is used to predict the next token.
5. Pushes the **unclipped** activations into the bank.

During prefill, only the last prompt position is clipped and banked, not every prompt token: the goal is to model the distribution of the activations actually used for next-token prediction, not to pollute the bank with the story tokens.

**Important caveat.** The public INSIDE repo does not ship a pluggable FC hook for current HF OPT models. Our implementation is a transparent adaptation of the method described in the paper, not a bit-exact reproduction of the authors' unpublished code. See `src/models/feature_clipping.py`.

### 2.2. Layer and timestep conventions

The original `metric.py` selects:

- **layer**: `len(hidden_states[0]) // 2` — the middle transformer block.
- **timestep**: `num_tokens - 2` where `num_tokens = count(ids > 2) + 1` — effectively the second-to-last decoding step.

Both are exposed as `scoring.layer` and `scoring.timestep` in the config. The default reproduces the paper's convention; `layer` can be overridden for RQ2.

## 3. Correctness labels

For each question we compute **two independent correctness signals** from the **greedy** answer `r_g` vs. the reference `a_ref`. They are reported separately, mirroring the two AUROC columns of INSIDE (Table 1):

| Signal | Definition | Threshold |
|---|---|---|
| `correct_rouge` | `rougeL.fmeasure(r_g, a_ref) > 0.5` (stemmed) | 0.5 |
| `correct_semantic` | `cosine(emb(r_g), emb(a_ref)) > 0.9` using `sentence-transformers/nli-roberta-large` | 0.9 |

The two labels are **not** combined into a single OR criterion for the main tables. Each is used with its own AUROC / PCC calculation:

- `AUROC(rouge)` uses `1 - correct_rouge` as the hallucination label.
- `AUROC(semantic)` uses `1 - correct_semantic` as the hallucination label.
- The paper's target `PCC = 0.456` refers to the **semantic** correctness measure; the ROUGE-L PCC has its own baseline in the paper's tables and is not automatically expected to match 0.456.

An alternative "either" rule `c = 1[ROUGE-L > 0.5 OR semantic > 0.9]` is available in the code as a diagnostic but is not used for the main reproduction tables.

## 4. Metrics

### 4.1. AUROC

Given the hallucination label `h_i ∈ {0, 1}` and score `s_i`, AUROC is

```
AUROC = P( s_pos > s_neg ) + 0.5 · P( s_pos = s_neg )
```

computed with `sklearn.metrics.roc_auc_score(h, s)`.

### 4.2. PCC

Pearson correlation between the **negated** EigenScore and the **continuous** correctness score (ROUGE-L or cosine similarity):

```
PCC = corr(-s, correctness_score)
```

The negation aligns the sign with the paper, which reports `PCC > 0`.

## 5. Output-level baselines (RQ3)

Three output-level signals, each producing a scalar per question:

| Signal | Definition | Direction |
|---|---|---|
| Token entropy | `mean_t H(softmax(logits_t))` along generated tokens | higher ⇒ more uncertain |
| Sequence log-probability | `-Σ_t log softmax(logits_t)[y_t]` for generated tokens, averaged over K samples | higher ⇒ less likely |
| Self-consistency | `1 - freq_mode / K` (fraction of samples disagreeing with the mode) | higher ⇒ more disagreement |

The output-level baselines require `generation.return_scores = True`, which the runner sets automatically when the selected scorer declares `requires_scores = True`.

## 6. Deviations from the paper

Explicit list, to be reported in the thesis:

1. **FC hook** is a transparent HF/OPT adaptation, not a bit-exact reproduction of the authors' (unpublished) hook. See `src/models/feature_clipping.py`.
2. **Sequential generation mode** (Colab low-memory path) updates the FC bank and consumes RNG in a different order than the authors' batched generation; results are therefore **not bit-identical** to `batched` mode. Both are provided.
3. **Prompt truncation** matches the model context window (`max_position_embeddings - max_new_tokens`), preserving the question tail. The original repo hard-caps at ~1.5 K tokens.
4. **Layer selection** for RQ2 sweeps over `range(0, num_hidden_layers, stride)`; the paper evaluates only the middle layer. Both conventions are supported.

## 7. Reproducibility checklist

A run is reproducible if all of the following are recorded (they are, in `run_config.json` and `checkpoint_meta.json`):

- Model checkpoint (`facebook/opt-6.7b` + exact HF revision, if pinned).
- `transformers` / `torch` versions.
- All generation parameters.
- Feature Clipping parameters (`N`, `p`, target layer).
- RNG seed and full RNG state at every checkpoint.
- SHA-256 `run_signature` of the full config (path fields excluded).
- Versioned `*_state_*.pt` for the FC bank.

## References

See `README.md` § References.
