# Notebooks

Colab-ready notebooks. Each is a thin wrapper around the library in
`src/` — if you want to change behaviour, edit `src/` and re-run the
notebook (or regenerate notebooks with `python scripts/make_notebooks.py`).

| Notebook | Purpose | Expected runtime |
|---|---|---|
| `00_quickstart.ipynb` | Minimal end-to-end on 5 CoQA questions. Verifies the environment. | ~10 min |
| `01_reproduce_inside_coqa_opt67b.ipynb` | Full INSIDE reproduction (7,983 QA pairs). Resumable. | ~1–3 days |
| `02_layer_wise_analysis.ipynb` | RQ2: per-layer AUROC sweep on a subset. | ~2–6 h (N=50) |
| `03_baselines_comparison.ipynb` | RQ3 + RQ4: EigenScore vs. entropy / log-prob / self-consistency; K-sweep. | ~2–4 h (N=100) |

## Running on Colab

1. Upload / open the notebook in Colab.
2. **Runtime → Change runtime type → GPU** (T4 is enough for the
   sequential mode; A100 recommended for `batched`).
3. Replace `<YOUR_USERNAME>` in the setup cell with your GitHub username.
4. Run all cells.

Notebooks mount Google Drive at `/content/drive`. Change paths only if
you really need to — the runner is designed to resume from Drive
between Colab sessions.

## Changing an experiment

Edit the YAML under `configs/experiments/`, or override fields in the
notebook after loading:

```python
cfg = load_config("configs/experiments/coqa_opt67b_sequential.yaml")
cfg.data.n_examples = 500
cfg.generation.k_generations = 5
cfg.experiment.run_dir = "/content/drive/MyDrive/my_run"
```

## Regenerating notebooks

The `.ipynb` files are generated artifacts. Edit
`scripts/make_notebooks.py` (cell content is readable Python) and re-run:

```bash
python scripts/make_notebooks.py
```
