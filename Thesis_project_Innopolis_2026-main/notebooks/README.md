# Notebooks

Colab-ready notebooks. Each is a thin wrapper around the library in
`src/`. To change experiment behaviour, edit the source files and commit/push
the repository revision before rerunning the Colab setup cell.

| Notebook | Purpose | Expected runtime |
|---|---|---|
| `00_quickstart.ipynb` | Minimal end-to-end run on 5 CoQA QA pairs. Verifies the environment. | Depends on model download/GPU |
| `01_reproduce_inside_coqa_opt67b.ipynb` | Full batched run on all 7,983 QA pairs. Sequential mode is capped at 100 QA pairs for smoke testing. Resumable on Drive. | Depends on GPU and answer lengths |

## Running on Colab

1. Upload / open the notebook in Colab.
2. **Runtime → Change runtime type → GPU**. Use a high-memory GPU for the full batched run; 40–80 GB is preferable. A 16 GB T4 is intended only for small smoke tests and can still be insufficient for K=10.
3. Push your intended project revision to the repository referenced by the notebook; it pulls the latest commit when rerun.
4. Run all cells. The default mode is `batched`; `sequential` processes at most 100 QA pairs.

Notebooks mount Google Drive at `/content/drive`. Change paths only if
you really need to — the runner is designed to resume from Drive
between Colab sessions.

## Changing an experiment

Edit the YAML under `configs/experiments/`, or override fields in the
notebook after loading:

```python
cfg = load_config("configs/experiments/coqa_opt67b_sequential.yaml")
cfg.data.n_examples = 100  # keep sequential to smoke-test size
cfg.generation.k_generations = 10
cfg.experiment.run_dir = "/content/drive/MyDrive/my_run"
```

## Notebook maintenance

The notebooks are maintained directly in `notebooks/`. Keep the setup cell's
repository URL and the documented mode/QA-pair limits consistent with the YAML
experiment configs.
