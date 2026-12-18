# Pre-GPU validation

This checklist is intended for a CPU-only development machine. It validates Python syntax, configuration/API consistency, Feature Clipping behavior, model-revision pinning (with a mocked Hugging Face loader), and checkpoint serialization without downloading OPT-6.7B or allocating GPU memory.

## CPU checks

Run from the repository root:

```bash
python -m compileall -q src scripts tests
pytest -q tests/test_config.py tests/test_feature_clipping.py \
  tests/test_model_loader.py tests/test_checkpointing.py \
  tests/test_sampler.py tests/test_scoring.py
```

The full suite also includes `tests/test_metrics.py`; run `pytest -q` after installing the complete `requirements.txt` (including `rouge-score`).

## What these checks do not prove

CPU tests do not establish that the 6.7B model fits on a particular GPU, that a specific Transformers/Accelerate combination exposes the expected OPT module outputs, or that batched generation is numerically/operationally stable on that GPU. Those require a short Colab GPU run. A Colab T4 is useful for loading and a small functional test, but may be too small for the full batched configuration.

## Colab GPU smoke test

After CPU checks pass, enable a Colab GPU and inspect `nvidia-smi`. Then run a small sequential smoke test (for example 2–5 questions) to validate model loading and hook integration. If memory permits, run a separate 10–20 question batched test, because the production run uses `generation.mode: batched`. Do not treat a sequential smoke test as validation of the batched path.
