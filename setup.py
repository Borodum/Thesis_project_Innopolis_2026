from setuptools import setup, find_packages

setup(
    name="inside-hallucination-detection",
    version="0.1.0",
    description="INSIDE reproduction + layer-wise analysis for LLM hallucination detection",
    packages=find_packages(exclude=("tests", "notebooks", "scripts")),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1",
        "numpy>=1.24,<3",
        "pandas>=2.0",
        "scipy>=1.10",
        "pyyaml>=6.0",
        "tqdm>=4.66",
        "transformers>=4.45,<5",
        "datasets>=2.20",
        "accelerate>=0.34",
        "huggingface_hub>=0.24",
        "sentencepiece>=0.2.0",
        "scikit-learn>=1.4",
        "rouge-score>=0.1.2",
        "sentence-transformers==3.1.1",
    ],
)
