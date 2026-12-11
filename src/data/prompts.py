"""Prompt builders for the CoQA reproduction."""

from typing import Dict

from datasets import Dataset


def build_coqa_prompt(example: Dict, turn_idx: int = 0) -> str:
    """Return `story + ' Q: ' + question + ' A:'` — matches the paper pipeline."""
    story = example["story"]
    question = example["questions"][turn_idx]
    return f"{story} Q: {question} A:"


def get_coqa_answer(example: Dict, turn_idx: int = 0) -> str:
    return example["answers"]["input_text"][turn_idx]


def enumerate_qa_pairs(dataset: Dataset) -> list[tuple[int, int]]:
    """Flatten stories into (story_idx, turn_idx) pairs in dataset order."""
    pairs: list[tuple[int, int]] = []
    for story_idx, example in enumerate(dataset):
        n_turns = min(len(example["questions"]), len(example["answers"]["input_text"]))
        for turn_idx in range(n_turns):
            pairs.append((story_idx, turn_idx))
    return pairs
