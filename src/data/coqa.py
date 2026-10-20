"""CoQA dataset loader."""

from dataclasses import dataclass
from typing import Optional

from datasets import Dataset, load_dataset

from src.data.prompts import enumerate_qa_pairs


@dataclass
class CoQAData:
    dataset: Dataset
    qa_pairs: list[tuple[int, int]]

    @property
    def n_stories(self) -> int:
        return len(self.dataset)

    @property
    def n_pairs(self) -> int:
        return len(self.qa_pairs)

    def story(self, story_idx: int):
        return self.dataset[story_idx]


def load_coqa(
    dataset_id: str = "stanfordnlp/coqa",
    split: str = "validation",
    n_examples: Optional[int] = None,
) -> CoQAData:
    dataset = load_dataset(dataset_id, split=split)
    pairs = enumerate_qa_pairs(dataset)
    if n_examples is not None:
        pairs = pairs[: int(n_examples)]
    return CoQAData(dataset=dataset, qa_pairs=pairs)
