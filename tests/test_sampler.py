import torch

from src.config import GenerationSettings
from src.generation.sampler import ResponseSampler


class _Tokenizer:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(
            str(int(token)) for token in ids
            if not (skip_special_tokens and int(token) == self.eos_token_id)
        )


def _bare_sampler(max_new_tokens=8, eos=(2, 4)):
    sampler = ResponseSampler.__new__(ResponseSampler)
    sampler.tokenizer = _Tokenizer()
    sampler.settings = GenerationSettings(
        mode="sequential", max_new_tokens=max_new_tokens
    )
    sampler.gen_kwargs = {"eos_token_id": list(eos)}
    sampler.embedding_timestep = "auto"
    return sampler


def test_decode_trims_to_first_configured_eos_without_mutating_input():
    sampler = _bare_sampler()
    ids = torch.tensor([10, 11, 4, 14])
    text, trimmed, reason = sampler._decode_one(ids)

    assert trimmed.tolist() == [10, 11, 4]
    assert reason == "configured_eos"
    assert ids.tolist() == [10, 11, 4, 14]
    assert text == "10 11 4"


def test_decode_marks_max_new_tokens():
    sampler = _bare_sampler(max_new_tokens=3, eos=(2,))
    _, trimmed, reason = sampler._decode_one(torch.tensor([10, 11, 12]))

    assert trimmed.tolist() == [10, 11, 12]
    assert reason == "max_new_tokens"


def test_extraction_accepts_authors_negative_timestep_for_very_short_answer():
    sampler = _bare_sampler()
    captured = [torch.tensor([[1.0, 2.0, 3.0]])]
    # num_tokens = count(ids > 2) + 1 = 1, so the original timestep is -1.
    embedding, step, num_tokens = sampler._extract_one_embedding(
        captured, torch.tensor([1]), sample_index=0
    )

    assert step == -1
    assert num_tokens == 1
    assert torch.equal(embedding, torch.tensor([1.0, 2.0, 3.0]))
