"""Response sampling: batched and sequential, with optional hidden states/scores."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from src.config import GenerationSettings


@dataclass
class GenerationOutput:
    texts: List[str]
    ids_per_sample: List[torch.Tensor]
    stop_reasons: List[str]
    # Hidden states per sample: each entry is a tuple-over-steps of
    # tuple-over-layers of tensors [1, seq, hidden]. In batched mode the
    # tensors are views into shared storage; in sequential mode they are
    # independent tuples.
    hidden_states_per_sample: Optional[List[list]] = None
    # Optional per-sample logit tensors of shape [num_steps, vocab] for
    # output-level scorers.
    scores_per_sample: Optional[List[torch.Tensor]] = None


class ResponseSampler:
    def __init__(
        self,
        model,
        tokenizer,
        settings: GenerationSettings,
        generation_kwargs: Dict[str, Any],
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        self.gen_kwargs = generation_kwargs  # eos_token_id, bad_words_ids, pad_token_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def sample(self, prompt: str) -> GenerationOutput:
        if self.settings.mode == "batched":
            return self._sample_batched(prompt)
        if self.settings.mode == "sequential":
            return self._sample_sequential(prompt)
        raise ValueError(f"Unknown generation mode: {self.settings.mode!r}")

    @torch.inference_mode()
    def sample_greedy(self, prompt: str) -> str:
        inputs = self._prepare(prompt)
        input_len = inputs["input_ids"].shape[1]
        output = self.model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=self.settings.max_new_tokens,
            use_cache=True,
            **self.gen_kwargs,
        )
        generated = output[0, input_len:].detach().cpu()
        return self.tokenizer.decode(generated.tolist(), skip_special_tokens=True)

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------

    def _sample_batched(self, prompt: str) -> GenerationOutput:
        inputs = self._prepare(prompt)
        input_len = inputs["input_ids"].shape[1]

        output = self.model.generate(
            **inputs,
            do_sample=True,
            num_beams=1,
            num_return_sequences=self.settings.k_generations,
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
            top_k=self.settings.top_k,
            max_new_tokens=self.settings.max_new_tokens,
            return_dict_in_generate=True,
            output_hidden_states=True,
            output_scores=self.settings.return_scores,
            use_cache=True,
            **self.gen_kwargs,
        )

        all_ids = output.sequences[:, input_len:].detach().cpu()
        texts, ids_list, stop_reasons = self._decode_and_trim(all_ids)

        hidden_per_sample = None
        if output.hidden_states is not None:
            hidden_per_sample = [
                [
                    tuple(layer[i : i + 1] for layer in step)
                    for step in output.hidden_states
                ]
                for i in range(all_ids.shape[0])
            ]

        scores_per_sample = None
        if self.settings.return_scores and output.scores is not None:
            # output.scores: tuple over steps of [batch, vocab].
            scores_per_sample = [
                torch.stack([s[i].detach().cpu() for s in output.scores])
                for i in range(all_ids.shape[0])
            ]

        return GenerationOutput(
            texts=texts,
            ids_per_sample=ids_list,
            stop_reasons=stop_reasons,
            hidden_states_per_sample=hidden_per_sample,
            scores_per_sample=scores_per_sample,
        )

    def _sample_sequential(self, prompt: str) -> GenerationOutput:
        texts, ids_list, stop_reasons = [], [], []
        hidden_per_sample: List[list] = []
        scores_per_sample: List[torch.Tensor] = [] if self.settings.return_scores else None

        for _ in range(self.settings.k_generations):
            inputs = self._prepare(prompt)
            input_len = inputs["input_ids"].shape[1]

            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                top_k=self.settings.top_k,
                max_new_tokens=self.settings.max_new_tokens,
                return_dict_in_generate=True,
                output_hidden_states=True,
                output_scores=self.settings.return_scores,
                use_cache=True,
                **self.gen_kwargs,
            )

            ids = output.sequences[0, input_len:].detach().cpu()
            text, reason = self._decode_one(ids)
            texts.append(text)
            ids_list.append(ids)
            stop_reasons.append(reason)

            hidden_per_sample.append(output.hidden_states)
            if scores_per_sample is not None:
                scores_per_sample.append(
                    torch.stack([s[0].detach().cpu() for s in output.scores])
                )

            del output
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return GenerationOutput(
            texts=texts,
            ids_per_sample=ids_list,
            stop_reasons=stop_reasons,
            hidden_states_per_sample=hidden_per_sample,
            scores_per_sample=scores_per_sample,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _prepare(self, prompt: str) -> Dict[str, torch.Tensor]:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        max_positions = int(getattr(self.model.config, "max_position_embeddings", 2048))
        max_input_len = max_positions - self.settings.max_new_tokens
        if max_input_len < 1:
            raise ValueError("max_new_tokens exceeds the model context limit.")

        if inputs["input_ids"].shape[1] > max_input_len:
            inputs = {
                k: v[:, -max_input_len:] for k, v in inputs.items()
            }
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def _decode_and_trim(self, all_ids: torch.Tensor):
        texts, ids_list, reasons = [], [], []
        for seq in all_ids:
            text, reason = self._decode_one(seq)
            texts.append(text)
            ids_list.append(seq)
            reasons.append(reason)
        return texts, ids_list, reasons

    def _decode_one(self, ids: torch.Tensor) -> tuple[str, str]:
        eos_ids = set(int(x) for x in self.gen_kwargs["eos_token_id"])
        ids_py = ids.tolist()

        stop_at = next((j for j, t in enumerate(ids_py) if int(t) in eos_ids), None)
        if stop_at is not None:
            trimmed = ids[: stop_at + 1].clone()
            reason = "configured_eos"
        else:
            trimmed = ids.clone()
            reason = (
                "max_new_tokens"
                if len(trimmed) >= self.settings.max_new_tokens
                else "other_or_blocked_framing"
            )

        # Replace tensor in place to keep pipeline consistent.
        ids.copy_(trimmed)
        return (
            self.tokenizer.decode(trimmed.tolist(), skip_special_tokens=True),
            reason,
        )
