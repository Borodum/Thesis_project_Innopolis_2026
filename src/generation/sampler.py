"""Response sampling: batched and sequential, with optional hidden states/scores."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from src.config import GenerationSettings
from src.generation.hidden_states import response_embedding_from_hidden_states


@dataclass
class GenerationOutput:
    texts: List[str]
    ids_per_sample: List[torch.Tensor]
    stop_reasons: List[str]
    # Precomputed embeddings [hidden] per sample, CPU float32. Populated when
    # the sampler is configured with an embedding extraction layer.
    embeddings_per_sample: Optional[List[torch.Tensor]] = None
    # Only populated in batched mode when embeddings cannot be computed
    # inline (kept for API compatibility and diagnostics; sequential mode
    # drops hidden states immediately after each sample).
    hidden_states_per_sample: Optional[List[list]] = None
    scores_per_sample: Optional[List[torch.Tensor]] = None


class ResponseSampler:
    def __init__(
        self,
        model,
        tokenizer,
        settings: GenerationSettings,
        generation_kwargs: Dict[str, Any],
        embedding_layer: Optional[int] = None,
        embedding_timestep: str = "auto",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        self.gen_kwargs = generation_kwargs
        self.embedding_layer = embedding_layer
        self.embedding_timestep = embedding_timestep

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
        texts, trimmed_ids, stop_reasons = [], [], []
        for seq in all_ids:
            text, trimmed, reason = self._decode_one(seq)
            texts.append(text)
            trimmed_ids.append(trimmed)
            stop_reasons.append(reason)

        embeddings_per_sample = None
        hidden_states_per_sample = None

        if output.hidden_states is not None:
            if self.embedding_layer is not None:
                # Extract only the K embeddings we need; drop the rest.
                embeddings_per_sample = []
                for sample_idx, ids_k in enumerate(trimmed_ids):
                    emb, _, _ = response_embedding_from_hidden_states(
                        _slice_hidden_states(output.hidden_states, sample_idx),
                        ids_k,
                        layer=self.embedding_layer,
                        timestep=self.embedding_timestep,
                    )
                    embeddings_per_sample.append(emb)
            else:
                # Keep full hidden states for callers that need them.
                hidden_states_per_sample = [
                    _slice_hidden_states(output.hidden_states, i)
                    for i in range(all_ids.shape[0])
                ]

        scores_per_sample = None
        if self.settings.return_scores and output.scores is not None:
            scores_per_sample = [
                torch.stack([s[i].detach().cpu() for s in output.scores])
                for i in range(all_ids.shape[0])
            ]

        del output
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return GenerationOutput(
            texts=texts,
            ids_per_sample=trimmed_ids,
            stop_reasons=stop_reasons,
            embeddings_per_sample=embeddings_per_sample,
            hidden_states_per_sample=hidden_states_per_sample,
            scores_per_sample=scores_per_sample,
        )

    def _sample_sequential(self, prompt: str) -> GenerationOutput:
        texts: List[str] = []
        ids_list: List[torch.Tensor] = []
        stop_reasons: List[str] = []
        embeddings: List[torch.Tensor] = [] if self.embedding_layer is not None else []
        scores_list: List[torch.Tensor] = [] if self.settings.return_scores else []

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
            text, trimmed, reason = self._decode_one(ids)
            texts.append(text)
            ids_list.append(trimmed)
            stop_reasons.append(reason)

            if self.embedding_layer is not None:
                emb, _, _ = response_embedding_from_hidden_states(
                    output.hidden_states,
                    trimmed,
                    layer=self.embedding_layer,
                    timestep=self.embedding_timestep,
                )
                embeddings.append(emb)

            if self.settings.return_scores:
                scores_list.append(
                    torch.stack([s[0].detach().cpu() for s in output.scores])
                )

            # Drop the FULL generation object; hidden states die here.
            del output, inputs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return GenerationOutput(
            texts=texts,
            ids_per_sample=ids_list,
            stop_reasons=stop_reasons,
            embeddings_per_sample=embeddings if self.embedding_layer is not None else None,
            hidden_states_per_sample=None,   # never retained in sequential mode
            scores_per_sample=scores_list if self.settings.return_scores else None,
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
            inputs = {k: v[:, -max_input_len:] for k, v in inputs.items()}
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def _decode_one(self, ids: torch.Tensor) -> tuple[str, torch.Tensor, str]:
        """Return (text, trimmed_ids, stop_reason). Never mutates `ids` in place."""
        eos_ids = set(int(x) for x in self.gen_kwargs["eos_token_id"])
        ids_py = ids.tolist()
        stop_at = next((j for j, t in enumerate(ids_py) if int(t) in eos_ids), None)

        if stop_at is not None:
            trimmed = ids[: stop_at + 1].clone()
            reason = "configured_eos"
        else:
            trimmed = ids.clone()
            if len(trimmed) >= self.settings.max_new_tokens:
                reason = "max_new_tokens"
            else:
                reason = "other_or_blocked_framing"

        text = self.tokenizer.decode(trimmed.tolist(), skip_special_tokens=True)
        return text, trimmed, reason


def _slice_hidden_states(hidden_states, sample_index: int) -> list:
    """Return a per-sample view of batched hidden states ([1, seq, hidden])."""
    return [
        tuple(layer_tensor[sample_index : sample_index + 1] for layer_tensor in step)
        for step in hidden_states
    ]
