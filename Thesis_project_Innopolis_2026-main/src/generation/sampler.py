"""Response sampling for batched and sequential INSIDE runs.

Only one selected decoder-layer activation per generation step is retained for
EigenScore. This avoids Hugging Face's full `output_hidden_states=True` history,
which can consume several GiB for K=10 and max_new_tokens=256.
"""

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
    embeddings_per_sample: Optional[List[torch.Tensor]] = None
    hidden_states_per_sample: Optional[List[list]] = None
    scores_per_sample: Optional[List[torch.Tensor]] = None
    selected_steps: Optional[List[int]] = None
    num_tokens: Optional[List[int]] = None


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
        if embedding_layer is not None:
            self._resolve_embedding_module()  # fail early on an invalid layer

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
        text, _, _ = self._decode_one(generated)
        del output, inputs
        return text

    # ------------------------------------------------------------------
    # Batched generation: capture only one hidden vector per layer call.
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _sample_batched(self, prompt: str) -> GenerationOutput:
        inputs = self._prepare(prompt)
        input_len = inputs["input_ids"].shape[1]
        captured: List[torch.Tensor] = []
        handle = self._install_embedding_capture(captured)
        output = None
        try:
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
                output_hidden_states=False,
                output_scores=self.settings.return_scores,
                use_cache=True,
                **self.gen_kwargs,
            )
        finally:
            if handle is not None:
                handle.remove()

        all_ids = output.sequences[:, input_len:].detach().cpu()
        texts: List[str] = []
        trimmed_ids: List[torch.Tensor] = []
        reasons: List[str] = []
        for sequence in all_ids:
            text, trimmed, reason = self._decode_one(sequence)
            texts.append(text)
            trimmed_ids.append(trimmed)
            reasons.append(reason)

        embeddings, selected_steps, token_counts = self._extract_embeddings(captured, trimmed_ids)
        scores_per_sample = self._collect_scores(output, all_ids.shape[0])

        del output, inputs, all_ids, captured
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return GenerationOutput(
            texts=texts,
            ids_per_sample=trimmed_ids,
            stop_reasons=reasons,
            embeddings_per_sample=embeddings,
            hidden_states_per_sample=None,
            scores_per_sample=scores_per_sample,
            selected_steps=selected_steps,
            num_tokens=token_counts,
        )

    # ------------------------------------------------------------------
    # Sequential generation: same low-retention capture path, K calls.
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _sample_sequential(self, prompt: str) -> GenerationOutput:
        texts: List[str] = []
        ids_list: List[torch.Tensor] = []
        reasons: List[str] = []
        embeddings: List[torch.Tensor] = []
        selected_steps: List[int] = []
        token_counts: List[int] = []
        scores_list: List[torch.Tensor] = [] if self.settings.return_scores else None

        for _ in range(self.settings.k_generations):
            inputs = self._prepare(prompt)
            input_len = inputs["input_ids"].shape[1]
            captured: List[torch.Tensor] = []
            handle = self._install_embedding_capture(captured)
            output = None
            try:
                output = self.model.generate(
                    **inputs,
                    do_sample=True,
                    num_beams=1,
                    temperature=self.settings.temperature,
                    top_p=self.settings.top_p,
                    top_k=self.settings.top_k,
                    max_new_tokens=self.settings.max_new_tokens,
                    return_dict_in_generate=True,
                    output_hidden_states=False,
                    output_scores=self.settings.return_scores,
                    use_cache=True,
                    **self.gen_kwargs,
                )
            finally:
                if handle is not None:
                    handle.remove()

            generated = output.sequences[0, input_len:].detach().cpu()
            text, trimmed, reason = self._decode_one(generated)
            texts.append(text)
            ids_list.append(trimmed)
            reasons.append(reason)

            if self.embedding_layer is not None:
                emb, selected_step, n_tokens = self._extract_one_embedding(captured, trimmed, 0)
                embeddings.append(emb)
                selected_steps.append(selected_step)
                token_counts.append(n_tokens)

            if self.settings.return_scores and output.scores is not None:
                scores_list.append(
                    torch.stack([step[0].detach().float().cpu() for step in output.scores])
                )

            del output, inputs, captured, generated
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return GenerationOutput(
            texts=texts,
            ids_per_sample=ids_list,
            stop_reasons=reasons,
            embeddings_per_sample=embeddings if self.embedding_layer is not None else None,
            hidden_states_per_sample=None,
            scores_per_sample=scores_list,
            selected_steps=selected_steps if self.embedding_layer is not None else None,
            num_tokens=token_counts if self.embedding_layer is not None else None,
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
            inputs = {key: value[:, -max_input_len:] for key, value in inputs.items()}
        model_device = getattr(self.model, "device", None)
        if model_device is None or str(model_device) == "meta":
            model_device = next(self.model.parameters()).device
        return {key: value.to(model_device) for key, value in inputs.items()}

    def _eos_ids(self) -> set[int]:
        value = self.gen_kwargs.get("eos_token_id", self.tokenizer.eos_token_id)
        if value is None:
            return set()
        if isinstance(value, (tuple, list, set)):
            return {int(token) for token in value}
        return {int(value)}

    def _decode_one(self, ids: torch.Tensor) -> tuple[str, torch.Tensor, str]:
        """Trim at the first configured EOS without mutating the source tensor."""
        ids_py = ids.tolist()
        eos_ids = self._eos_ids()
        stop_at = next((j for j, token in enumerate(ids_py) if int(token) in eos_ids), None)
        if stop_at is not None:
            trimmed = ids[: stop_at + 1].clone()
            reason = "configured_eos"
        else:
            trimmed = ids.clone()
            reason = "max_new_tokens" if len(trimmed) >= self.settings.max_new_tokens else "other_or_blocked_framing"
        text = self.tokenizer.decode(trimmed.tolist(), skip_special_tokens=True).strip()
        return text, trimmed, reason

    def _resolve_embedding_module(self):
        if self.embedding_layer is None:
            return None
        decoder = getattr(getattr(self.model, "model", None), "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers is None:
            raise TypeError("Selected-layer capture currently supports OPTForCausalLM only.")
        # HF hidden_states index 0 is the embedding output; index n maps to decoder layer n-1.
        layer_index = int(self.embedding_layer)
        if layer_index < 1 or layer_index > len(layers):
            raise ValueError(
                f"scoring.layer must be between 1 and {len(layers)} for hidden-state capture; "
                f"got {layer_index}."
            )
        return layers[layer_index - 1]

    def _install_embedding_capture(self, captured: List[torch.Tensor]):
        if self.embedding_layer is None:
            return None
        module = self._resolve_embedding_module()

        def capture_hook(_module, _inputs, output):
            raw = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(raw) and raw.ndim == 3:
                # Match metric.py indexing: [sample, 0, hidden] at every generation step.
                captured.append(raw[:, 0, :].detach().clone())
            return output

        return module.register_forward_hook(capture_hook)

    def _extract_one_embedding(
        self, captured: List[torch.Tensor], ids: torch.Tensor, sample_index: int
    ) -> tuple[torch.Tensor, int, int]:
        # Matches authors' get_num_tokens(): count IDs > 2, then add one.
        num_tokens = int((ids > 2).sum().item()) + 1
        step = num_tokens - 2 if self.embedding_timestep == "auto" else int(self.embedding_timestep)
        # The authors' implementation indexes hidden_states[num_tokens - 2]
        # directly, so Python negative indexing is valid for very short answers.
        if not -len(captured) <= step < len(captured):
            raise IndexError(
                f"EigenScore timestep {step} is outside captured steps={len(captured)}; "
                f"num_tokens={num_tokens}, generated_length={len(ids)}."
            )
        activation = captured[step]
        if not 0 <= sample_index < activation.shape[0]:
            raise IndexError("Sample index outside the captured activation batch.")
        return activation[sample_index].detach().float().cpu(), step, num_tokens

    def _extract_embeddings(
        self, captured: List[torch.Tensor], ids_per_sample: List[torch.Tensor]
    ) -> tuple[Optional[List[torch.Tensor]], Optional[List[int]], Optional[List[int]]]:
        if self.embedding_layer is None:
            return None, None, None
        if len(captured) == 0:
            raise RuntimeError("No selected-layer activations were captured during generation.")
        embeddings, steps, counts = [], [], []
        for sample_index, ids in enumerate(ids_per_sample):
            emb, step, num_tokens = self._extract_one_embedding(captured, ids, sample_index)
            embeddings.append(emb)
            steps.append(int(step))
            counts.append(int(num_tokens))
        return embeddings, steps, counts

    def _collect_scores(self, output, batch_size: int) -> Optional[List[torch.Tensor]]:
        if not self.settings.return_scores or getattr(output, "scores", None) is None:
            return None
        return [
            torch.stack([step[index].detach().float().cpu() for step in output.scores])
            for index in range(batch_size)
        ]
