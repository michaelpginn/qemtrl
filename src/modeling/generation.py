"""Generation utilities for sampling and greedy decoding."""

from __future__ import annotations

import logging
from typing import Any, NotRequired, TypedDict

import torch

from src.config import ExperimentConfig
from src.modeling.mem_profile import log_mem

logger = logging.getLogger(__name__)


class GlassboxMetrics(TypedDict):
    logit_entropy: NotRequired[float]
    logit_p_std: NotRequired[float]


@torch.no_grad()  # type: ignore[misc]
def sample_completions(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    target_lang: str,
    num_samples: int,
    config: ExperimentConfig,
    should_compute_glassbox: bool = False,
) -> tuple[list[list[str]], torch.Tensor, list[list[GlassboxMetrics]]]:
    """Sample multiple completions for each prompt.

    Returns:
        texts: list of list of decoded strings, shape [batch, num_samples]
        all_token_ids: padded token id tensor, shape [batch * num_samples, max_len]
        glassbox_metrics: list[list[dict]], shape [batch, num_samples], dicts only have values if `should_compute_glassbox`
    """
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
    ).to(model.device)

    prompt_len = inputs.input_ids.shape[1]

    log_mem("sample_completions_before_generate")
    outputs = model.generate(
        **inputs,
        max_new_tokens=config.max_tokens,
        do_sample=True,
        num_return_sequences=num_samples,
        temperature=config.grpo_temperature,
        top_p=config.grpo_top_p,
        top_k=config.grpo_top_k,
        return_dict_in_generate=True,
        tokenizer=tokenizer,
        pad_token_id=tokenizer.pad_token_id,
        output_logits=should_compute_glassbox,
        **({"stop_strings": [config.stop_string]} if config.stop_string else {}),
        **(
            {"forced_bos_token_id": tokenizer.convert_tokens_to_ids(target_lang)}
            if config.is_nllb
            else {}
        ),
    )
    log_mem("sample_completions_after_generate")

    generated_ids = (
        outputs.sequences[:, prompt_len:]
        if config.model_type == "decoder"
        else outputs.sequences[:, 1:]
    )

    if should_compute_glassbox:
        metrics_flat = compute_glassbox_metrics(
            tokenizer, outputs.logits, generated_ids
        )
        glassbox_metrics = [
            metrics_flat[i * num_samples : (i + 1) * num_samples]
            for i in range(len(prompts))
        ]
    else:
        # Metrics are just empty dicts, for convenience
        glassbox_metrics: list[list[GlassboxMetrics]] = [
            [{} for _ in range(num_samples)] for _ in range(len(prompts))
        ]

    # Decode texts and reshape to [bs, num_samples]
    decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    texts: list[list[str]] = []
    for i in range(len(prompts)):
        batch_texts = decoded[i * num_samples : (i + 1) * num_samples]
        batch_texts = [t.strip() for t in batch_texts]
        texts.append(batch_texts)

    # TODO: we may want to reshape the generated ids here?
    return texts, generated_ids, glassbox_metrics


@torch.no_grad()  # type: ignore[misc]
def greedy_decode(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    target_lang: str,
    config: ExperimentConfig,
    override_max_tokens: int | None = None,
) -> list[str]:
    """Greedy decoding for evaluation."""
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
    ).to(model.device)
    prompt_len = inputs.input_ids.shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=config.max_tokens
        if override_max_tokens is None
        else override_max_tokens,
        do_sample=False,
        tokenizer=tokenizer,
        pad_token_id=tokenizer.pad_token_id,
        **({"stop_strings": [config.stop_string]} if config.stop_string else {}),
        **(
            {"forced_bos_token_id": tokenizer.convert_tokens_to_ids(target_lang)}
            if config.is_nllb
            else {}
        ),
    )
    generated_ids = (
        outputs[:, prompt_len:] if config.model_type == "decoder" else outputs
    )
    decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    decoded = [t.strip() for t in decoded]
    return decoded


@torch.no_grad()
def compute_glassbox_metrics(
    tokenizer, logits: tuple[torch.Tensor, ...], generated_ids: torch.Tensor
) -> list[GlassboxMetrics]:
    """
    Computes metrics from https://aclanthology.org/2020.tacl-1.35/

    Args:
        tokenizer
        logits: tuple (seq_len) of tensors (batch_size, d_vocab)
        generated_ids: (batch_size, seq_len)

    Returns a list of dicts, one per item in the batch, where each dict has:
        {
            "entropy": The entropy of logits for each token (sum [p log p]), averaged over all non-pad tokens
            "std": The standard deviation over the sequence of the probs for the *selected* tokens
        }

    """
    padding_mask = generated_ids == tokenizer.pad_token_id
    seq_lens = (~padding_mask).sum(dim=-1)
    entropies = torch.zeros_like(generated_ids, dtype=torch.float)
    chosen_ps = torch.zeros_like(generated_ids, dtype=torch.float)

    for t, logits_t in enumerate(logits):
        logp = torch.log_softmax(logits_t.float(), dim=-1)
        p = logp.exp()
        entropies[:, t] = -torch.where(p > 0, p * logp, 0.0).sum(dim=-1)
        chosen_ps[:, t] = (
            logp.gather(-1, generated_ids[:, t].unsqueeze(-1)).squeeze(-1).exp()
        )

    mean_entropy = torch.masked_fill(entropies, padding_mask, 0).sum(dim=-1) / seq_lens
    mean_p = torch.masked_fill(chosen_ps, padding_mask, 0).sum(dim=-1) / seq_lens
    std_p = (
        torch.masked_fill((chosen_ps - mean_p[..., None]) ** 2, padding_mask, 0).sum(
            dim=-1
        )
        / (seq_lens - 1).clamp(min=1)
    ).sqrt()

    return [
        {"logit_entropy": h, "logit_p_std": std}
        for h, std in zip(mean_entropy.tolist(), std_p.tolist())
    ]
