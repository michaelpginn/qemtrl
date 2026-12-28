"""Evaluation: greedy inference on FLORES-200 and metric computation."""

from __future__ import annotations

import logging
import pprint
from typing import NotRequired, TypedDict

import sacrebleu
import torch
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from src.config import ExperimentConfig
from src.data import EvalDataset
from src.distributed import DistributedConfig
from src.modeling.generation import sample_completions
from src.modeling.prompts import make_backward_prompt, make_forward_prompt

logger = logging.getLogger(__name__)


class TranslationPrediction(TypedDict):
    text: str
    rt_greedy_scores: NotRequired[dict[str, float]]
    rt_sampled_scores: NotRequired[dict[str, float]]
    logit_entropy: NotRequired[float]
    logit_p_std: NotRequired[float]
    qe_model_scores: NotRequired[dict[str, float]]


class TranslationExample(TypedDict):
    """Source, gold, and multiple predictions"""

    id: str
    source: str
    gold: str
    predictions: list[TranslationPrediction]


def generate(
    model,
    tokenizer,
    dataset: EvalDataset,
    num_samples: int,
    config: ExperimentConfig,
    dist_config: DistributedConfig,
    should_compute_glassbox: bool = False,
):
    """Runs sampled generation for the FLORES dataset in the specified language.

    Returns:
        A tuple (forward_preds, backward_preds) of lists of `TranslationExample` dicts, where each row has
        - source: str
        - gold: str
        - predictions: list[TranslationPrediction]

        If `should_compute_glassbox` is True, the predictions will include logit_entropy and logit_p_std
    """
    sampler: DistributedSampler | None = None
    if dist_config.world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist_config.world_size,
            rank=dist_config.rank,
            shuffle=False,
        )
    loader = DataLoader(
        dataset,
        batch_size=config.test_batch_size,
        sampler=sampler,
        shuffle=False,
    )

    fwd_predictions: list[TranslationExample] = []
    bwd_predictions: list[TranslationExample] = []

    model.eval()
    for batch in tqdm(
        loader, desc="Generating translations", disable=not dist_config.is_main
    ):
        eng_sentences: list[str] = batch["eng"]
        tgt_sentences: list[str] = batch["tgt"]

        # Forward: eng -> target
        if config.is_nllb:
            tokenizer.src_lang = "eng_Latn"
            tokenizer.tgt_lang = config.language
        fwd_prompts = [make_forward_prompt(s, config) for s in eng_sentences]
        fwd_preds, _, glassbox_metrics = sample_completions(
            model,
            tokenizer,
            fwd_prompts,
            target_lang=config.language,
            num_samples=num_samples,
            config=config,
            should_compute_glassbox=should_compute_glassbox,
        )
        fwd_predictions.extend(
            [
                {
                    "id": id,
                    "source": source,
                    "gold": target,
                    "predictions": [{"text": p, **m} for p, m in zip(preds, metrics)],
                }
                for id, source, target, preds, metrics in zip(
                    batch["id"],
                    eng_sentences,
                    tgt_sentences,
                    fwd_preds,
                    glassbox_metrics,
                )
            ]
        )

        # Backward: target -> eng
        if config.is_nllb:
            tokenizer.src_lang = config.language
            tokenizer.tgt_lang = "eng_Latn"
        bwd_prompts = [make_backward_prompt(s, config) for s in tgt_sentences]
        bwd_preds, _, glassbox_metrics = sample_completions(
            model,
            tokenizer,
            bwd_prompts,
            target_lang="eng_Latn",
            num_samples=num_samples,
            config=config,
            should_compute_glassbox=should_compute_glassbox,
        )
        bwd_predictions.extend(
            [
                {
                    "id": id,
                    "source": source,
                    "gold": target,
                    "predictions": [{"text": p, **m} for p, m in zip(preds, metrics)],
                }
                for id, source, target, preds, metrics in zip(
                    batch["id"],
                    tgt_sentences,
                    eng_sentences,
                    bwd_preds,
                    glassbox_metrics,
                )
            ]
        )

    if dist_config.distributed:
        all_fwd = [[] for _ in range(dist_config.world_size)]
        all_bwd = [[] for _ in range(dist_config.world_size)]
        torch.distributed.all_gather_object(all_fwd, fwd_predictions)
        torch.distributed.all_gather_object(all_bwd, bwd_predictions)
        fwd_predictions = sum(all_fwd, [])
        bwd_predictions = sum(all_bwd, [])

    return fwd_predictions, bwd_predictions


def evaluate(predictions: list[TranslationExample]) -> dict:
    hypotheses = [pred["text"] for row in predictions for pred in row["predictions"]]
    gold = [[row["gold"] for row in predictions for _ in row["predictions"]]]
    metrics = {
        "bleu": sacrebleu.corpus_bleu(hypotheses, gold).score,
        "chrf": sacrebleu.corpus_chrf(hypotheses, gold, word_order=2).score,
        # TODO: BLEURT, etc
    }
    logger.info(f"Metrics: {pprint.pformat(metrics)}")
    return metrics
