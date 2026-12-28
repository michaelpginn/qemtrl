"""Main entry point for rl-translation-cycles experiments."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from time import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

import wandb
from src.config import load_config, save_config
from src.data import make_eval_dataset
from src.distributed import cleanup_distributed, setup_distributed
from src.evaluate import evaluate, generate
from src.train import train

random.seed(0)
torch.manual_seed(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="RL translation")
    parser.add_argument(
        "config",
        type=str,
        help="Path to .cfg experiment config file",
    )
    parser.add_argument(
        "--overrides",
        "-o",
        nargs="*",
        default=[],
        help="Config overrides as key=value pairs",
    )
    parser.add_argument(
        "--destination",
        "-d",
        type=str,
        help="Destination folder. If not provided, will use results/<timestamp>-<label>",
        default=None,
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    dist_config = setup_distributed()
    if dist_config.is_main:
        logging.basicConfig(
            level=logging.DEBUG if args.debug else logging.INFO,
            format="\033[90m%(asctime)s \033[36m[%(levelname)s] \033[1;33m%(module)s\033[0m: %(message)s",
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
    else:
        # Disable logging on non-main ranks
        logging.disable(logging.WARNING)

    logger = logging.getLogger(__name__)
    assert (config_path := Path(args.config)).exists()
    config = load_config(config_path, args.overrides)

    if args.destination is None:
        timestamp = str(int(time()))
        experiment_folder = Path() / "results" / "ungrouped" / (str(timestamp))
    else:
        experiment_folder = Path(args.destination)
    experiment_folder.mkdir(parents=True, exist_ok=True)
    if dist_config.distributed:
        torch.distributed.barrier()

    if dist_config.is_main:
        run = wandb.init(
            project=config.wandb_project,
            name=config.wandb_run_name,
            config={**vars(config), "distributed": vars(dist_config)},
        )
        save_config(config, experiment_folder / "config.yml")
    else:
        run = None

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.pretrained_model,
            padding_side="left" if config.model_type == "decoder" else "right",
            **(
                {"src_lang": "eng_Latn", "tgt_lang": config.language}
                if config.is_nllb
                else {}
            ),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            import flash_attn  # noqa: F401 # type:ignore

            attn_impl = "flash_attention_2"
            logger.info("Using flash_attention")
        except ImportError:
            attn_impl = "eager"
            logger.info("Falling back to eager attention")
        if config.model_type == "decoder":
            model: Any = AutoModelForCausalLM.from_pretrained(
                config.pretrained_model,
                dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
        elif config.model_type == "seq2seq":
            model: Any = AutoModelForSeq2SeqLM.from_pretrained(
                config.pretrained_model,
                dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
        else:
            raise NotImplementedError()
        model = model.to(dist_config.device)
        model.gradient_checkpointing_enable()
        model.generation_config.max_length = None
        if dist_config.distributed:
            logger.info("Wrapping model in DDP")
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[dist_config.local_rank]
            )

        eval_dataset = make_eval_dataset(config)

        if config.mode == "train":
            train(model, tokenizer, eval_dataset, config, dist_config)

        # Final eval
        test_preds_fwd, test_preds_bwd = generate(
            model,
            tokenizer,
            eval_dataset["test"],
            config.test_k_samples,
            config,
            dist_config,
            should_compute_glassbox=config.test_should_compute_glassbox,
        )
        with open(experiment_folder / "fwd_preds.jsonl", "w") as f:
            f.write("\n".join(json.dumps(p) for p in test_preds_fwd))
        with open(experiment_folder / "bwd_preds.jsonl", "w") as f:
            f.write("\n".join(json.dumps(p) for p in test_preds_bwd))
        test_metrics = {
            "forward": evaluate(test_preds_fwd),
            "backward": evaluate(test_preds_bwd),
        }
        with open(experiment_folder / "metrics.json", "w") as f:
            json.dump(test_metrics, f, indent=4)
        if run:
            run.log({"test": test_metrics})

        # TODO: correlation mode
        # 1. Generation should include the glassbox metrics per prediction.
        # 2. Next, run roundtrip translation using same model.
        #    a. Compute a variety of metrics between roundtripped and sources: spBLEU, chrF++, xCOMET (fwd only), BERTScore (fwd only)
        #    b. Compute RT metrics with either greedy or avg@k (k=4).
        # 3. Free the model.
        # 4. For each CometKiwi model, load and score predictions.
        #
        # Overall, the predictions
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
