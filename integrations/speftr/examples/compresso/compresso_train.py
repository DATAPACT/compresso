r"""LoRA SFT with ``PESFT`` on a dataset pruned by Compresso.

Step 2 of the Compresso recipe (step 1: ``compresso_prune``). Loads the
``DatasetDict`` that ``compresso_prune`` saved (``train`` = MFC coreset,
``eval`` = rows held out before pruning) and runs the plain SPEFTR
lifecycle: ``PESFT(config)`` -> ``load_model()`` -> ``train()`` ->
``save_model()``. Nothing in training changes: Compresso only decides which
rows are trained on.

Rows are chat conversations, either ``messages`` (role/content) or
ShareGPT ``conversations`` (from/value); ``build_format_batch`` renders
both with the model's chat template. Loss on assistant turns only.

The command line is ``PESFTConfig``'s parser with example defaults (see
``EXAMPLE_DEFAULTS``) plus ``--data_dir``.

Usage:
    # pilot run on the unpruned data, to measure throughput
    uv run python -m examples.compresso.compresso_train \
        --data_dir ./data/compresso-full --max_steps 50 \
        --output_dir ./models/compresso-pilot
    # the real run on 4 GPUs
    torchrun --nproc_per_node 4 -m examples.compresso.compresso_train \
        --data_dir ./data/compresso-pruned

Recipe, timings and the before/after table: ``examples/compresso/README.md``.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Final, cast

# unsloth must be imported before datasets/transformers/trl so its patches
# apply to everything imported after it.
import unsloth  # noqa: F401
from datasets import load_from_disk

from speftr import PESFT, PESFTConfig


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase


DEFAULT_DATA_DIR: Final[str] = "./data/compresso-pruned"
SHAREGPT_ROLES: Final[dict[str, str]] = {
    "human": "user", "user": "user", "gpt": "assistant",
    "assistant": "assistant", "system": "system",
}
# Defaults this example sets on PESFTConfig's parser; every other flag
# keeps the PESFTConfig default. Sized for 4x A100 under DDP:
# 4 GPUs x 8 rows x accumulation 1 = 32 rows per optimizer step.
EXAMPLE_DEFAULTS: Final[dict[str, object]] = {
    "model_name_or_path": "Qwen/Qwen3.5-4B",
    "chat_template": None,
    "train_on_responses": True,
    "instruction_part": "<|im_start|>user\n",
    "response_part": "<|im_start|>assistant\n",
    "max_seq_length": 2048,
    "max_batch_tokens": 16384,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "num_train_epochs": 1,
    "output_dir": "./models/speftr-compresso",
}


def to_messages(conversation: list[Mapping[str, str]]) -> list[dict[str, str]]:
    """Normalise a role/content or ShareGPT from/value conversation.

    Args:
        conversation: One row's turns.

    Returns:
        ``[{"role": ..., "content": ...}, ...]``; unknown ShareGPT speakers
        are dropped.
    """
    messages = []
    for turn in conversation:
        if "role" in turn:
            messages.append({"role": turn["role"], "content": turn["content"]})
        elif turn.get("from") in SHAREGPT_ROLES:
            messages.append(
                {"role": SHAREGPT_ROLES[turn["from"]], "content": turn["value"]}
            )
    return messages


def build_format_batch(
    tokenizer: PreTrainedTokenizerBase, column: str
) -> Callable[[Mapping[str, object]], list[str]]:
    """Create the batched formatting function ``PESFT.train`` expects.

    Args:
        tokenizer: Text tokenizer with the training chat template.
        column: ``messages`` or ``conversations``.

    Returns:
        A function mapping a batch (column -> list of values) to one
        rendered training text per row. It also accepts the single row
        Unsloth passes once to probe it.
    """

    def format_batch(batch: Mapping[str, object]) -> list[str]:
        conversations = cast("list", batch[column])
        if conversations and isinstance(conversations[0], dict):
            conversations = [conversations]  # Unsloth's single-row probe
        return [
            cast("str", tokenizer.apply_chat_template(to_messages(c), tokenize=False))
            for c in conversations
        ]

    return format_batch


def build_parser() -> argparse.ArgumentParser:
    """Return ``PESFTConfig``'s parser with this example's defaults.

    Returns:
        The parser, extended with ``--data_dir``.
    """
    parser: argparse.ArgumentParser = PESFTConfig.get_argument_parser()
    parser.description = "LoRA SFT with PESFT on a Compresso-pruned dataset."
    parser.set_defaults(**EXAMPLE_DEFAULTS)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = "example defaults:\n" + "\n".join(
        f"  --{name} {value!r}" for name, value in EXAMPLE_DEFAULTS.items()
    )
    parser.add_argument(
        "--data_dir",
        default=DEFAULT_DATA_DIR,
        help=f"compresso_prune --output_dir (default: {DEFAULT_DATA_DIR})",
    )
    return parser


def main() -> None:
    """Train the LoRA adapter on the pruned rows and save it.

    Returns:
        None. Under torchrun only rank 0 writes the adapter, tokenizer,
        ``speftr.json``, ``training_args.json``, ``train_metrics.json`` and
        checkpoints.
    """
    args = build_parser().parse_args()
    config = PESFTConfig.from_args(args)
    data = load_from_disk(args.data_dir)
    train_dataset = cast("Dataset", data["train"])
    eval_dataset = cast("Dataset", data["eval"])
    column = "messages" if "messages" in train_dataset.column_names else "conversations"

    trainer = PESFT(config)
    _, processor = trainer.load_model()
    # Multimodal checkpoints (Qwen 3.5, Gemma 4) return a processor.
    tokenizer = getattr(processor, "tokenizer", processor)
    format_batch = build_format_batch(tokenizer, column)

    print(f"Train rows: {len(train_dataset)}  Eval rows: {len(eval_dataset)}")
    # One rendered row shows whether the template and the
    # instruction_part/response_part markers line up.
    print(format_batch(train_dataset[:1])[0])

    trainer.train(train_dataset, eval_dataset, format_batch)
    trainer.save_model()


if __name__ == "__main__":
    main()
