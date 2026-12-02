from __future__ import annotations

import argparse
import os
from pathlib import Path

from shared.llm import DEFAULT_MODEL
from shared.io import add_common_dataset_args
from stages.stage1_segmentation import (
    DEFAULT_STAGE1_CAPACITY_CHUNK_MAX_DEPTH,
    run_stage1,
)
from stages.stage2_validation import run_stage2
from stages.stage3_extraction import (
    DEFAULT_ADAPTIVE_CHUNK_WORKERS,
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_TARGET_CHARS,
    DEFAULT_CHUNK_TRIGGER_INPUT_TOKENS,
    DEFAULT_STAGE3_MIN_P,
    DEFAULT_STAGE3_PRESENCE_PENALTY,
    DEFAULT_STAGE3_REPETITION_PENALTY,
    DEFAULT_STAGE3_TEMPERATURE,
    DEFAULT_STAGE3_TOP_K,
    DEFAULT_STAGE3_TOP_P,
    run_stage3,
)
from stages.stage4_merge import run_stage4


RESULT_DIR = Path(__file__).resolve().parents[2] / "runs" / "code_mention_extraction"
STAGE_OUTPUTS = {
    1: "stage1.jsonl",
    2: "stage2.jsonl",
    3: "stage3.jsonl",
    4: "stage4.jsonl",
}


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def add_model_args(
    parser: argparse.ArgumentParser,
    *,
    max_tokens: int,
    timeout: float = 120.0,
    temperature: float = 0.0,
) -> None:
    base_url = os.environ.get("OPENAI_BASE_URL")
    parser.add_argument("--base-url", default=base_url, required=not base_url,
                        help="Model service URL, including /v1 (or set OPENAI_BASE_URL).")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--model-revision", default=os.environ.get("MODEL_REVISION", ""))
    parser.add_argument("--tokenizer-revision", default=os.environ.get("TOKENIZER_REVISION", ""))
    parser.add_argument(
        "--inference-engine",
        default=os.environ.get("INFERENCE_ENGINE", "openai-compatible"),
    )
    parser.add_argument(
        "--inference-engine-version",
        default=os.environ.get("INFERENCE_ENGINE_VERSION", ""),
    )
    parser.add_argument(
        "--seed",
        "--sampling-seed",
        dest="seed",
        type=int,
        default=42,
        help="Sampling RNG seed; this is a run-control value, not a model hyperparameter.",
    )
    parser.add_argument("--max-tokens", type=int, default=max_tokens)
    parser.add_argument("--temperature", type=float, default=temperature)
    parser.add_argument("--timeout", type=float, default=timeout)


def add_stage1_args(parser: argparse.ArgumentParser, *, include_output: bool = True) -> None:
    add_common_dataset_args(parser)
    if include_output:
        parser.add_argument("--output", default=str(RESULT_DIR / STAGE_OUTPUTS[1]))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--capacity-chunk-max-depth",
        type=positive_int,
        default=DEFAULT_STAGE1_CAPACITY_CHUNK_MAX_DEPTH,
        help=(
            "Maximum recursive physical-line bisection depth after an explicit "
            "input-context-capacity rejection."
        ),
    )
    add_model_args(parser, max_tokens=2048)


def add_stage2_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", default=str(RESULT_DIR / STAGE_OUTPUTS[1]))
    parser.add_argument("--output", default=str(RESULT_DIR / STAGE_OUTPUTS[2]))
    parser.add_argument("--language", choices=("java", "python"), default="java")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")


def add_stage3_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", default=str(RESULT_DIR / STAGE_OUTPUTS[2]))
    parser.add_argument("--output", default=str(RESULT_DIR / STAGE_OUTPUTS[3]))
    parser.add_argument("--language", choices=("java", "python"), default="java")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--request-retries",
        type=nonnegative_int,
        default=1,
        help="Number of identical deterministic retries after a failed request.",
    )
    parser.add_argument("--min-output-tokens", type=positive_int, default=8192)
    parser.add_argument("--context-window-tokens", type=positive_int, default=32768)
    parser.add_argument("--context-reserve-tokens", type=positive_int, default=1024)
    parser.add_argument(
        "--chunk-trigger-input-tokens",
        type=positive_int,
        default=DEFAULT_CHUNK_TRIGGER_INPUT_TOKENS,
        help=(
            "Use deterministic physical-line chunks when the estimated variable "
            "user prompt reaches this size."
        ),
    )
    parser.add_argument(
        "--chunk-target-chars",
        type=positive_int,
        default=DEFAULT_CHUNK_TARGET_CHARS,
        help="Soft character target for chunks; individual physical lines stay intact.",
    )
    parser.add_argument(
        "--chunk-max-tokens",
        type=positive_int,
        default=DEFAULT_CHUNK_MAX_TOKENS,
        help="Independent maximum output token budget for each chunk request.",
    )
    parser.add_argument(
        "--retry-timeout-multiplier",
        type=float,
        default=2.0,
        help="Multiply the timeout after each failed request; must be at least 1.",
    )
    parser.add_argument(
        "--adaptive-chunk-workers",
        type=positive_int,
        default=DEFAULT_ADAPTIVE_CHUNK_WORKERS,
        help=(
            "Maximum concurrent sibling requests after an eligible failure is "
            "bisected at a physical-line boundary."
        ),
    )
    parser.add_argument("--top-p", type=float, default=DEFAULT_STAGE3_TOP_P)
    parser.add_argument("--top-k", type=int, default=DEFAULT_STAGE3_TOP_K)
    parser.add_argument("--min-p", type=float, default=DEFAULT_STAGE3_MIN_P)
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=DEFAULT_STAGE3_PRESENCE_PENALTY,
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=DEFAULT_STAGE3_REPETITION_PENALTY,
    )
    add_model_args(
        parser,
        max_tokens=20000,
        timeout=1200.0,
        temperature=DEFAULT_STAGE3_TEMPERATURE,
    )


def add_stage4_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", default=str(RESULT_DIR / STAGE_OUTPUTS[3]))
    parser.add_argument("--output", default=str(RESULT_DIR / STAGE_OUTPUTS[4]))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Four-stage code mention extraction.")
    commands = parser.add_subparsers(dest="command", required=True)

    stage1 = commands.add_parser("stage1", help="Segment report structure.")
    add_stage1_args(stage1)
    stage1.set_defaults(func=run_stage1)

    stage2 = commands.add_parser("stage2", help="Validate and parse structure.")
    add_stage2_args(stage2)
    stage2.set_defaults(func=run_stage2)

    stage3 = commands.add_parser(
        "stage3", help="Independently extract projection mentions with the LLM."
    )
    add_stage3_args(stage3)
    stage3.set_defaults(func=run_stage3)

    stage4 = commands.add_parser("stage4", help="Canonicalize and merge mentions.")
    add_stage4_args(stage4)
    stage4.set_defaults(func=run_stage4)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
