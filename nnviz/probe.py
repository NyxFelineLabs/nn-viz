"""Command-line entry point for running the numerical model probes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .model import load_model
from .probes.attention_entropy import compute_attention_entropy
from .probes.cka import CKA_NOTE, compute_cka
from .probes.head_ablation import (
    HEAD_ABLATION_NOTE,
    compute_head_ablation,
)
from .probes.param_budget import compute_param_budget

DEFAULT_TEXT = "The quick brown fox jumps over the lazy dog."


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run parameter-budget, attention-entropy, head-ablation, and CKA "
            "probes."
        )
    )
    parser.add_argument("--model", required=True, help="TransformerLens model name")
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="Text whose final-query attention is inspected",
    )
    parser.add_argument(
        "--cka-samples",
        default=64,
        type=_positive_integer,
        help="Number of long-corpus windows used for CKA (default: 64)",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output JSON path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    model = load_model(args.model)

    budget = compute_param_budget(model)
    entropy = compute_attention_entropy(model, args.text)
    ablation = compute_head_ablation(model, args.text)
    cka = compute_cka(model, samples=args.cka_samples)
    output: dict[str, Any] = {
        "model": args.model,
        "n_layers": model.cfg.n_layers,
        "n_heads": model.cfg.n_heads,
        **budget,
        "attention_entropy": entropy,
        "head_ablation": ablation,
        "head_ablation_note": HEAD_ABLATION_NOTE,
        "cka": cka,
        "cka_note": CKA_NOTE,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
