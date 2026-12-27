"""Evidence-constrained narrative analysis for probe JSON."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ENV_API_KEY = "NN_VIZ_LLM_API_KEY"
ENV_PROVIDER = "NN_VIZ_LLM_PROVIDER"
ENV_BASE_URL = "NN_VIZ_LLM_BASE_URL"
ENV_MODEL = "NN_VIZ_LLM_MODEL"

_DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "openai-compatible": "gpt-4o-mini",
}
_PATH_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])*"
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])*)*"
)
_SEGMENT_PATTERN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)((?:\[\d+\])*)")

SYSTEM_PROMPT = """\
You organize evidence for a transformer diagnostic report. You do not compute,
estimate, or invent facts.

Rules:
1. Use only the supplied evidence summary. It is the sole factual basis.
2. Never add numeric values, layer numbers, head numbers, percentages, units,
   or measurements to narrative text. Put factual support only in evidence_refs.
3. Every evidence_ref must be copied exactly from a scalar "path" present in the
   evidence summary. Do not reference aggregate wildcard paths.
4. Return strict JSON only, with no markdown fences or extra text.
5. Hypotheses must contain two or three items. Each needs a concrete verification
   metric or test for the user's own task.

Required JSON shape:
{
  "summary": "a concise evidence-grounded narrative with no digits",
  "findings": [
    {"text": "a finding with no digits", "evidence_refs": ["exact scalar path"]}
  ],
  "hypotheses": [
    {
      "text": "an improvement hypothesis with no digits",
      "evidence_refs": ["exact scalar path"],
      "verification": "what metric to test on the user's task, with no digits"
    }
  ]
}
"""


class EvidenceReferenceError(ValueError):
    """Raised when an evidence reference cannot be resolved."""


def resolve_json_path(data: Any, path: str) -> Any:
    """Resolve ``field[0].child`` style paths against probe JSON."""
    if not isinstance(path, str) or not path or not _PATH_PATTERN.fullmatch(path):
        raise EvidenceReferenceError(f"Invalid evidence reference: {path!r}")

    current = data
    for segment in path.split("."):
        match = _SEGMENT_PATTERN.fullmatch(segment)
        if match is None:
            raise EvidenceReferenceError(f"Invalid evidence reference: {path!r}")
        key, index_suffix = match.groups()
        if not isinstance(current, dict) or key not in current:
            raise EvidenceReferenceError(f"Missing evidence reference: {path}")
        current = current[key]
        for index_text in re.findall(r"\[(\d+)\]", index_suffix):
            index = int(index_text)
            if not isinstance(current, list) or index >= len(current):
                raise EvidenceReferenceError(f"Missing evidence reference: {path}")
            current = current[index]
    return current


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _scalar_feature(
    path: str,
    value: int | float,
    allowed: dict[str, int | float],
    **extra: Any,
) -> dict[str, Any]:
    allowed[path] = value
    return {"path": path, "value": value, **extra}


def build_evidence_summary(
    data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int | float]]:
    """Build a compact deterministic summary and its allowed scalar references."""
    allowed: dict[str, int | float] = {}

    total_params = _scalar_feature(
        "total_params",
        data["total_params"],
        allowed,
    )

    budget_rows = sorted(
        enumerate(data["param_budget"]),
        key=lambda pair: (-pair[1]["params"], pair[0]),
    )[:5]
    param_budget = []
    for original_index, row in budget_rows:
        param_budget.append(
            {
                "name": row["name"],
                "params": _scalar_feature(
                    f"param_budget[{original_index}].params",
                    row["params"],
                    allowed,
                ),
                "pct": _scalar_feature(
                    f"param_budget[{original_index}].pct",
                    row["pct"],
                    allowed,
                ),
            }
        )

    entropy_cells = [
        (value, layer, head)
        for layer, row in enumerate(data["attention_entropy"])
        for head, value in enumerate(row)
    ]
    entropy_min = min(entropy_cells, key=lambda cell: cell[0])
    entropy_max = max(entropy_cells, key=lambda cell: cell[0])
    attention_entropy = {
        "min": _scalar_feature(
            f"attention_entropy[{entropy_min[1]}][{entropy_min[2]}]",
            entropy_min[0],
            allowed,
            layer=entropy_min[1],
            head=entropy_min[2],
        ),
        "max": _scalar_feature(
            f"attention_entropy[{entropy_max[1]}][{entropy_max[2]}]",
            entropy_max[0],
            allowed,
            layer=entropy_max[1],
            head=entropy_max[2],
        ),
    }

    ablation_cells = [
        (value, layer, head)
        for layer, row in enumerate(data["head_ablation"])
        for head, value in enumerate(row)
    ]
    ablation_top = sorted(
        ablation_cells,
        key=lambda cell: (-cell[0], cell[1], cell[2]),
    )[:5]
    top_ablation = [
        _scalar_feature(
            f"head_ablation[{layer}][{head}]",
            value,
            allowed,
            layer=layer,
            head=head,
        )
        for value, layer, head in ablation_top
    ]
    count_above_threshold = sum(
        value > 0.1 for value, _layer, _head in ablation_cells
    )
    head_ablation = {
        "top5": top_ablation,
        "count_gt_0_1": {
            "path": "head_ablation",
            "operation": "count of values > 0.1",
            "value": count_above_threshold,
        },
    }

    n_layers = data["n_layers"]
    adjacent_cells = [
        (data["cka"][layer][layer + 1], layer)
        for layer in range(n_layers - 1)
    ]
    adjacent_min = min(adjacent_cells, key=lambda cell: cell[0])
    adjacent_max = max(adjacent_cells, key=lambda cell: cell[0])
    off_diagonal = [
        data["cka"][row][column]
        for row in range(n_layers)
        for column in range(n_layers)
        if row != column
    ]
    mean_off_diagonal = sum(off_diagonal) / len(off_diagonal)
    cka = {
        "adjacent_min": _scalar_feature(
            f"cka[{adjacent_min[1]}][{adjacent_min[1] + 1}]",
            adjacent_min[0],
            allowed,
            first_layer=adjacent_min[1],
        ),
        "adjacent_max": _scalar_feature(
            f"cka[{adjacent_max[1]}][{adjacent_max[1] + 1}]",
            adjacent_max[0],
            allowed,
            first_layer=adjacent_max[1],
        ),
        "first_last": _scalar_feature(
            f"cka[0][{n_layers - 1}]",
            data["cka"][0][n_layers - 1],
            allowed,
        ),
        "mean_off_diagonal": {
            "path": "cka",
            "operation": "mean of off-diagonal values",
            "value": mean_off_diagonal,
        },
    }

    summary = {
        "total_params": total_params,
        "param_budget_top5": param_budget,
        "attention_entropy": attention_entropy,
        "head_ablation": head_ablation,
        "cka": cka,
    }
    return summary, allowed


def _value_matches(left: int | float, right: int | float) -> bool:
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-15)


def _validate_reference_list(
    refs: Any,
    data: dict[str, Any],
    allowed: dict[str, int | float],
) -> tuple[list[str] | None, str | None]:
    if not isinstance(refs, list) or not refs:
        return None, "evidence_refs must be a non-empty list"
    if any(not isinstance(ref, str) or not ref for ref in refs):
        return None, "every evidence reference must be a non-empty string"

    unique_refs = list(dict.fromkeys(refs))
    for ref in unique_refs:
        if ref not in allowed:
            return None, f"reference was not supplied in the evidence summary: {ref}"
        try:
            source_value = resolve_json_path(data, ref)
        except EvidenceReferenceError as error:
            return None, str(error)
        if not _is_number(source_value):
            return None, f"reference is not numeric: {ref}"
        if not _value_matches(source_value, allowed[ref]):
            return None, f"reference value differs from out.json: {ref}"
    return unique_refs, None


def _has_digits(text: str) -> bool:
    return any(character.isdigit() for character in text)


def _validate_text_item(
    item: Any,
    *,
    item_type: str,
    data: dict[str, Any],
    allowed: dict[str, int | float],
) -> tuple[dict[str, str] | dict[str, Any] | None, str | None]:
    if not isinstance(item, dict):
        return None, f"{item_type} must be an object"
    text = item.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, f"{item_type}.text must be a non-empty string"
    if _has_digits(text):
        return None, f"{item_type}.text must not contain numeric values"
    refs, reference_error = _validate_reference_list(
        item.get("evidence_refs"),
        data,
        allowed,
    )
    if reference_error is not None:
        return None, reference_error

    cleaned: dict[str, Any] = {"text": text.strip(), "evidence_refs": refs}
    if item_type == "hypothesis":
        verification = item.get("verification")
        if not isinstance(verification, str) or not verification.strip():
            return None, "hypothesis.verification must be a non-empty string"
        if _has_digits(verification):
            return None, "hypothesis.verification must not contain numeric values"
        cleaned["verification"] = verification.strip()
    return cleaned, None


def _validate_llm_payload(
    payload: Any,
    data: dict[str, Any],
    allowed: dict[str, int | float],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return None, [{"type": "response", "reason": "response must be an object"}]

    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None, [{"type": "summary", "reason": "summary must be non-empty"}]
    if _has_digits(summary):
        return None, [
            {"type": "summary", "reason": "summary must not contain numeric values"}
        ]

    raw_findings = payload.get("findings")
    if not isinstance(raw_findings, list):
        return None, [{"type": "findings", "reason": "findings must be a list"}]
    findings = []
    for index, item in enumerate(raw_findings):
        cleaned, reason = _validate_text_item(
            item,
            item_type="finding",
            data=data,
            allowed=allowed,
        )
        if reason is not None:
            issues.append(
                {"type": "finding", "index": index, "reason": reason, "item": item}
            )
        else:
            findings.append(cleaned)

    raw_hypotheses = payload.get("hypotheses")
    if not isinstance(raw_hypotheses, list) or not 2 <= len(raw_hypotheses) <= 3:
        return None, issues + [
            {
                "type": "hypotheses",
                "reason": "hypotheses must contain two or three items",
            }
        ]
    hypotheses = []
    for index, item in enumerate(raw_hypotheses):
        cleaned, reason = _validate_text_item(
            item,
            item_type="hypothesis",
            data=data,
            allowed=allowed,
        )
        if reason is not None:
            issues.append(
                {"type": "hypothesis", "index": index, "reason": reason, "item": item}
            )
        else:
            hypotheses.append(cleaned)

    if not findings:
        issues.append({"type": "findings", "reason": "no valid findings remained"})
    if len(hypotheses) < 2:
        issues.append(
            {
                "type": "hypotheses",
                "reason": "fewer than two valid hypotheses remained",
            }
        )
        return None, issues

    result = {
        "summary": summary.strip(),
        "findings": findings,
        "hypotheses": hypotheses,
        "source": "llm",
        "validated": not issues,
        "validation_issues": issues,
    }
    return result, issues


def _format_value(value: int | float) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.6f}"


def _rule_based_analysis(
    summary: dict[str, Any],
    allowed: dict[str, int | float],
    *,
    reason: str,
    validation_issues: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    total = summary["total_params"]
    budget = summary["param_budget_top5"]
    largest = budget[0]
    entropy_min = summary["attention_entropy"]["min"]
    entropy_max = summary["attention_entropy"]["max"]
    ablation_top = summary["head_ablation"]["top5"][0]
    ablation_count = summary["head_ablation"]["count_gt_0_1"]["value"]
    adjacent_min = summary["cka"]["adjacent_min"]
    adjacent_max = summary["cka"]["adjacent_max"]
    first_last = summary["cka"]["first_last"]
    mean_off_diagonal = summary["cka"]["mean_off_diagonal"]["value"]

    narrative = (
        f"The model contains {_format_value(total['value'])} parameters. "
        f"Its largest budget component is {largest['name']} with "
        f"{_format_value(largest['params']['value'])} parameters "
        f"({_format_value(largest['pct']['value'])} of the total). "
        f"Attention entropy spans {_format_value(entropy_min['value'])} to "
        f"{_format_value(entropy_max['value'])} nats. "
        f"The strongest zero-ablation response is {_format_value(ablation_top['value'])} "
        f"KL at layer {ablation_top['layer']}, head {ablation_top['head']}; "
        f"{ablation_count} heads exceed the KL threshold. "
        f"Adjacent-layer CKA spans {_format_value(adjacent_min['value'])} to "
        f"{_format_value(adjacent_max['value'])}, while the first-to-last "
        f"similarity is {_format_value(first_last['value'])} and the mean "
        f"off-diagonal similarity is {_format_value(mean_off_diagonal)}."
    )

    findings = [
        {
            "text": (
                f"{largest['name']} is the largest parameter-budget component "
                f"at {_format_value(largest['params']['value'])} parameters."
            ),
            "evidence_refs": [largest["params"]["path"], largest["pct"]["path"]],
        },
        {
            "text": (
                f"Attention entropy is lowest at layer {entropy_min['layer']}, "
                f"head {entropy_min['head']} and highest at layer "
                f"{entropy_max['layer']}, head {entropy_max['head']}."
            ),
            "evidence_refs": [entropy_min["path"], entropy_max["path"]],
        },
        {
            "text": (
                f"The largest zero-ablation KL occurs at layer "
                f"{ablation_top['layer']}, head {ablation_top['head']}."
            ),
            "evidence_refs": [ablation_top["path"]],
        },
        {
            "text": (
                f"Layer similarity is strongest for the closest adjacent pair "
                f"and weakest at the first-to-last boundary."
            ),
            "evidence_refs": [
                adjacent_max["path"],
                adjacent_min["path"],
                first_last["path"],
            ],
        },
    ]

    hypotheses = [
        {
            "text": (
                f"Compressing or pruning the {largest['name']} budget component "
                "is a plausible first efficiency experiment because it dominates "
                "the parameter allocation."
            ),
            "evidence_refs": [largest["params"]["path"], largest["pct"]["path"]],
            "verification": (
                "Measure task loss, calibration error, and memory reduction under "
                "a matched compression budget on held-out examples."
            ),
        },
        {
            "text": (
                f"The strongest ablation-sensitive attention head at layer "
                f"{ablation_top['layer']}, head {ablation_top['head']} is a "
                "candidate for targeted masking or circuit analysis."
            ),
            "evidence_refs": [ablation_top["path"]],
            "verification": (
                "Compare task accuracy, output KL, and latency when masking that "
                "head on a held-out task-specific evaluation set."
            ),
        },
        {
            "text": (
                "The contrast between high adjacent-layer similarity and lower "
                "first-to-last similarity suggests that early and late layers "
                "should be probed separately for task-specific representations."
            ),
            "evidence_refs": [
                adjacent_max["path"],
                adjacent_min["path"],
                first_last["path"],
            ],
            "verification": (
                "Measure linear-probe accuracy and intervention effect by layer "
                "on the target task, then compare early, middle, and final layers."
            ),
        },
    ]

    result: dict[str, Any] = {
        "summary": narrative,
        "findings": findings,
        "hypotheses": hypotheses,
        "source": "rule-based",
        "validated": True,
        "validation_issues": list(validation_issues or []),
        "fallback_reason": reason,
    }
    for item in findings + hypotheses:
        if any(ref not in allowed for ref in item["evidence_refs"]):
            raise AssertionError("Rule-based analysis produced an unknown reference")
    return result


def _endpoint_for(provider: str, base_url: str | None) -> str:
    if provider == "openai":
        if not base_url:
            return "https://api.openai.com/v1/chat/completions"
        base = base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    if provider == "openai-compatible":
        if not base_url:
            raise ValueError(f"{ENV_BASE_URL} is required for openai-compatible")
        base = base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    if provider == "anthropic":
        if not base_url:
            return "https://api.anthropic.com/v1/messages"
        base = base_url.rstrip("/")
        if base.endswith("/messages"):
            return base
        if base.endswith("/v1"):
            return f"{base}/messages"
        return f"{base}/v1/messages"
    raise ValueError(f"Unsupported LLM provider: {provider!r}")


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _message_content(response: Any, provider: str) -> str:
    if provider == "anthropic":
        content = response["content"]
        if not isinstance(content, list):
            raise ValueError("Anthropic response content is not a list")
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    content = response["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )
    raise ValueError("OpenAI response content is not text")


def _call_configured_llm(evidence: dict[str, Any]) -> dict[str, Any]:
    api_key = os.environ.get(ENV_API_KEY)
    if not api_key:
        raise ValueError(f"{ENV_API_KEY} is not set")
    provider = os.environ.get(ENV_PROVIDER, "openai").strip().lower()
    base_url = os.environ.get(ENV_BASE_URL)
    model = os.environ.get(ENV_MODEL, _DEFAULT_MODELS.get(provider, "")).strip()
    if not model:
        raise ValueError("No LLM model configured")

    endpoint = _endpoint_for(provider, base_url)
    evidence_text = json.dumps(evidence, ensure_ascii=False, indent=2)
    user_prompt = (
        "Create the evidence-constrained analysis from this summary only:\n"
        + evidence_text
    )

    if provider in ("openai", "openai-compatible"):
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if provider == "openai":
            payload["response_format"] = {"type": "json_object"}
        response = _post_json(
            endpoint,
            payload,
            {"Authorization": f"Bearer {api_key}"},
        )
    else:
        response = _post_json(
            endpoint,
            {
                "model": model,
                "max_tokens": 1600,
                "temperature": 0,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
        )

    content = _message_content(response, provider).strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            content = "\n".join(lines[1:-1])
    return json.loads(content)


def analyze_data(
    data: dict[str, Any],
    *,
    llm_caller: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Return one validated LLM or deterministic rule-based analysis object."""
    summary, allowed = build_evidence_summary(data)
    caller = llm_caller
    if caller is None and os.environ.get(ENV_API_KEY):
        caller = _call_configured_llm
    if caller is None:
        return _rule_based_analysis(
            summary,
            allowed,
            reason=f"{ENV_API_KEY} is not set",
        )

    try:
        payload = caller(summary)
    except Exception as error:
        return _rule_based_analysis(
            summary,
            allowed,
            reason=f"{type(error).__name__}: {error}",
        )

    analysis, issues = _validate_llm_payload(payload, data, allowed)
    if analysis is not None:
        return analysis
    return _rule_based_analysis(
        summary,
        allowed,
        reason="LLM response failed evidence validation",
        validation_issues=issues,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add evidence-constrained narrative analysis to probe JSON."
    )
    parser.add_argument("--in", dest="input_path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output JSON path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    data = json.loads(args.input_path.read_text(encoding="utf-8"))
    original_fields = dict(data)
    analysis = analyze_data(data)

    # All probe fields are carried through unchanged; only llm_analysis is added.
    updated = dict(original_fields)
    updated["llm_analysis"] = analysis
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(updated, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
