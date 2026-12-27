"""Parameter-count breakdown by top-level model component."""

from typing import Any

PARAM_NOTE = (
    "deduplicated: qkv split path kept, lm_head omitted when tied to wte"
)
_DUPLICATE_QKV_PATH = "attn.qkv._original_component"
_TIED_WTE_PATH = "transformer.wte._original_component.weight"
_TIED_LM_HEAD_PATH = "lm_head._original_component.weight"


def _component_name(parameter_name: str) -> str:
    """Map a bridge parameter path to a semantic budget component."""
    if parameter_name.startswith("transformer.wte._original_component."):
        return "embedding.wte"
    if parameter_name.startswith("transformer.wpe._original_component."):
        return "embedding.wpe"
    if parameter_name.startswith("transformer.ln_f._original_component."):
        return "ln_f"

    parts = parameter_name.split(".")
    if (
        len(parts) >= 5
        and parts[0:2] == ["transformer", "h"]
        and parts[2].isdigit()
        and parts[3] == "_original_component"
    ):
        block_kind = {
            "attn": "attn",
            "mlp": "mlp",
            "ln_1": "ln",
            "ln_2": "ln",
        }.get(parts[4])
        if block_kind is not None:
            return f"block.{parts[2]}.{block_kind}"

    return "other"


def _allocate_percentages(group_params: list[int], total_params: int) -> list[float]:
    """Round percentages to four places while preserving their exact sum."""
    units_per_share = 10_000
    total_units = units_per_share

    floors: list[int] = []
    remainders: list[int] = []
    for params in group_params:
        numerator = params * total_units
        floors.append(numerator // total_params)
        remainders.append(numerator % total_params)

    units_left = total_units - sum(floors)
    by_remainder = sorted(
        range(len(group_params)),
        key=lambda index: (-remainders[index], index),
    )
    for index in by_remainder[:units_left]:
        floors[index] += 1

    return [units / units_per_share for units in floors]


def compute_param_budget(model: Any) -> dict[str, Any]:
    """Return the parameter total and a semantic component breakdown.

    TransformerBridge compatibility aliases are removed before aggregating:
    split q/k/v parameters replace the combined qkv copy, and a tied lm_head
    copy is omitted when the original wte weight is present. Percentages are
    fractional shares and use four decimal places; largest-remainder rounding
    makes them sum to one.
    """
    named_parameters = list(model.named_parameters())
    has_tied_wte_and_lm_head = (
        any(_TIED_WTE_PATH in name for name, _ in named_parameters)
        and any(_TIED_LM_HEAD_PATH in name for name, _ in named_parameters)
    )

    group_params: dict[str, int] = {}

    for name, parameter in named_parameters:
        if _DUPLICATE_QKV_PATH in name:
            continue
        if has_tied_wte_and_lm_head and _TIED_LM_HEAD_PATH in name:
            continue

        component_name = _component_name(name)
        group_params[component_name] = (
            group_params.get(component_name, 0) + parameter.numel()
        )

    total_params = sum(group_params.values())
    if total_params == 0:
        return {
            "total_params": 0,
            "param_budget": [],
            "param_note": PARAM_NOTE,
        }

    groups = sorted(group_params.items(), key=lambda item: -item[1])
    percentages = _allocate_percentages(
        [params for _, params in groups],
        total_params,
    )
    budget = [
        {"name": name, "params": params, "pct": pct}
        for (name, params), pct in zip(groups, percentages, strict=True)
    ]
    return {
        "total_params": total_params,
        "param_budget": budget,
        "param_note": PARAM_NOTE,
    }


# A short alias for callers that prefer the probe name as the function name.
param_budget = compute_param_budget

