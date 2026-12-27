"""Render probe JSON as a four-panel publication figure."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from . import export as figure_export
from .export import PUBLICATION_RC, normalize_formats

OKABE_ITO_BLUE = "#0072B2"
OKABE_ITO_SKY = "#56B4E9"
OKABE_ITO_YELLOW = "#F0E442"
OKABE_ITO_ORANGE = "#E69F00"
OKABE_ITO_VERMILLION = "#D55E00"
NEUTRAL_BAR = "#7A7A7A"
TOP_PARAMETER_COUNT = 15
FIGURE_CAPTION = (
    "GPT-2 small parameter budget, attention entropy, head ablation, "
    "and layer-wise CKA."
)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_probe_data(data: Any) -> None:
    """Validate the fields needed for rendering without loading a model."""
    if not isinstance(data, dict):
        raise ValueError("Probe JSON must contain an object at its root")
    if not isinstance(data.get("model"), str) or not data["model"]:
        raise ValueError("Probe JSON field 'model' must be a non-empty string")

    for field in ("n_layers", "n_heads"):
        value = data.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Probe JSON field '{field}' must be a positive integer")
    total_params = data.get("total_params")
    if (
        not isinstance(total_params, int)
        or isinstance(total_params, bool)
        or total_params <= 0
    ):
        raise ValueError(
            "Probe JSON field 'total_params' must be a positive integer"
        )

    budget = data.get("param_budget")
    if not isinstance(budget, list) or not budget:
        raise ValueError("Probe JSON field 'param_budget' must be a non-empty list")
    for index, row in enumerate(budget):
        if not isinstance(row, dict):
            raise ValueError(f"param_budget[{index}] must be an object")
        if not isinstance(row.get("name"), str) or not row["name"]:
            raise ValueError(f"param_budget[{index}].name must be a non-empty string")
        params = row.get("params")
        if (
            not isinstance(params, int)
            or isinstance(params, bool)
            or params < 0
        ):
            raise ValueError(
                f"param_budget[{index}].params must be a non-negative integer"
            )
        if not _is_number(row.get("pct")):
            raise ValueError(f"param_budget[{index}].pct must be finite")
    if sum(row["params"] for row in budget) != total_params:
        raise ValueError("param_budget params do not sum to total_params")

    expected_shape = (data["n_layers"], data["n_heads"])
    for field in ("attention_entropy", "head_ablation"):
        matrix = data.get(field)
        if not isinstance(matrix, list):
            raise ValueError(f"Probe JSON field '{field}' must be a 2D array")
        try:
            matrix_array = np.asarray(matrix, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{field} must contain numeric values") from error
        if matrix_array.shape != expected_shape:
            raise ValueError(
                f"{field} must have shape {expected_shape}, "
                f"got {matrix_array.shape}"
            )
        if not np.all(np.isfinite(matrix_array)):
            raise ValueError(f"{field} values must be finite")
        if np.any(matrix_array < 0):
            raise ValueError(f"{field} values must be non-negative")

    cka = data.get("cka")
    if not isinstance(cka, list):
        raise ValueError("Probe JSON field 'cka' must be a 2D array")
    try:
        cka_array = np.asarray(cka, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("cka must contain numeric values") from error
    cka_shape = (data["n_layers"], data["n_layers"])
    if cka_array.shape != cka_shape:
        raise ValueError(f"cka must have shape {cka_shape}, got {cka_array.shape}")
    if not np.all(np.isfinite(cka_array)):
        raise ValueError("cka values must be finite")
    if np.any(cka_array < -1e-5) or np.any(cka_array > 1.00001):
        raise ValueError("cka values must lie between 0 and 1")


def load_probe_data(path: str | Path) -> dict[str, Any]:
    """Read and validate probe JSON without importing or loading a model."""
    input_path = Path(path)
    data = json.loads(input_path.read_text(encoding="utf-8"))
    validate_probe_data(data)
    return data


def _format_params(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def _format_tick(value: float, _position: int) -> str:
    if value == 0:
        return "0"
    return _format_params(value)


def _parameter_bars(data: dict[str, Any]) -> list[dict[str, Any]]:
    ordered = sorted(data["param_budget"], key=lambda row: -row["params"])
    bars = [dict(row, merged=False) for row in ordered[:TOP_PARAMETER_COUNT]]
    remainder = ordered[TOP_PARAMETER_COUNT:]
    if remainder:
        bars.append(
            {
                "name": "other",
                "params": sum(row["params"] for row in remainder),
                "merged": True,
            }
        )
    bars.sort(key=lambda row: -row["params"])
    return bars


def _draw_heatmap(
    axis: Any,
    colorbar_axis: Any,
    values: np.ndarray,
    *,
    cmap: Colormap,
    title: str,
    colorbar_label: str,
    x_label: str = "Head",
    y_label: str = "Layer",
) -> None:
    n_layers, n_heads = values.shape
    vmax = float(values.max()) if values.size else 0.0
    norm = Normalize(vmin=0.0, vmax=vmax if vmax > 0 else 1.0)
    x_edges = np.arange(n_heads + 1) - 0.5
    y_edges = np.arange(n_layers + 1) - 0.5
    heatmap = axis.pcolormesh(
        x_edges,
        y_edges,
        values,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors="white",
        linewidth=0.45,
        antialiased=True,
    )
    axis.set_xlim(-0.5, n_heads - 0.5)
    axis.set_ylim(n_layers - 0.5, -0.5)
    axis.set_xticks(
        np.arange(n_heads),
        [str(head) for head in range(n_heads)],
    )
    axis.set_yticks(
        np.arange(n_layers),
        [str(layer) for layer in range(n_layers)],
    )
    axis.set_xlabel(x_label, fontsize=7, labelpad=3)
    axis.set_ylabel(y_label, fontsize=7, labelpad=3)
    axis.set_title(title, loc="left", fontsize=7, pad=6)
    axis.tick_params(labelsize=6, length=2.2, width=0.5, pad=1.5)
    for spine in axis.spines.values():
        spine.set_visible(False)

    colorbar = axis.figure.colorbar(heatmap, cax=colorbar_axis)
    colorbar.set_label(colorbar_label, fontsize=7, labelpad=5)
    colorbar.ax.tick_params(labelsize=6, length=2.2, width=0.5)
    colorbar.outline.set_visible(False)


def render_figure(data: dict[str, Any]) -> Figure:
    """Create a four-panel model-diagnostics figure."""
    validate_probe_data(data)
    bars = _parameter_bars(data)
    entropy = np.asarray(data["attention_entropy"], dtype=float)
    ablation = np.asarray(data["head_ablation"], dtype=float)
    cka = np.asarray(data["cka"], dtype=float)

    with matplotlib.rc_context(PUBLICATION_RC):
        figure = plt.figure(figsize=(7.2, 6.4))
        axis_budget = figure.add_axes((0.18, 0.50, 0.32, 0.415))
        axis_attention = figure.add_axes((0.61, 0.615, 0.27, 0.304))
        axis_entropy_colorbar = figure.add_axes(
            (0.895, 0.615, 0.014, 0.304)
        )
        axis_ablation = figure.add_axes((0.15, 0.095, 0.27, 0.304))
        axis_ablation_colorbar = figure.add_axes(
            (0.435, 0.095, 0.014, 0.304)
        )
        axis_cka = figure.add_axes((0.61, 0.095, 0.27, 0.304))
        axis_cka_colorbar = figure.add_axes(
            (0.895, 0.095, 0.014, 0.304)
        )

        positions = np.arange(len(bars))
        params = np.asarray([row["params"] for row in bars], dtype=float)
        colors = [
            NEUTRAL_BAR if row["merged"] else OKABE_ITO_BLUE for row in bars
        ]
        axis_budget.barh(
            positions,
            params,
            height=0.72,
            color=colors,
            linewidth=0,
        )
        axis_budget.set_yticks(
            positions,
            [row["name"] for row in bars],
            fontsize=6,
        )
        axis_budget.invert_yaxis()
        axis_budget.set_xlabel("Parameters", fontsize=7, labelpad=3)
        axis_budget.set_title(
            "Parameter budget (top 15, remainder merged)",
            loc="left",
            fontsize=7,
            pad=6,
        )
        axis_budget.xaxis.set_major_formatter(FuncFormatter(_format_tick))
        axis_budget.tick_params(axis="x", labelsize=6, length=2.5, width=0.5)
        axis_budget.tick_params(axis="y", labelsize=6, length=0, pad=3)
        axis_budget.grid(axis="x", color="#E3E3E3", linewidth=0.45)
        axis_budget.set_axisbelow(True)
        axis_budget.spines["top"].set_visible(False)
        axis_budget.spines["right"].set_visible(False)
        axis_budget.spines["left"].set_linewidth(0.55)
        axis_budget.spines["bottom"].set_linewidth(0.55)

        max_params = float(params.max()) if params.size else 0.0
        axis_budget.set_xlim(0, max_params * 1.38 if max_params else 1)
        for position, row in zip(positions, bars, strict=True):
            share = 100 * row["params"] / data["total_params"]
            label = f"{_format_params(row['params'])} ({share:.1f}%)"
            axis_budget.text(
                row["params"],
                position,
                f"  {label}",
                ha="left",
                va="center",
                fontsize=6,
                color="#222222",
                clip_on=False,
            )

        sequential = LinearSegmentedColormap.from_list(
            "okabe_ito_sequential",
            [OKABE_ITO_YELLOW, OKABE_ITO_SKY, OKABE_ITO_BLUE],
        )
        _draw_heatmap(
            axis_attention,
            axis_entropy_colorbar,
            entropy,
            cmap=sequential,
            title="Attention entropy",
            colorbar_label="Attention entropy (nats)",
        )

        ablation_palette = LinearSegmentedColormap.from_list(
            "okabe_ito_ablation",
            ["#F7F3E8", OKABE_ITO_ORANGE, OKABE_ITO_VERMILLION],
        )
        _draw_heatmap(
            axis_ablation,
            axis_ablation_colorbar,
            ablation,
            cmap=ablation_palette,
            title="Head ablation impact",
            colorbar_label="Ablation KL (nats)",
        )

        _draw_heatmap(
            axis_cka,
            axis_cka_colorbar,
            cka,
            cmap=matplotlib.colormaps["viridis_r"],
            title="Layer-wise CKA",
            colorbar_label="Linear CKA",
            x_label="Layer",
            y_label="Layer",
        )

        figure.text(
            0.018,
            0.952,
            "A",
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
        )
        figure.text(
            0.575,
            0.952,
            "B",
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
        )
        figure.text(
            0.018,
            0.432,
            "C",
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
        )
        figure.text(
            0.575,
            0.432,
            "D",
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
        )

    return figure


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render probe JSON as a four-panel publication figure."
    )
    parser.add_argument("--in", dest="input_path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output path base")
    parser.add_argument(
        "--format",
        default="svg,pdf,tex",
        help="Comma-separated output formats: svg, pdf, tex",
    )
    parser.add_argument(
        "--compile-check",
        action="store_true",
        help="Compile the generated LaTeX block with pdflatex",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    formats = normalize_formats(args.format)
    data = load_probe_data(args.input_path)
    figure = render_figure(data)
    figure_export.LATEX_CAPTION = FIGURE_CAPTION
    try:
        paths = figure_export.export_figure(
            figure,
            args.out,
            formats,
            compile_check=args.compile_check,
        )
    finally:
        plt.close(figure)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
