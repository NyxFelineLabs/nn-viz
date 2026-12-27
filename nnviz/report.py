"""Build a self-contained, four-panel HTML report from probe JSON."""

from __future__ import annotations

import argparse
import html
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .analyze import EvidenceReferenceError, resolve_json_path

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
DEFAULT_ATTENTION_NOTE = (
    "mean natural-log entropy at the last query position, averaged over batch"
)
DEFAULT_PARAM_NOTE = "parameter counts after TransformerBridge deduplication"
DEFAULT_HEAD_ABLATION_NOTE = (
    "KL(original || zero-ablated head), last query position, nats"
)
DEFAULT_CKA_NOTE = "linear CKA on residual stream post-block"

_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>__MODEL__ · model diagnostics</title>
  <link rel="icon" href="data:,">
  <style>
    :root {
      --ink: #20252b;
      --muted: #5d6670;
      --line: #dce2e8;
      --paper: #ffffff;
      --canvas: #f3f5f7;
      --accent: #0072b2;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background: var(--canvas);
      font-family: Arial, Helvetica, sans-serif;
      font-size: 14px;
      line-height: 1.45;
    }
    .report {
      width: min(1440px, 100%);
      margin: 0 auto;
      padding: 22px 24px 18px;
    }
    .report-header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 24px;
      margin-bottom: 16px;
    }
    .kicker {
      margin: 0 0 2px;
      color: var(--accent);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.09em;
      text-transform: uppercase;
    }
    h1 {
      margin: 0;
      font-size: clamp(24px, 3vw, 34px);
      line-height: 1.15;
      letter-spacing: -0.025em;
    }
    .subtitle {
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 12px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(92px, auto));
      gap: 8px;
    }
    .metric {
      min-width: 92px;
      padding: 8px 11px;
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 7px;
    }
    .metric-label {
      display: block;
      margin-bottom: 2px;
      color: var(--muted);
      font-size: 10px;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .metric-value {
      display: block;
      font-size: 16px;
      font-variant-numeric: tabular-nums;
      line-height: 1.2;
    }
    .chart-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.16fr) minmax(0, 1fr);
      gap: 14px;
    }
    .panel {
      min-width: 0;
      padding: 10px 12px 8px;
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 8px;
      break-inside: avoid;
    }
    .panel-heading {
      display: flex;
      align-items: baseline;
      gap: 9px;
      min-height: 24px;
      padding: 0 2px 2px;
    }
    .panel-label {
      font-size: 14px;
      font-weight: 800;
      line-height: 1;
    }
    .panel-title {
      margin: 0;
      font-size: 13px;
      font-weight: 600;
    }
    .plot { width: 100%; height: 360px; }
    .plot-error {
      display: grid;
      place-items: center;
      height: 100%;
      color: var(--muted);
      text-align: center;
    }
    .notes {
      margin-top: 13px;
      padding: 10px 12px 9px;
      color: var(--muted);
      background: rgba(255, 255, 255, 0.64);
      border-top: 1px solid var(--line);
      font-size: 10px;
    }
    .notes-title {
      margin: 0 0 5px;
      color: var(--ink);
      font-size: 10px;
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }
    .note-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 3px 24px;
      margin: 0;
    }
    .note-row { display: flex; gap: 6px; min-width: 0; }
    .note-row dt { flex: 0 0 auto; color: var(--ink); font-weight: 700; }
    .note-row dd { min-width: 0; margin: 0; overflow-wrap: anywhere; }
    .analysis {
      margin-top: 14px;
      padding: 14px 16px 16px;
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    .analysis-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
    }
    .analysis-kicker {
      margin: 0 0 2px;
      color: var(--accent);
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    .analysis h2 { margin: 0; font-size: 18px; line-height: 1.25; }
    .analysis-badges { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 6px; }
    .analysis-badge {
      padding: 3px 8px;
      color: #34404a;
      background: #eef2f5;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.03em;
    }
    .analysis-summary {
      max-width: 1100px;
      margin: 10px 0 12px;
      color: #34404a;
      font-size: 13px;
      white-space: pre-wrap;
    }
    .analysis-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }
    .analysis-column h3 {
      margin: 0 0 6px;
      padding-bottom: 4px;
      border-bottom: 1px solid var(--line);
      font-size: 12px;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .analysis-list { margin: 0; padding-left: 20px; }
    .analysis-list li { margin: 0 0 10px; padding-left: 2px; }
    .analysis-list li:last-child { margin-bottom: 0; }
    .analysis-text { margin: 0; }
    .verification {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 11px;
    }
    .evidence-values { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 5px; }
    .evidence-chip {
      display: inline-flex;
      align-items: baseline;
      gap: 4px;
      max-width: 100%;
      padding: 2px 6px;
      color: #29475b;
      background: #eef5f9;
      border: 1px solid #d5e4ed;
      border-radius: 4px;
      font-size: 9px;
      overflow-wrap: anywhere;
    }
    .evidence-chip code { font-family: Consolas, "Courier New", monospace; }
    .evidence-chip strong { color: #17384d; font-variant-numeric: tabular-nums; }
    .evidence-unresolved { color: #9b3d32; background: #fbefed; border-color: #efd3cf; }
    @media (max-width: 920px) {
      .report-header { align-items: flex-start; flex-direction: column; }
      .metrics { width: 100%; grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .chart-grid { grid-template-columns: 1fr; }
      .note-list { grid-template-columns: 1fr; }
      .analysis-grid { grid-template-columns: 1fr; }
    }
    @media print {
      body { background: white; }
      .report { width: 100%; padding: 0; }
      .panel, .metric { box-shadow: none; }
    }
  </style>
</head>
<body>
  <main class="report">
    <header class="report-header">
      <div>
        <p class="kicker">Neural network diagnostics</p>
        <h1>__MODEL__</h1>
        <p class="subtitle">Parameter allocation, attention behavior, and layer-wise representation structure.</p>
      </div>
      <div class="metrics" aria-label="Model summary">
        <div class="metric"><span class="metric-label">Model</span><strong class="metric-value">__MODEL__</strong></div>
        <div class="metric"><span class="metric-label">Layers</span><strong class="metric-value">__N_LAYERS__</strong></div>
        <div class="metric"><span class="metric-label">Heads</span><strong class="metric-value">__N_HEADS__</strong></div>
        <div class="metric"><span class="metric-label">Total params</span><strong class="metric-value">__TOTAL_PARAMS__</strong></div>
      </div>
    </header>

    <section class="chart-grid" aria-label="Probe visualizations">
      <article class="panel">
        <div class="panel-heading"><span class="panel-label">A</span><h2 class="panel-title">Parameter budget</h2></div>
        <div id="chart-budget" class="plot" role="img" aria-label="Horizontal parameter budget bars"></div>
      </article>
      <article class="panel">
        <div class="panel-heading"><span class="panel-label">B</span><h2 class="panel-title">Attention entropy</h2></div>
        <div id="chart-entropy" class="plot" role="img" aria-label="Attention entropy heatmap"></div>
      </article>
      <article class="panel">
        <div class="panel-heading"><span class="panel-label">C</span><h2 class="panel-title">Head ablation impact</h2></div>
        <div id="chart-ablation" class="plot" role="img" aria-label="Head ablation KL heatmap"></div>
      </article>
      <article class="panel">
        <div class="panel-heading"><span class="panel-label">D</span><h2 class="panel-title">Layer-wise CKA</h2></div>
        <div id="chart-cka" class="plot" role="img" aria-label="Linear CKA heatmap"></div>
      </article>
    </section>

    <footer class="notes" aria-label="Method notes">
      <h2 class="notes-title">Method notes</h2>
      <dl class="note-list">__NOTES_HTML__</dl>
    </footer>
    __ANALYSIS_HTML__
  </main>

  <script src="__PLOTLY_CDN__" charset="utf-8"></script>
  <script>
    "use strict";
    const PROBE_DATA = __PROBE_DATA__;
    const REPORT_BARS = __REPORT_BARS__;

    const BLUE = "#0072B2";
    const NEUTRAL = "#7A7A7A";
    const INK = "#222222";
    const FONT = { family: "Arial, Helvetica, sans-serif", color: INK, size: 11 };
    const PLOT_CONFIG = {
      responsive: true,
      displayLogo: false,
      displayModeBar: false,
      scrollZoom: false
    };

    function baseLayout() {
      return {
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#ffffff",
        font: FONT,
        showlegend: false,
        hoverlabel: {
          bgcolor: "#ffffff",
          bordercolor: "#b9c2cb",
          font: { family: FONT.family, color: INK, size: 12 }
        }
      };
    }

    function exactStrings(matrix) {
      return matrix.map(function(row) {
        return row.map(function(value) { return String(value); });
      });
    }

    function renderBudget() {
      const labels = REPORT_BARS.map(function(row) { return row.name; });
      const values = REPORT_BARS.map(function(row) { return row.params; });
      const annotations = REPORT_BARS.map(function(row) { return row.label; });
      const custom = REPORT_BARS.map(function(row) { return [row.params_exact, row.pct]; });
      const maxValue = Math.max.apply(null, values);

      const layout = baseLayout();
      layout.margin = { l: 148, r: 28, t: 8, b: 50 };
      layout.xaxis = {
        title: { text: "Parameters", standoff: 8 },
        range: [0, maxValue * 1.38],
        tickformat: ".3s",
        gridcolor: "#e3e3e3",
        gridwidth: 1,
        zeroline: false,
        fixedrange: true,
        automargin: true
      };
      layout.yaxis = {
        autorange: "reversed",
        ticks: "",
        tickfont: { size: 10 },
        fixedrange: true,
        automargin: true
      };

      window.Plotly.newPlot("chart-budget", [{
        type: "bar",
        orientation: "h",
        x: values,
        y: labels,
        text: annotations,
        textposition: "outside",
        cliponaxis: false,
        textfont: { size: 10, color: INK },
        marker: {
          color: REPORT_BARS.map(function(row) {
            return row.merged ? NEUTRAL : BLUE;
          }),
          line: { width: 0 }
        },
        customdata: custom,
        hovertemplate: "<b>%{y}</b><br>params: %{customdata[0]}<br>pct: %{customdata[1]}<extra></extra>"
      }], layout, PLOT_CONFIG);
    }

    function renderHeatmap(id, values, options) {
      const sideLabels = Array.from({ length: options.columns }, function(_, index) {
        return String(index);
      });
      const rowLabels = Array.from({ length: options.rows }, function(_, index) {
        return String(index);
      });
      const layout = baseLayout();
      layout.margin = { l: 54, r: 88, t: 8, b: 50 };
      layout.xaxis = {
        title: { text: options.xTitle, standoff: 7 },
        tickmode: "array",
        tickvals: sideLabels,
        ticktext: sideLabels,
        ticks: "",
        showgrid: false,
        zeroline: false,
        fixedrange: true
      };
      layout.yaxis = {
        title: { text: options.yTitle, standoff: 7 },
        autorange: "reversed",
        tickmode: "array",
        tickvals: rowLabels,
        ticktext: rowLabels,
        ticks: "",
        showgrid: false,
        zeroline: false,
        fixedrange: true
      };

      const trace = {
        type: "heatmap",
        z: values,
        x: sideLabels,
        y: rowLabels,
        customdata: exactStrings(values),
        xgap: 1,
        ygap: 1,
        zmin: options.zmin,
        zmax: options.zmax,
        colorscale: options.colorscale,
        colorbar: {
          title: { text: options.colorbar, side: "right", font: { size: 11 } },
          thickness: 14,
          len: 0.96,
          outlinewidth: 0,
          tickfont: { size: 10 }
        },
        hovertemplate: options.hovertemplate
      };
      if (options.reversescale) {
        trace.reversescale = true;
      }
      window.Plotly.newPlot(id, [trace], layout, PLOT_CONFIG);
    }

    function renderPlots() {
      renderBudget();
      renderHeatmap("chart-entropy", PROBE_DATA.attention_entropy, {
        rows: PROBE_DATA.n_layers,
        columns: PROBE_DATA.n_heads,
        xTitle: "Head",
        yTitle: "Layer",
        zmin: 0,
        zmax: Math.max.apply(null, PROBE_DATA.attention_entropy.flat()),
        colorscale: [[0, "#F0E442"], [0.5, "#56B4E9"], [1, "#0072B2"]],
        colorbar: "Attention entropy (nats)",
        hovertemplate: "<b>Layer %{y} · Head %{x}</b><br>Attention entropy: %{customdata} nats<extra></extra>"
      });
      renderHeatmap("chart-ablation", PROBE_DATA.head_ablation, {
        rows: PROBE_DATA.n_layers,
        columns: PROBE_DATA.n_heads,
        xTitle: "Head",
        yTitle: "Layer",
        zmin: 0,
        zmax: Math.max.apply(null, PROBE_DATA.head_ablation.flat()),
        colorscale: [[0, "#F7F3E8"], [0.5, "#E69F00"], [1, "#D55E00"]],
        colorbar: "Ablation KL (nats)",
        hovertemplate: "<b>Layer %{y} · Head %{x}</b><br>Ablation KL: %{customdata} nats<extra></extra>"
      });
      renderHeatmap("chart-cka", PROBE_DATA.cka, {
        rows: PROBE_DATA.n_layers,
        columns: PROBE_DATA.n_layers,
        xTitle: "Layer",
        yTitle: "Layer",
        zmin: 0,
        zmax: 1,
        colorscale: "Viridis",
        reversescale: true,
        colorbar: "Linear CKA",
        hovertemplate: "<b>Layer %{y} · Layer %{x}</b><br>Linear CKA: %{customdata}<extra></extra>"
      });
    }

    function showPlotlyError() {
      ["chart-budget", "chart-entropy", "chart-ablation", "chart-cka"].forEach(function(id) {
        const target = document.getElementById(id);
        target.textContent = "Plotly.js could not be loaded from the CDN.";
        target.className = "plot plot-error";
      });
    }

    if (window.Plotly) {
      renderPlots();
    } else {
      showPlotlyError();
    }
  </script>
</body>
</html>
"""


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_probe_data(data: Any) -> None:
    """Validate fields needed by the report."""
    if not isinstance(data, dict):
        raise ValueError("Probe JSON must contain an object at its root")
    if not isinstance(data.get("model"), str) or not data["model"]:
        raise ValueError("Probe JSON field 'model' must be a non-empty string")
    for field in ("n_layers", "n_heads", "total_params"):
        value = data.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Probe JSON field '{field}' must be a positive integer")

    budget = data.get("param_budget")
    if not isinstance(budget, list) or not budget:
        raise ValueError("Probe JSON field 'param_budget' must be a non-empty list")
    for index, row in enumerate(budget):
        if not isinstance(row, dict):
            raise ValueError(f"param_budget[{index}] must be an object")
        if not isinstance(row.get("name"), str) or not row["name"]:
            raise ValueError(f"param_budget[{index}].name must be non-empty")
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
    if sum(row["params"] for row in budget) != data["total_params"]:
        raise ValueError("param_budget params do not sum to total_params")

    matrices = (
        ("attention_entropy", (data["n_layers"], data["n_heads"])),
        ("head_ablation", (data["n_layers"], data["n_heads"])),
        ("cka", (data["n_layers"], data["n_layers"])),
    )
    for field, expected_shape in matrices:
        matrix = data.get(field)
        if not isinstance(matrix, list):
            raise ValueError(f"Probe JSON field '{field}' must be a 2D array")
        try:
            rows = [len(row) for row in matrix]
        except TypeError as error:
            raise ValueError(f"{field} must be a 2D array") from error
        shape = (len(matrix), rows[0] if rows else 0)
        if any(length != shape[1] for length in rows) or shape != expected_shape:
            raise ValueError(
                f"{field} must have shape {expected_shape}, got ragged/other {shape}"
            )
        if any(not _is_number(value) for row in matrix for value in row):
            raise ValueError(f"{field} values must be finite numbers")


def _format_params(value: float) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def _bar_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    ordered = sorted(data["param_budget"], key=lambda row: -row["params"])
    bars = [
        {
            "name": row["name"],
            "params": row["params"],
            "pct": row["pct"],
            "merged": False,
        }
        for row in ordered[:15]
    ]
    remainder = ordered[15:]
    if remainder:
        bars.append(
            {
                "name": "other",
                "params": sum(row["params"] for row in remainder),
                "pct": sum(row["pct"] for row in remainder),
                "merged": True,
            }
        )
    bars.sort(key=lambda row: -row["params"])
    for row in bars:
        percent = 100 * row["params"] / data["total_params"]
        row["label"] = f"{_format_params(row['params'])} ({percent:.1f}%)"
        row["params_exact"] = f"{row['params']:,}"
        row["pct"] = f"{row['pct']:.4f} ({100 * row['pct']:.4f}%)"
    return bars


def _notes_html(data: dict[str, Any]) -> str:
    notes = (
        ("Parameter budget", data.get("param_note", DEFAULT_PARAM_NOTE)),
        (
            "Attention entropy",
            data.get("attention_entropy_note", DEFAULT_ATTENTION_NOTE),
        ),
        (
            "Head ablation",
            data.get("head_ablation_note", DEFAULT_HEAD_ABLATION_NOTE),
        ),
        ("CKA", data.get("cka_note", DEFAULT_CKA_NOTE)),
    )
    return "".join(
        '<div class="note-row">'
        f"<dt>{html.escape(str(label))}</dt>"
        f"<dd>{html.escape(str(note))}</dd>"
        "</div>"
        for label, note in notes
    )


def _evidence_values_html(refs: Any, data: dict[str, Any]) -> str:
    if not isinstance(refs, list):
        return ""
    chips: list[str] = []
    for ref in refs:
        if not isinstance(ref, str) or not ref:
            continue
        try:
            value = resolve_json_path(data, ref)
        except EvidenceReferenceError:
            chips.append(
                '<span class="evidence-chip evidence-unresolved">'
                f"<code>{html.escape(ref)}</code><strong>unresolved</strong>"
                "</span>"
            )
            continue
        if not _is_number(value):
            chips.append(
                '<span class="evidence-chip evidence-unresolved">'
                f"<code>{html.escape(ref)}</code><strong>non-scalar</strong>"
                "</span>"
            )
            continue
        displayed = f"{value:,}" if isinstance(value, int) else json.dumps(value)
        chips.append(
            '<span class="evidence-chip" title="Value resolved from out.json">'
            f"<code>{html.escape(ref)}</code>"
            f"<strong>{html.escape(displayed)}</strong>"
            "</span>"
        )
    return '<div class="evidence-values">' + "".join(chips) + "</div>"


def _analysis_items_html(items: Any, *, hypotheses: bool, data: dict[str, Any]) -> str:
    if not isinstance(items, list):
        return ""
    rendered: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        verification = ""
        if hypotheses and isinstance(item.get("verification"), str):
            verification = (
                '<p class="verification"><strong>Verification:</strong> '
                f"{html.escape(item['verification'])}</p>"
            )
        rendered.append(
            "<li>"
            f'<p class="analysis-text">{html.escape(text)}</p>'
            f"{verification}"
            f"{_evidence_values_html(item.get('evidence_refs'), data)}"
            "</li>"
        )
    return "".join(rendered)


def _analysis_html(data: dict[str, Any]) -> str:
    analysis = data.get("llm_analysis")
    if not isinstance(analysis, dict):
        return ""

    summary = analysis.get("summary")
    summary_text = summary if isinstance(summary, str) else ""
    source = analysis.get("source")
    source_text = source if isinstance(source, str) and source else "unknown"
    validated = analysis.get("validated") is True
    status_text = "validated" if validated else "needs review"
    findings = _analysis_items_html(
        analysis.get("findings"),
        hypotheses=False,
        data=data,
    )
    hypotheses = _analysis_items_html(
        analysis.get("hypotheses"),
        hypotheses=True,
        data=data,
    )
    return (
        '<section class="analysis" id="llm-analysis" aria-label="Evidence-constrained analysis">'
        '<div class="analysis-header"><div>'
        '<p class="analysis-kicker">Evidence-constrained analysis</p>'
        "<h2>Narrative interpretation</h2>"
        "</div>"
        '<div class="analysis-badges">'
        f'<span class="analysis-badge">source: {html.escape(source_text)}</span>'
        f'<span class="analysis-badge">validation: {html.escape(status_text)}</span>'
        "</div></div>"
        f'<p class="analysis-summary">{html.escape(summary_text)}</p>'
        '<div class="analysis-grid">'
        '<div class="analysis-column"><h3>Findings</h3>'
        f'<ol class="analysis-list">{findings}</ol></div>'
        '<div class="analysis-column"><h3>Improvement hypotheses</h3>'
        f'<ol class="analysis-list">{hypotheses}</ol></div>'
        "</div></section>"
    )


def _script_json(value: Any) -> str:
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (
        serialized.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def build_report(data: dict[str, Any]) -> str:
    """Return one HTML document containing data and Plotly rendering code."""
    validate_probe_data(data)
    replacements = {
        "__MODEL__": html.escape(data["model"]),
        "__N_LAYERS__": str(data["n_layers"]),
        "__N_HEADS__": str(data["n_heads"]),
        "__TOTAL_PARAMS__": f"{data['total_params']:,}",
        "__NOTES_HTML__": _notes_html(data),
        "__ANALYSIS_HTML__": _analysis_html(data),
        "__PROBE_DATA__": _script_json(data),
        "__REPORT_BARS__": _script_json(_bar_rows(data)),
        "__PLOTLY_CDN__": PLOTLY_CDN,
    }
    report = _HTML_TEMPLATE
    for marker, value in replacements.items():
        report = report.replace(marker, value)
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a four-panel HTML diagnostic report from probe JSON."
    )
    parser.add_argument("--in", dest="input_path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output HTML path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    data = json.loads(args.input_path.read_text(encoding="utf-8"))
    report = build_report(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
