"""Publication-ready figure export and optional LaTeX compilation checks."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib import font_manager
from matplotlib.figure import Figure

PUBLICATION_RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 6.0,
    "font.weight": "normal",
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "axes.titlecolor": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "nnviz",
    "axes.unicode_minus": False,
}

FORMATS = ("svg", "pdf", "tex")
FONT_FAMILY = "DejaVu Sans"
LATEX_CAPTION = "GPT-2 small parameter budget and per-head attention entropy."
LATEX_LABEL = "fig:model_diagnostics"


def normalize_formats(formats: str | Iterable[str]) -> tuple[str, ...]:
    """Normalize a comma-separated or iterable format request."""
    if isinstance(formats, str):
        requested = [item.strip().lower() for item in formats.split(",")]
    else:
        requested = [str(item).strip().lower() for item in formats]

    requested = [item for item in requested if item]
    if not requested:
        raise ValueError("At least one output format is required")

    unknown = sorted(set(requested) - set(FORMATS))
    if unknown:
        raise ValueError(
            f"Unsupported format(s): {', '.join(unknown)}; "
            f"choose from {', '.join(FORMATS)}"
        )
    return tuple(dict.fromkeys(requested))


def _font_face(font_path: Path, weight: str) -> str:
    encoded = base64.b64encode(font_path.read_bytes()).decode("ascii")
    return (
        "@font-face {"
        f"font-family: '{FONT_FAMILY}';"
        f"src: url(data:font/ttf;base64,{encoded}) format('truetype');"
        f"font-style: normal; font-weight: {weight};"
        "}"
    )


def _embed_svg_fonts(svg_path: Path) -> None:
    """Embed regular and bold fonts while retaining editable SVG text."""
    regular = Path(
        font_manager.findfont(
            font_manager.FontProperties(family=FONT_FAMILY, weight="normal"),
            fallback_to_default=False,
        )
    )
    bold = Path(
        font_manager.findfont(
            font_manager.FontProperties(family=FONT_FAMILY, weight="bold"),
            fallback_to_default=False,
        )
    )
    style = (
        '<style type="text/css"><![CDATA[\n'
        f"{_font_face(regular, '400')}\n"
        f"{_font_face(bold, '700')}\n"
        "]]></style>\n"
    )

    svg = svg_path.read_text(encoding="utf-8")
    root_start = svg.find("<svg")
    if root_start < 0:
        raise RuntimeError(f"Generated SVG has no root element: {svg_path}")
    root_end = svg.find(">", root_start)
    if root_end < 0:
        raise RuntimeError(f"Generated SVG has a malformed root element: {svg_path}")
    svg = svg[: root_end + 1] + "\n" + style + svg[root_end + 1 :]
    svg_path.write_text(svg, encoding="utf-8")


def _latex_block(pdf_name: str) -> str:
    return (
        "\\begin{figure}[htbp]\n"
        "  \\centering\n"
        f"  \\includegraphics{{{pdf_name}}}\n"
        f"  \\caption{{{LATEX_CAPTION}}}\n"
        f"  \\label{{{LATEX_LABEL}}}\n"
        "\\end{figure}\n"
    )


def compile_latex(tex_path: Path, timeout: int = 120) -> None:
    """Compile an includable figure block through a temporary wrapper document."""
    executable = shutil.which("pdflatex")
    if executable is None:
        raise RuntimeError(
            "--compile-check requested, but pdflatex was not found on PATH"
        )

    tex_path = tex_path.resolve()
    with tempfile.TemporaryDirectory(prefix="nnviz-latex-") as temporary_directory:
        build_directory = Path(temporary_directory)
        wrapper = build_directory / "compile-check.tex"
        wrapper.write_text(
            "\\documentclass{article}\n"
            "\\usepackage{graphicx}\n"
            "\\pagestyle{empty}\n"
            "\\begin{document}\n"
            f"\\input{{{tex_path.name}}}\n"
            "\\end{document}\n",
            encoding="utf-8",
        )

        environment = os.environ.copy()
        inherited = environment.get("TEXINPUTS", "")
        environment["TEXINPUTS"] = (
            f"{tex_path.parent}{os.pathsep}{inherited}{os.pathsep}"
        )
        completed = subprocess.run(
            [
                executable,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                wrapper.name,
            ],
            cwd=build_directory,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            diagnostic = "\n".join(
                part.strip() for part in (completed.stdout, completed.stderr) if part
            )
            raise RuntimeError(
                "pdflatex compile check failed:\n"
                + "\n".join(diagnostic.splitlines()[-40:])
            )


def export_figure(
    figure: Figure,
    output_base: str | Path,
    formats: str | Iterable[str],
    *,
    compile_check: bool = False,
) -> list[Path]:
    """Write a figure in each requested format and optionally check its LaTeX."""
    requested_formats = normalize_formats(formats)
    if compile_check and "tex" not in requested_formats:
        raise ValueError("compile_check requires the tex output format")

    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    with matplotlib.rc_context(PUBLICATION_RC):
        for output_format in requested_formats:
            path = base.with_name(f"{base.name}.{output_format}")
            if output_format == "svg":
                figure.savefig(
                    path,
                    format="svg",
                    metadata={"Date": None},
                )
                _embed_svg_fonts(path)
            elif output_format == "pdf":
                figure.savefig(
                    path,
                    format="pdf",
                    metadata={"Creator": "nnviz", "CreationDate": None},
                )
            else:
                pdf_name = base.with_name(f"{base.name}.pdf").name
                path.write_text(_latex_block(pdf_name), encoding="utf-8")
            generated.append(path)

    if compile_check:
        tex_path = base.with_name(f"{base.name}.tex")
        compile_latex(tex_path)

    return generated

