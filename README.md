# nn-viz

**Netron tells you what a model looks like. nn-viz tells you what it's missing.**

[![License: not specified](https://img.shields.io/badge/License-not%20specified-lightgrey)](https://github.com/NyxFelineLabs/nn-viz)
[![GitHub stars](https://img.shields.io/github/stars/NyxFelineLabs/nn-viz)](https://github.com/NyxFelineLabs/nn-viz/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/NyxFelineLabs/nn-viz)](https://github.com/NyxFelineLabs/nn-viz/commits/main)

**[Try the browser demo](https://nyxfelinelabs.github.io/nn-viz/)** — upload a local `config.json` and inspect the model without sending the file anywhere.

## What is this?

nn-viz is a Transformer diagnostics toolkit for researchers and engineers. It reads a local configuration and optional safetensors headers, then shows parameter allocation, model topology, and concrete architecture gaps. The same probe data can be rendered as publication-ready figures, a self-contained HTML report, or evidence-constrained JSON.

The browser workflow has two layers:

- **No-key diagnostics:** model overview, estimated/measured parameter budget, structure topology, and Architecture Lint.
- **Optional AI review:** send the compact evidence and Architecture Lint results to your own OpenAI-compatible endpoint.

## Quick Start

### Browser demo

1. Open <https://nyxfelinelabs.github.io/nn-viz/>.
2. Upload `config.json`, optionally with one or more `.safetensors` shards.
3. Read Architecture Lint first. It requires no account, key, model download, or server.

### Local CLI

```bash
uv pip install -e .
python -m nnviz.probe --model gpt2-small --out out.json
python -m nnviz.render --in out.json --out fig --format svg,pdf,tex
python -m nnviz.analyze --in out.json --out out.json
python -m nnviz.report --in out.json --out report.html
```

The reproducible GPT-2 small example lives in [`examples/gpt2-small/`](examples/gpt2-small/) and can be regenerated with `bash examples/gpt2-small/run.sh`.

## Why nn-viz?

**Architecture Lint is the core feature, and it never needs an API key.** It turns architecture knowledge into six deterministic checks with a current value, a practical recommendation, and a plain-language reason the change matters:

- positional encoding and RoPE;
- grouped-query or multi-query attention;
- modern MLP activations;
- RMSNorm versus LayerNorm;
- tied input/output embeddings;
- context length.

The model overview, parameter budget, and topology work from local files. Safetensors inspection reads only the header JSON, so multi-gigabyte weight files do not need to be loaded into memory. Python callers can also run `nnviz-analyze` without a key; that CLI falls back to deterministic rule-based JSON analysis.

## Features

- **Keep model files local** — browser inspection uses `File.slice` and never uploads config, tensor metadata, or weights.
- **Separate estimates from measurements** — compare config-derived estimates against safetensors header counts and highlight differences above one percent.
- **Find missing architecture pieces** — Architecture Lint states what failed, why it matters, and what to test next.
- **Inspect capacity and depth** — parameter budget bars and a compact topology expose where parameters go and how blocks connect.
- **Run deeper Transformer probes** — parameter budget, attention entropy, head ablation, and layer-wise CKA are available through the Python CLI.
- **Export usable artifacts** — SVG, PDF, LaTeX, self-contained HTML, Markdown, and structured probe JSON.

## Optional AI configuration

AI analysis uses one OpenAI-compatible form. The browser sends its system prompt and compact evidence to:

```text
POST {base_url}/chat/completions
Authorization: Bearer {api_key}
```

Example fields:

| Field | Example |
| --- | --- |
| Base URL | `https://api.deepseek.com/v1` |
| Model | `deepseek-chat` |
| API key | your provider key |

The final URL is formed without duplicate slashes and without repeating `/chat/completions`. HTTP requests must use HTTPS. `Base URL`, model, and key are stored only in this browser's localStorage (`nnviz_api_base_url`, `nnviz_api_model`, `nnviz_api_key`); the key is sent only to the configured endpoint when you click **AI 分析**.

Every AI improvement must reference one Architecture Lint rule. Responses that are not valid JSON or contain an unknown `lint_ref` are rejected or discard the invalid item. AI output is narrative organization, not a replacement for deterministic inspection.

## Scope and limits

- The browser viewer targets Transformer decoder configurations, with strongest support for GPT-2-style and Llama-style layouts.
- The reproducible CLI example is GPT-2 small.
- `.pt` and `.pth` pickle files are rejected with a safetensors prompt; tensor values are never visualized.
- AI analysis is single-turn, OpenAI-compatible only, and does not edit configuration or generate patches.
- Results identify hypotheses to test; they do not prove a model change will improve a downstream task.
- There is no interactive training monitor, multi-model comparison view, 3D visualization, or automatic repair pipeline.

