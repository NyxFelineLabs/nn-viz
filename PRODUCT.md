# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Researchers and engineers who already have a model `config.json` or safetensors shard and need to understand its architecture, parameter allocation, and likely modernization gaps quickly.

## Product Purpose

nn-viz turns local Transformer configuration and weight metadata into an inspectable model overview, estimated-versus-measured parameter budget, structure topology, and deterministic Architecture Lint. Optional AI analysis organizes the same evidence into narrative findings and improvement hypotheses. Success means a user can identify where capacity goes and what architecture changes are worth testing without uploading model files.

## Positioning

Netron shows what a model looks like; nn-viz shows what the model is missing. Architecture Lint is useful without an API key, account, model download, or backend.

## Operating Context

Users open the static web page, upload config and optional safetensors files in the browser, inspect diagnostics, and may optionally provide an OpenAI-compatible API configuration for narrative analysis. The Python CLI supports deeper Transformer probe JSON, publication figures, rule-based or LLM-backed reports, and reproducible examples.

## Capabilities and Constraints

- Static single-file web viewer with inline CSS and JavaScript.
- Local config, safetensors header parsing, and zero-upload inspection.
- Parameter budget, topology, and deterministic Architecture Lint remain available without any key.
- Optional AI analysis uses a user-supplied OpenAI-compatible HTTPS endpoint and localStorage.
- Python CLI covers probes, figures, reports, and JSON analysis.
- No automatic model modification, training monitoring, multi-model comparison, or interactive frontend framework.

## Brand Commitments

The product voice is direct, technical, and evidence-led. Claims must name the mechanism or measured evidence rather than use generic promotional adjectives. Model files remain local unless the user explicitly invokes an external API.

## Evidence on Hand

- Reproducible GPT-2 small example under `examples/gpt2-small/`.
- Probe JSON, SVG/PDF/LaTeX exports, HTML report, and Architecture Lint rules in the repository.
- No demo GIF or comparison screenshot exists in `assets/`; README must not link to missing assets.

## Product Principles

1. Answer “what is missing?” before selling analysis.
2. Give useful deterministic guidance before asking for credentials.
3. Keep measured numbers distinct from estimates and label assumptions.
4. Make local inspection the default and external transmission explicit.

## Accessibility & Inclusion

The interface must remain keyboard-operable, readable at 500px width without horizontal page overflow, and usable with clear text status indicators in addition to color.

