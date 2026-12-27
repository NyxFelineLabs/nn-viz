---
name: nnviz
description: Instrument-bench diagnostics for Transformer architecture review
colors:
  ink: "#14262d"
  ink-soft: "#29434c"
  paper: "#f3f5f2"
  surface: "#ffffff"
  primary: "#a5410a"
  primary-deep: "#77300a"
  teal: "#006f67"
  line: "#c8d4d1"
  warning: "#9b5200"
  danger: "#9f3029"
typography:
  display:
    fontFamily: "Iowan Old Style, Palatino Linotype, Palatino, Georgia, serif"
    fontSize: "clamp(2.35rem, 5vw, 4.25rem)"
    fontWeight: 700
    lineHeight: 0.98
    letterSpacing: "-0.035em"
  body:
    fontFamily: "Aptos, Segoe UI, Microsoft YaHei, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: "Aptos, Segoe UI, Microsoft YaHei, sans-serif"
    fontSize: "10px"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "0.04em"
  data:
    fontFamily: "Cascadia Mono, SFMono-Regular, Consolas, monospace"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.35
rounded:
  small: "6px"
  medium: "12px"
  large: "16px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "16px"
  lg: "24px"
  xl: "36px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "#ffffff"
    rounded: "{rounded.small}"
    padding: "10px 18px"
  button-primary-hover:
    backgroundColor: "{colors.primary-deep}"
    textColor: "#ffffff"
    rounded: "{rounded.small}"
    padding: "10px 18px"
---

# Design System: nnviz

## Overview

**Creative North Star: “The Instrument Bench”**

The interface should feel like a calibrated instrument on a research bench: calm enough for dense inspection, with one strong signal color reserved for action and attention. Editorial serif titles give the tool a point of view, while data and controls stay plain, compact, and exact.

The page is a single-column diagnostic workspace. The header establishes identity, the upload bay is the unmistakable initial action, and loaded content reads as one continuous technical document rather than a collection of interchangeable dashboard cards. Architecture Lint is the visual peak after the overview and budget.

**Key Characteristics:**

- Flat limestone workspace with a solid ink masthead.
- Signal-orange actions and teal evidence accents.
- Full-border surfaces with one restrained elevation vocabulary.
- Tabular numbers and monospaced measurement values.

## Colors

The palette pairs deep blue-green ink with cool limestone, signal orange, and Okabe–Ito data colors.

### Primary

- **Signal Orange** (`#a5410a`): primary buttons and the most important action.
- **Deep Signal** (`#77300a`): hover/pressed action state.

### Secondary

- **Evidence Teal** (`#006f67`): successful checks, structured evidence, and focus support.

### Neutral

- **Bench Ink** (`#14262d`): masthead, display type, and high-emphasis text.
- **Soft Ink** (`#29434c`): secondary headings and metadata.
- **Limestone Paper** (`#f3f5f2`): page background.
- **Instrument White** (`#ffffff`): inspectable surfaces.
- **Calibration Line** (`#c8d4d1`): borders and dividers.

### Named Rules

**The One Signal Rule.** Orange marks actions and immediate attention; it is never used as ambient decoration.

## Typography

**Display / Body / Data Fonts:** Iowan Old Style/Palatino/Georgia for the product title, Aptos/Segoe UI for controls and prose, and Cascadia Mono for measured values and path-like evidence.

### Hierarchy

- **Display** (700, fluid 2.35–4.25rem, 0.98 line-height): masthead only.
- **Headline** (700, 24–32px): Architecture Lint and major section identity.
- **Title** (650, 15–19px): panel and result titles.
- **Body** (400–600, 12–14px): explanations and controls.
- **Data** (600, tabular): parameter values, dimensions, masks, and counts.

## Layout

A centered single column up to 1180px with 22px desktop and 13px mobile gutters. The initial screen prioritizes masthead and upload bay. Loaded panels use a 16–24px vertical rhythm, with more space before a new section than between its heading and content. The 760px breakpoint collapses metadata grids and the AI form; the 460px breakpoint collapses remaining multi-column groups.

## Elevation & Depth

Surfaces use a 1px calibration border plus a low, soft ambient shadow. Lint is raised only through a stronger full teal outline and larger title, not a one-sided accent.

**Shadow Vocabulary**

- `surface`: `0 10px 30px rgba(20, 38, 45, 0.06)` for loaded work surfaces.
- `interaction`: short focus ring or hover tint only.

## Shapes

Small controls use 6px corners, work surfaces use 12px, and major wrappers use 16px. Borders are complete; status and emphasis are expressed with full tinted surfaces, pills, or labels.

## Components

- **Primary button:** signal-orange fill, white text, 6px radius, visible offset-free focus ring.
- **Secondary button:** white surface, ink text, teal-tinted border, same height and radius.
- **Inputs:** white fields with full calibration border; focus uses orange outline plus ink keyline.
- **Lint panel:** raised full-border surface, largest section title, persistent no-AI statement, status pills, and inline “why it matters” text.
- **AI panel:** quieter white surface with three stacked configuration fields, one save action, and local key-collapse summary.
- **Data surfaces:** white or pale teal fields with tabular numerals; no decorative monospace outside data/code.

## Do's and Don'ts

### Do:

- **Do** use full borders, tinted surfaces, and typography to establish hierarchy.
- **Do** keep numeric measurements aligned with tabular numerals.
- **Do** preserve one clear primary action per state.
- **Do** verify layouts at desktop and 500px without page overflow.

### Don't:

- **Don't** use blue-purple gradients.
- **Don't** use glassmorphism, decorative blur, or translucent floating panes.
- **Don't** build pages from repeated same-size bento cards.
- **Don't** use a colored left-border accent on cards or callouts.
- **Don't** use monospace as costume outside code, paths, or measurements.

