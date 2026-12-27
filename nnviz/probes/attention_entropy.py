"""Attention-distribution entropy at each layer and attention head."""

from typing import Any

import torch


def compute_attention_entropy(model: Any, text: str) -> list[list[float]]:
    """Compute mean natural-log attention entropy for one input string.

    For each batch item, the final query position attends to all key positions.
    Entropy is averaged over batch items, giving one value per layer and head.
    """
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    with torch.inference_mode():
        _, cache = model.run_with_cache(text)
        layer_entropies: list[list[float]] = []

        for layer in range(n_layers):
            pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
            if pattern.ndim != 4 or pattern.shape[1] != n_heads:
                raise ValueError(
                    f"Expected a [batch, {n_heads}, query, key] attention "
                    f"pattern for layer {layer}, got shape {tuple(pattern.shape)}"
                )

            # [batch, head, query, key] -> [batch, head, key].
            final_query_attention = pattern[:, :, -1, :]
            entropy = -torch.special.xlogy(
                final_query_attention,
                final_query_attention,
            ).sum(dim=-1)
            per_head = entropy.mean(dim=0).clamp_min(0.0)
            layer_entropies.append(per_head.tolist())

    return layer_entropies


# A short alias for callers that prefer the probe name as the function name.
attention_entropy = compute_attention_entropy

