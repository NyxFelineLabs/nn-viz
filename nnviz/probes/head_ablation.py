"""Output-distribution impact of zero-ablating individual attention heads."""

from typing import Any

import torch

HEAD_ABLATION_NOTE = (
    "KL(original || zero-ablated head), last query position, nats"
)


def _zero_head_hook(head: int):
    def zero_head(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
        del hook
        patched_pattern = pattern.clone()
        patched_pattern[:, head, :, :] = 0
        return patched_pattern

    return zero_head


def compute_head_ablation(model: Any, text: str | list[str]) -> list[list[float]]:
    """Return mean last-query KL impact for every layer and attention head.

    The original distribution comes from the unmodified forward pass. Each
    ablation re-runs the supplied text batch with one head's attention pattern
    set to zero; probabilities of the original distribution weight the KL.
    """
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    results: list[list[float]] = []

    with torch.inference_mode():
        original_logits, cache = model.run_with_cache(text)
        original_log_probs = torch.log_softmax(
            original_logits[:, -1, :].double(),
            dim=-1,
        )
        original_probs = original_log_probs.exp()

        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.attn.hook_pattern"
            original_pattern = cache[hook_name]
            if original_pattern.ndim != 4 or original_pattern.shape[1] != n_heads:
                raise ValueError(
                    f"Expected a [batch, {n_heads}, query, key] attention "
                    f"pattern for layer {layer}, got shape "
                    f"{tuple(original_pattern.shape)}"
                )

            layer_results: list[float] = []
            for head in range(n_heads):
                ablated_logits = model.run_with_hooks(
                    text,
                    fwd_hooks=[(hook_name, _zero_head_hook(head))],
                )
                ablated_log_probs = torch.log_softmax(
                    ablated_logits[:, -1, :].double(),
                    dim=-1,
                )
                kl_per_sample = (
                    original_probs
                    * (original_log_probs - ablated_log_probs)
                ).sum(dim=-1)
                mean_kl = kl_per_sample.clamp_min(0.0).mean(dim=0)
                layer_results.append(float(mean_kl.item()))
            results.append(layer_results)

    return results


head_ablation = compute_head_ablation
