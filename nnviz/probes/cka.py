"""Pairwise linear CKA between post-block residual-stream layers."""

from typing import Any

import torch

CKA_NOTE = "linear CKA on residual stream post-block, flattened batch*seq"
_CKA_SAMPLE_LENGTHS = (16, 32, 48, 64)
_CKA_POSITIONS_PER_SAMPLE = 4
_CKA_CORPUS_TOKENS = 2048
_CKA_CORPUS = (
    "Language models learn statistical patterns from text by predicting the "
    "next token in a sequence. Early layers often respond to spelling, word "
    "identity, and local order, while deeper layers combine evidence across "
    "longer spans of a passage. A useful diagnostic therefore needs examples "
    "that differ in both content and context length. Short fragments reveal "
    "local associations, but longer windows also expose syntax, reference, "
    "and discourse structure. "
    "In a measured experiment, the analyst records the preprocessing choices, "
    "keeps the evaluation fixed, and compares one change at a time. Suppose "
    "three laboratories repeat the same procedure under different conditions. "
    "Each team reports a mean together with a range, explains how missing "
    "observations were handled, and distinguishes correlation from causation. "
    "Clear tables help readers inspect the evidence without hiding variation "
    "behind a single summary number. "
    "On a cold morning, the harbour was quiet except for gulls circling above "
    "the fishing boats. Mara checked the weather gauge, tightened her scarf, "
    "and wrote the wind speed in a small notebook. The ferry would not leave "
    "before noon, so she shared warm tea with the keeper and listened to the "
    "creaking ropes. By the time the clouds parted, a pale stripe of sunlight "
    "had crossed the water and reached the far pier. "
    "Engineering notebooks describe constraints, failed attempts, and reasons "
    "for choosing one design over another. A cache may reduce repeated work, "
    "yet it can also retain stale data if invalidation is careless. A queue "
    "smooths bursts of traffic, although unbounded growth eventually turns a "
    "delay into an outage. When measurements fluctuate, inspect distributions "
    "before optimizing averages, and test proposed shortcuts on held-out cases. "
    "The committee asked practical questions: Which inputs are required? Who "
    "reviews the result? What happens during a partial failure? How will the "
    "team detect drift after deployment? Honest answers identified tradeoffs "
    "that a polished demonstration had concealed. "
)


def _validate_sample_count(samples: int) -> None:
    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
        raise ValueError("samples must be a positive integer")


def build_cka_batch(
    model: Any,
    samples: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one padded token batch for CKA from the built-in long corpus.

    The full variable-length windows provide causal context. Only the final
    four valid positions of each window are retained as CKA observations.
    """
    _validate_sample_count(samples)
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("CKA sample construction requires a model tokenizer")

    corpus = list(tokenizer.encode(_CKA_CORPUS, add_special_tokens=False))
    if not corpus:
        raise ValueError("Built-in CKA corpus tokenized to an empty sequence")
    repetitions = (_CKA_CORPUS_TOKENS + len(corpus) - 1) // len(corpus)
    corpus = (corpus * repetitions)[:_CKA_CORPUS_TOKENS]

    bos_token_id = tokenizer.bos_token_id
    if bos_token_id is None:
        bos_token_id = getattr(model.cfg, "bos_token_id", None)
    if bos_token_id is None:
        raise ValueError("CKA sample construction requires a BOS token id")
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = bos_token_id

    max_length = max(_CKA_SAMPLE_LENGTHS)
    if max_length > model.cfg.n_ctx:
        raise ValueError(
            f"CKA sample length {max_length} exceeds model context "
            f"length {model.cfg.n_ctx}"
        )

    try:
        device = next(model.parameters()).device
    except (AttributeError, StopIteration):
        device = torch.device("cpu")

    token_ids = torch.full(
        (samples, max_length),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    valid_positions = torch.zeros(
        (samples, max_length),
        dtype=torch.bool,
        device=device,
    )
    cka_positions = torch.zeros_like(valid_positions)
    stride = max(1, (len(corpus) - max_length) // samples)

    for sample_index in range(samples):
        length = _CKA_SAMPLE_LENGTHS[sample_index % len(_CKA_SAMPLE_LENGTHS)]
        available_starts = len(corpus) - length + 1
        start = (sample_index * stride) % available_starts
        window = corpus[start : start + length - 1]
        token_ids[sample_index, 0] = bos_token_id
        token_ids[sample_index, 1:length] = torch.tensor(
            window,
            dtype=torch.long,
            device=device,
        )
        valid_positions[sample_index, :length] = True
        cka_positions[
            sample_index,
            length - _CKA_POSITIONS_PER_SAMPLE : length,
        ] = True

    return token_ids, valid_positions, cka_positions


def compute_cka(model: Any, samples: int = 64) -> list[list[float]]:
    """Return the symmetric layer-by-layer linear CKA matrix.

    Residual-stream activations from one padded batch are restricted to the
    final four valid positions of each variable-length window and flattened to
    ``[samples * 4, d_model]``. Linear CKA remains the normalized Frobenius
    inner product of centered linear Gram matrices.
    """
    _validate_sample_count(samples)
    n_layers = model.cfg.n_layers
    gram_vectors: list[torch.Tensor] = []
    token_ids, valid_positions, cka_positions = build_cka_batch(model, samples)
    residual_hooks = [
        f"blocks.{layer}.hook_resid_post" for layer in range(n_layers)
    ]

    with torch.inference_mode():
        _, cache = model.run_with_cache(
            token_ids,
            return_type=None,
            names_filter=residual_hooks,
            attention_mask=valid_positions.to(dtype=torch.long),
        )
        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.hook_resid_post"
            activation = cache[hook_name]
            if activation.ndim != 3:
                raise ValueError(
                    f"Expected a [batch, seq, d_model] residual activation for "
                    f"layer {layer}, got shape {tuple(activation.shape)}"
                )

            features = activation[cka_positions.to(activation.device)].to(
                dtype=torch.float64
            )
            centered = features - features.mean(dim=0, keepdim=True)
            gram = centered @ centered.transpose(0, 1)
            gram_vectors.append(gram.reshape(-1))

        grams = torch.stack(gram_vectors)
        norms = torch.linalg.vector_norm(grams, dim=1)
        denominator = torch.outer(norms, norms)
        numerator = grams @ grams.transpose(0, 1)
        cka = torch.where(
            denominator > 0,
            numerator / denominator,
            torch.zeros_like(numerator),
        )

        # The numerator is symmetric mathematically; averaging removes tiny
        # BLAS-order differences before normalizing the diagonal explicitly.
        cka = (cka + cka.transpose(0, 1)) / 2
        cka = cka.clamp(min=0.0, max=1.0)
        cka.fill_diagonal_(1.0)

    return cka.tolist()


cka = compute_cka
