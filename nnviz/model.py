"""Model loading through TransformerLens' TransformerBridge API."""

from transformer_lens.model_bridge import TransformerBridge


def load_model(model_name: str) -> TransformerBridge:
    """Load a model on CPU with TransformerLens compatibility hooks enabled."""
    model = TransformerBridge.boot_transformers(model_name, device="cpu")
    model.enable_compatibility_mode()
    return model

