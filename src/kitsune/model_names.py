"""Public model ID compatibility for stored predictions and older API clients."""

from typing import Any

LEGACY_MODEL_IDS = {
    "kitsune-ou-v1": "kitsune-pulse-v1",
    "kitsune-goal-range-v1": "kitsune-spectrum-v1",
    "kitsune-btts-v1": "kitsune-sync-v1",
}


def canonical_model_id(model_id: str) -> str:
    return LEGACY_MODEL_IDS.get(model_id, model_id)


def normalize_prediction_models(payload: Any) -> Any:
    """Read old history without changing the persisted payload or numeric results."""
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), dict):
        return payload
    models = payload["models"]
    normalized = {}
    for old_id, result in models.items():
        model_id = canonical_model_id(old_id)
        # Prefer an explicit canonical entry if both forms are present.
        result = models.get(model_id, result)
        if isinstance(result, dict) and isinstance(result.get("model"), str):
            result = {**result, "model": canonical_model_id(result["model"])}
        normalized[model_id] = result
    return {**payload, "models": normalized}
