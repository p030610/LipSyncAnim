from __future__ import annotations

import numpy as np


class GeneratedMediaContractError(ValueError):
    pass


def neutral_generated_rgb(
    completed_lower_face: np.ndarray,
    edit_union: np.ndarray,
    *,
    neutral_value: float = 0.5,
) -> np.ndarray:
    completed = np.asarray(completed_lower_face, dtype=np.float32)
    support = np.asarray(edit_union, dtype=np.float32)
    if completed.ndim != 3 or completed.shape[0] != 3:
        raise GeneratedMediaContractError("completed lower face must be [3,H,W]")
    if support.shape != (1, completed.shape[1], completed.shape[2]):
        raise GeneratedMediaContractError("edit_union must be [1,H,W]")
    if not np.isfinite(completed).all() or not np.isfinite(support).all():
        raise GeneratedMediaContractError("generated media arrays must be finite")
    if np.any((support != 0) & (support != 1)):
        raise GeneratedMediaContractError("edit_union must be binary")
    if not np.isfinite(neutral_value) or not 0 <= neutral_value <= 1:
        raise GeneratedMediaContractError("neutral value must be finite and normalized")
    return completed * support + neutral_value * (1 - support)


def filled_metric_carrier(
    completed_lower_face: np.ndarray,
    exterior: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    completed = np.asarray(completed_lower_face, dtype=np.float32)
    context = np.asarray(exterior, dtype=np.float32)
    mask = np.asarray(support, dtype=np.float32)
    if completed.shape != context.shape or mask.shape != (1, *completed.shape[1:]):
        raise GeneratedMediaContractError("metric carrier arrays are malformed")
    return completed * mask + context * (1 - mask)
