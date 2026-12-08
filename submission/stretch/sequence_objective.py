"""A small sequence-level importance-sampling PPO objective exercise."""

import math


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def sequence_clipped_loss(
    token_ratios: list[float],
    mask: list[int],
    advantage: float,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
) -> float:
    """Compute one clipped surrogate using the joint sequence probability ratio.

    The sequence ratio is the product of active per-token importance ratios,
    computed in log space. Padding/masked tokens do not contribute. The return
    value is ``-min(r*A, clip(r)*A)`` for that completion.
    """
    if not isinstance(token_ratios, list) or not isinstance(mask, list):
        raise ValueError("token_ratios and mask must be lists.")
    if len(token_ratios) != len(mask):
        raise ValueError("token_ratios and mask must have equal lengths.")
    if any(not _finite_number(value) or value <= 0 for value in token_ratios):
        raise ValueError("Each token ratio must be a finite positive number.")
    if any(type(value) is not int or value not in (0, 1) for value in mask):
        raise ValueError("mask values must be integer 0 or 1.")
    if not _finite_number(advantage):
        raise ValueError("advantage must be finite.")
    if not _finite_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low must be finite and non-negative.")
    if not _finite_number(eps_high) or eps_high < 0:
        raise ValueError("eps_high must be finite and non-negative.")

    active_log_ratios = [
        math.log(ratio) for ratio, keep in zip(token_ratios, mask) if keep
    ]
    if not active_log_ratios:
        return 0.0
    try:
        sequence_ratio = math.exp(math.fsum(active_log_ratios))
    except OverflowError as error:
        raise ValueError("Sequence importance ratio overflowed.") from error

    clipped_ratio = min(max(sequence_ratio, 1 - eps_low), 1 + eps_high)
    loss = -min(sequence_ratio * advantage, clipped_ratio * advantage)
    if not math.isfinite(loss):
        raise ValueError("Sequence loss is not finite.")
    return loss
