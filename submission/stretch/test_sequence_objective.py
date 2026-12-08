import math

import pytest

from submission.stretch.sequence_objective import sequence_clipped_loss


def test_sequence_ratio_is_product_then_clipped():
    # 1.1 * 1.1 = 1.21; clipping at 1.2 gives loss -1.2 for A=1.
    assert sequence_clipped_loss([1.1, 1.1], [1, 1], 1.0) == pytest.approx(-1.2)


def test_masked_tokens_do_not_change_joint_ratio():
    assert sequence_clipped_loss([1.5, 100.0], [1, 0], 1.0) == pytest.approx(-1.2)


def test_negative_advantage_uses_ppo_minimum():
    assert sequence_clipped_loss([1.5], [1], -1.0) == pytest.approx(1.5)


def test_empty_or_all_masked_sequence_has_zero_loss():
    assert sequence_clipped_loss([], [], 1.0) == 0.0
    assert sequence_clipped_loss([1.5], [0], 1.0) == 0.0


@pytest.mark.parametrize(
    ("ratios", "mask", "advantage"),
    [
        ([True], [1], 1.0),
        ([1.0], [True], 1.0),
        ([0.0], [1], 1.0),
        ([math.inf], [1], 1.0),
        ([1.0], [1, 0], 1.0),
        ([1.0], [1], math.nan),
    ],
)
def test_invalid_sequence_objective_inputs(ratios, mask, advantage):
    with pytest.raises(ValueError):
        sequence_clipped_loss(ratios, mask, advantage)
