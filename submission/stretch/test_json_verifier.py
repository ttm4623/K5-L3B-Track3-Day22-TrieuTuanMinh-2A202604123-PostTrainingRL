import pytest

from submission.stretch.json_verifier import verify_json_net_quantity


@pytest.mark.parametrize(
    ("text", "answer", "expected"),
    [
        ('{"net_quantity": 12}', "12", 1.0),
        ('{"net_quantity": -4, "unit": "items"}', "-4", 1.0),
        ('{"net_quantity": 12, "net_quantity": 12}', "12", 0.0),
        ('{"nested": {"x": 1, "x": 1}, "net_quantity": 12}', "12", 0.0),
        ('{"net_quantity": true}', "1", 0.0),
        ('{"net_quantity": 12.0}', "12", 0.0),
        ('{"net_quantity": "12"}', "12", 0.0),
        ('{"net_quantity": 13}', "12", 0.0),
        ('{"other": 12}', "12", 0.0),
        ('[{"net_quantity": 12}]', "12", 0.0),
        ('{"net_quantity": 12} trailing', "12", 0.0),
        ('{"net_quantity": NaN}', "12", 0.0),
        ('{"net_quantity": 12}', "012", 0.0),
    ],
)
def test_json_net_quantity_contract(text, answer, expected):
    assert verify_json_net_quantity(text, answer) == expected


def test_json_verifier_rejects_non_string_inputs():
    assert verify_json_net_quantity(None, "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', 12) == 0.0
