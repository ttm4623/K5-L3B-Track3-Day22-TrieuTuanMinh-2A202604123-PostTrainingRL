"""Strict verifier for JSON completions containing an integer net_quantity."""

import json

from rlvr.verifiers import verify_integer


class _DuplicateKeyError(ValueError):
    pass


class _NonStandardConstantError(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> None:
    raise _NonStandardConstantError(f"Invalid JSON constant: {value}")


def verify_json_net_quantity(text: str, answer: str) -> float:
    """Return 1.0 only for valid JSON with one integer net_quantity matching answer.

    Duplicate keys are rejected at every object depth. Extra unique fields are
    allowed; booleans, floats, strings, arrays, and non-standard JSON constants
    are not accepted as net_quantity values.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonstandard_constant,
        )
    except (json.JSONDecodeError, _DuplicateKeyError, _NonStandardConstantError):
        return 0.0

    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return 0.0
    quantity = payload["net_quantity"]
    if type(quantity) is not int:
        return 0.0
    return verify_integer(str(quantity), answer)
