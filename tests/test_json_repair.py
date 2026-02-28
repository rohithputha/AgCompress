import pytest

from agcompress_core.json_repair import parse_json_with_repair


def test_repairs_trailing_comma():
    raw = '{"facts":["a",],"summary":"x","relevance":{"0":0.1},}'
    data = parse_json_with_repair(raw)
    assert data["summary"] == "x"


def test_repairs_truncated_string_in_object():
    # Model output cut mid-string: value is truncated.
    raw = '{"relevance":{"0":0.9},"facts":["budget is $25k"],"summary":"The proj'
    data = parse_json_with_repair(raw)
    assert "budget is $25k" in data["facts"]


def test_repairs_truncated_array_of_objects():
    # Truncated mid-object inside an array.
    raw = (
        '{"relevance":{"0":0.9},"facts":["a"],'
        '"fact_candidates":[{"op":"update","type":"constraint","attribute":"budget","value":"$25'
    )
    data = parse_json_with_repair(raw)
    assert data["relevance"]["0"] == 0.9
    assert "a" in data["facts"]


def test_repairs_unclosed_array_after_complete_element():
    raw = '{"facts":["a","b","c"'
    data = parse_json_with_repair(raw)
    assert data["facts"] == ["a", "b", "c"]


def test_raises_on_no_json():
    with pytest.raises(ValueError, match="No JSON"):
        parse_json_with_repair("just plain text with no braces")
