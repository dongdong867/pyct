"""json_items reads the first JSON array in a reply, each item as its own JSON text,
array_items also an array written in Python literal syntax, and last_code_block the last fenced
code block."""

from pathlib import Path

import pytest

from pyct.llm.replies import array_items, json_items, last_code_block

# replies json_items reads, each with its items
JSON_REPLIES = [
    ('[{"x": 1234}, {"x": 7}]', ('{"x": 1234}', '{"x": 7}')),
    ('Try these [see below]:\n```json\n[{"x": 1}, 2]\n```\nand [{"x": 3}]', ('{"x": 1}', "2")),
]
# replies with no array either reader reads
NO_ARRAY_REPLIES = ["x should be 1234", "[1, 2", '{"x": 1}', "", "[" * 100_000]
LONG_NUMBER = '[{"x": ' + "9" * 5000 + "}]"


def test_each_item_of_the_array_is_its_own_json_text() -> None:
    reply, items = JSON_REPLIES[0]

    assert json_items(reply) == items


def test_the_array_may_sit_in_text_or_a_fence() -> None:
    reply, items = JSON_REPLIES[1]

    assert json_items(reply) == items


@pytest.mark.parametrize("reply", NO_ARRAY_REPLIES)
def test_a_reply_with_no_array_python_reads_has_none(reply: str) -> None:
    assert json_items(reply) is None


def test_a_reply_whose_array_holds_a_number_too_long_to_read_has_none() -> None:
    assert json_items(LONG_NUMBER) is None


# llm-seeds-reply-literal
def test_an_array_in_python_literal_syntax_is_read_as_json_items() -> None:
    reply = "Seeds:\n```python\n[{'x': None, 'y': True,}, {'x': False, 'y': 'a'}, 3,]\n```"

    assert array_items(reply) == ('{"x": null, "y": true}', '{"x": false, "y": "a"}', "3")


# llm-seeds-reply-literal
def test_a_python_list_around_a_json_array_is_read_whole() -> None:
    reply = '[{"items": [], "key": None}, {"items": [1, 2], "key": "k"}]'

    assert array_items(reply) == ('{"items": [], "key": null}', '{"items": [1, 2], "key": "k"}')


# llm-seeds-reply-literal
def test_a_reply_that_holds_code_is_never_run(tmp_path: Path) -> None:
    made = tmp_path / "made"

    assert array_items(f"[open({str(made)!r}, 'w')]") is None
    assert array_items(f"[__import__('os').mkdir({str(made)!r})]") is None
    assert not made.exists()


# llm-seeds-reply-literal
@pytest.mark.parametrize("reply", ["[{1, 2}]", "[b'x']", "[1+2j]", "[{(1, 2): 'x'}]"])
def test_a_list_holding_a_value_json_cannot_write_is_not_read(reply: str) -> None:
    assert array_items(reply) is None


# llm-seeds-reply-literal
@pytest.mark.parametrize(("reply", "items"), JSON_REPLIES)
def test_a_json_reply_reads_as_json_items_reads_it(reply: str, items: tuple[str, ...]) -> None:
    assert array_items(reply) == json_items(reply) == items


# llm-seeds-reply-literal
@pytest.mark.parametrize("reply", [*NO_ARRAY_REPLIES, LONG_NUMBER])
def test_a_reply_neither_reader_reads_has_none(reply: str) -> None:
    assert array_items(reply) is None


def test_the_last_code_block_is_read_whole_its_language_tag_left_out() -> None:
    reply = "First:\n```\nx = 1\n```\nthen:\n```python\ndef summary(s):\n    return {}\n```\n"

    assert last_code_block(reply) == "def summary(s):\n    return {}\n"


@pytest.mark.parametrize("tag", ["python3", "python ", "c++\t", ""])
def test_a_code_block_s_language_tag_may_hold_digits_signs_and_trailing_spaces(tag: str) -> None:
    assert last_code_block(f"```{tag}\nx = 1\n```") == "x = 1\n"


@pytest.mark.parametrize("reply", ["return {}", "```python def f(): pass```", "", "```\nopen"])
def test_a_reply_with_no_closed_code_block_has_none(reply: str) -> None:
    assert last_code_block(reply) is None
