"""The text of a path's program, in the order cvc5 reads it."""

from __future__ import annotations

import re
from typing import Protocol

from pyct.core.foundation.branch import Branch
from pyct.solver.answer_size import string_holds
from pyct.solver.declared import Leaves
from pyct.solver.dicts import DictTerms
from pyct.solver.heads import SORTS
from pyct.solver.lists import ListTerms
from pyct.solver.splits import named_classes

# a symbol or a constant a program line names: a run of what is neither space nor a paren
_SYMBOL = re.compile(r"[^\s()]+")


class Body(Protocol):
    """What a path's written conditions hand the text: the seed's leaves, their lists and dicts,
    the parts defined once, each bound a form is exact inside, the items held finite, the lengths
    and sizes held small, and each fork's assertion."""

    leaves: Leaves
    lists: ListTerms
    dicts: DictTerms
    definitions: list[str]
    bounds: list[str]
    bounded: bool
    holds: list[str]

    def assertion(self, fork: Branch) -> str: ...


def program_text(
    prefix: tuple[Branch, ...],
    body: Body,
    declared: list[tuple[str, str]],
    finites: list[str],
    *,
    cores: bool,
) -> str:
    """The program's lines, in the order cvc5 reads them: each leaf and each list's and dict's
    parts declared before any term on them, each split's count a line reads among them as its
    c*, the leaves held finite, each class of characters a line names, the definitions, the
    items held finite, the lengths and sizes held small, what the lists, the dicts and the path
    assert, and what to ask for."""
    terms, dicts = body.lists, body.dicts
    # a dict's assertions may define the functions its walk's chosen keys call, which it
    # declares (see ``dict_orders``)
    held = dicts.assertions()
    # a core can name only what is held, so a program that holds nothing asks for none
    lines = ["(set-option :dump-unsat-cores true)"] if cores and (finites or body.holds) else []
    lines.append("(set-logic ALL)")
    lines += [f"(declare-const {constant} {sort})" for constant, sort in declared]
    lines += _string_holds(prefix, body.leaves, declared)
    lines += [f"(declare-const {name} {sort})" for name, sort in terms.declared.items()]
    lines += dicts.declarations()
    bounds = [f"(assert {bound})" for bound in body.bounds if body.bounded]
    asserted = terms.assertions() + held
    # the fork aimed at reads each pinned position where the run read it: a piece handed out
    # by a tracked index flips at the index the run had, as origin/v2 reads it there, while a
    # fork before it holds only while its index has that value
    aimed = terms.aimed(prefix[-1].expression) if prefix else []
    forks = [f"(assert {pin})" for pin in aimed] + [body.assertion(fork) for fork in prefix]
    written = [*body.definitions, *body.holds, *bounds, *asserted, *forks]
    counts = terms.splits.defined(written)
    lines += counts + finites + named_classes("\n".join(written)) + written
    lines.append("(check-sat)")
    # a leaf named in none of these lines, nor in what `_read` follows from them, keeps the
    # input's value: a split's count asked as c* names its string in the path, but not in
    # these lines, as origin/v2's plain count never named it
    read = _read(body.definitions, [*counts, *bounds, *asserted, *forks])
    lines += [f"(get-value ({constant}))" for constant, _ in declared if constant in read]
    lines += [f"(get-value ({name}))" for name in [*terms.asked(), *dicts.asked()]]
    return "\n".join(lines) + "\n"


def _string_holds(
    prefix: tuple[Branch, ...], leaves: Leaves, declared: list[tuple[str, str]]
) -> list[str]:
    """The assertion that holds each declared string leaf to its size in an answer."""
    strings = [constant for constant, sort in declared if sort == SORTS[str]]
    return string_holds(prefix, leaves.kinds, leaves.constants, strings)


def _read(definitions: list[str], lines: list[str]) -> str:
    """The lines, and each definition they name, with each assertion among the definitions
    that names it, and each one those name, in turn: the text a leaf is read in. A letter read
    of a spelled string, say, names its letter's constant, and the assertion that spells the
    string names the string. A leaf is no definition, so an assertion that names only leaves,
    a split's piece held there say, is not followed: it holds on every input that took the
    path this far. A definition is named by a symbol with no space in it."""
    defined = {definition.split()[1]: definition for definition in definitions}
    held: dict[str, list[str]] = {}
    for line in definitions:
        if line.startswith("(assert "):
            for symbol in set(_SYMBOL.findall(line)):
                held.setdefault(symbol, []).append(line)
    reached: list[str] = []
    seen: set[str] = set()
    pending = list(lines)
    while pending:
        line = pending.pop()
        reached.append(line)
        for symbol in _SYMBOL.findall(line):
            if symbol in defined and symbol not in seen:
                seen.add(symbol)
                pending += [defined[symbol], *held.get(symbol, [])]
    return "\n".join(reached)
