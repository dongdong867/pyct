"""Acceptance tests for build-own-package-classes: an LLM seed or guess may name a class of the
target's own package, even when that package is installed, and a class of another installed
distribution or of the standard library is still refused.

Each runs ``pyct run`` on a package written under a folder named ``site-packages`` on the child's
``PYTHONPATH``, so pyct counts it as installed. The provider's base URLs point at the stub on
localhost, and neither real key reaches pyct.
"""

import json
from pathlib import Path
from subprocess import CompletedProcess

from tests.acceptance.harness import input_lines, run_pyct
from tests.acceptance.llm_stub import KEY_VARIABLES, Stub, llm_env, llm_lines

TARGET = "acme_shelf::shelve"
SEED = '{"item": 1}'
BOOK = {"__class__": "acme_shelf.models::Book", "__args__": ["t"], "pages": 300}
SHELF_INIT = (
    "from acme_shelf.models import Book\n\n\n"
    "def shelve(item):\n"
    "    pages = item.pages\n"
    "    if pages > 100:\n"
    '        return "tall"\n'
    '    return "short"\n'
)
MODELS = (
    "class Book:\n"
    "    def __init__(self, title, pages=0):\n"
    "        self.title = title\n"
    "        self.pages = pages\n"
)
OTHER = "class Thing:\n    def __init__(self):\n        pass\n"


def installed(tmp_path: Path) -> Path:
    """A folder ``site-packages`` holding the package ``acme_shelf``, whose ``__init__.py`` takes
    ``Book`` from its ``models``, and a second distribution ``acme_other`` with a class
    ``Thing``."""
    folder = tmp_path / "lib" / "site-packages"
    for package, files in (
        ("acme_shelf", {"__init__.py": SHELF_INIT, "models.py": MODELS}),
        ("acme_other", {"__init__.py": OTHER}),
    ):
        (folder / package).mkdir(parents=True)
        for name, text in files.items():
            (folder / package / name).write_text(text)
    return folder


def shelf_run(stub: Stub, tmp_path: Path, tools: str) -> CompletedProcess[str]:
    """``pyct run acme_shelf::shelve`` from ``SEED`` with ``--llm tools``, the installed folder on
    the child's ``PYTHONPATH``."""
    env = llm_env(tmp_path / "cache", stub.port) | {"PYTHONPATH": str(installed(tmp_path))}
    return run_pyct(TARGET, SEED, "--llm", tools, unset=KEY_VARIABLES, env=env)


def request_texts(stub: Stub) -> list[str]:
    """The text of each request the stub received."""
    texts: list[str] = []
    for received in stub.received:
        sent = received.body["input"]
        assert isinstance(sent, list), sent
        [message] = sent
        texts.append(message["content"])
    return texts


# llm-class-own-package: a seed naming a class of the installed target's package is built
def test_an_llm_seed_builds_a_class_of_the_installed_target_s_package(
    stub: Stub, tmp_path: Path
) -> None:
    # Given an installed package's target, and a model that answers a seed naming its class
    stub.reply = json.dumps([{"item": BOOK}])

    # When pyct runs it with LLM seeds
    result = shelf_run(stub, tmp_path, "seeds")

    # Then the seed is built and runs, recorded in the seed form
    assert result.returncode == 0, result.stderr
    assert not [line for line in llm_lines(result.stderr) if line.startswith("llm: dropped seed")]
    assert any(
        line["source"] == "llm_seed" and line["failure"] is None and line["args"] == {"item": BOOK}
        for line in input_lines(result.stdout)
    ), result.stdout


# llm-class-own-package: a guess naming a class of the installed target's package runs
def test_a_guess_builds_a_class_of_the_installed_target_s_package(
    stub: Stub, tmp_path: Path
) -> None:
    # Given an installed package's target whose seed crashes before its branch, and a model
    # that answers a guess naming the package's class
    stub.reply = json.dumps([{"item": BOOK}])

    # When pyct runs it with guesses
    result = shelf_run(stub, tmp_path, "guesses")

    # Then the guess is built, runs and reaches a missed line of the package
    assert result.returncode == 0, result.stderr
    lines = llm_lines(result.stderr)
    assert not [line for line in lines if line.startswith("llm: dropped guess")], lines
    assert any(
        line.startswith("llm: guess 1 reached ") and "acme_shelf/__init__.py:" in line
        for line in lines
    ), lines
    assert any(
        line["source"] == "guess" and line["args"] == {"item": BOOK}
        for line in input_lines(result.stdout)
    ), result.stdout


# llm-class-own-package: the requests list the installed target's package's classes
def test_the_requests_list_the_classes_of_the_installed_target_s_package(
    stub: Stub, tmp_path: Path
) -> None:
    # Given an installed package's target, and a model that answers no input
    stub.reply = "[]"

    # When pyct runs it with every LLM tool
    result = shelf_run(stub, tmp_path, "all")

    # Then both the seeds request and the guesses request list the package's class
    assert result.returncode == 0, result.stderr
    texts = request_texts(stub)
    seeds = [text for text in texts if "running it on starting inputs, called seeds" in text]
    guesses = [text for text in texts if "Guess inputs that reach them." in text]
    assert seeds, texts
    assert guesses, texts
    for text in (*seeds, *guesses):
        assert "# acme_shelf.models::Book\n" in text, text


# llm-class-own-package: a class of another installed distribution or the stdlib is refused
def test_a_class_of_another_installed_distribution_or_the_standard_library_is_refused(
    stub: Stub, tmp_path: Path
) -> None:
    # Given an installed package's target, and a model whose seeds name a class of another
    # installed distribution and one of the standard library
    stub.reply = json.dumps(
        [{"item": {"__class__": "acme_other::Thing"}}, {"item": {"__class__": "decimal::Decimal"}}]
    )

    # When pyct runs it with LLM seeds
    result = shelf_run(stub, tmp_path, "seeds")

    # Then both seeds are dropped as classes outside the user's own code, and neither runs
    assert result.returncode == 0, result.stderr
    lines = llm_lines(result.stderr)
    for number, named in ((1, "acme_other::Thing"), (2, "decimal::Decimal")):
        assert (
            f"llm: dropped seed {number}: item['__class__'] must name a class of the user's own"
            f' code, got "{named}"'
        ) in lines, lines
    assert not [line for line in input_lines(result.stdout) if line["source"] == "llm_seed"]
