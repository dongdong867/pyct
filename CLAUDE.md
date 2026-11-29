# pyct

Concolic testing for Python, rebuilt on the `v2` branch. The old code stays on
`main` as a behavior reference. Never copy from it.

- This is a generic tool. Logic specific to one library or one issue is not allowed.
- `uv` manages the environment. Python 3.12 is the floor.
- en-US spelling everywhere.

## Commands

- test: `uv run pytest tests/ -n 4 --cov` — healthy: every test passes, no fewer pass than on the base branch, the tests marked `serial` run last, one at a time, and it prints `Required test coverage of … reached`: branch coverage of `pyct` and `tools`, every worker and subprocess included, is at or above `fail_under` in pyproject.toml. Four workers, for a quieter machine, about 18 minutes on the Mac. It runs on macOS and on Linux; a machine with more cores takes more workers, and 530Lab at `remote-check.sh`'s default `-n` takes about 9 minutes. Never start it with SIGHUP or SIGINT ignored, as `nohup` ignores SIGHUP and `&` from a shell without job control, such as a script or `bash -c`, ignores SIGINT: the tests that send them then fail, or hang until the per-test timeout ends their worker. To detach a run on Linux, start it with `setsid -f`. Drop `--cov` for a quick run. `-n 0` runs in one process; `-p no:xdist` does not work, since pyproject.toml's `addopts` names xdist's `--dist`. Rerun a parallel run's failures with `-n 4 --lf`: a `serial` test's id carries its group. A test that fails beside a parallel run's other workers takes `@pytest.mark.serial`; it then runs after them, alone within this run, but not apart from other sessions' load. Needs cvc5 on PATH, like every run (https://cvc5.github.io/, or `brew install cvc5`). The compare tool's `legacy` tests build a checkout of `main` once per session, shared by every worker, or reuse the one `PYCT_LEGACY_CHECKOUT` names; `-m "not legacy"` skips them
- lint: `uv run ruff check src/ tests/ tools/ && uv run python -m tests.line_limits src/ tests/ tools/ && uv run pyrefly check && uv run lint-imports` — healthy: `Line limits: … 0 broken.`, then `Contracts: 3 kept, 0 broken.` Style, sizes, types, import layers, core's own layers, and the compare tool never importing pyct
- format: `uv run ruff format src/ tests/ tools/`
- run: `uv run pyct run MODULE::FUNCTION --args '{"arg": value}'` — FUNCTION may be names joined by dots, followed from the module one attribute at a time: a class, which runs its constructor, or `Class.method`, `obj.method`. `--llm seeds` asks the model once, before the first input, for seeds that run after the user's own, so a run with it needs no seed of its own; `--llm rewrites`, when the run is stuck on a condition whose ask ended in `timeout` or `unknown`, asks for an easier condition on the same parameters, prints `llm: rewrite for F:L:C: …` lines, and its inputs say `"source": "rewrite"`; `--llm summaries` records each loop's runs and, when the run is stuck on a line a value a loop changed guards, asks once per loop for a formula of every value it changes, checks it on the recorded runs, and prints `llm: summary for the loop at F:L: …` lines; a checked formula comes into use, or a `not used` line says why, as when inputs run in pyct's own process. While a formula is in use, later inputs run the loop on plain values and track what it changes through the formula, and an input the formula gets wrong drops it, said in a `dropped` line; `--llm guesses`, at a stuck moment, makes one ask about every missed line no other tool takes, in the target's file or in a function it runs in its package, wrappers included, an `except` block no raise reached or a line every input crashed before among them, prints `llm: guesses for F:L, F:L (cause)` and `llm: guess N reached F:L` lines, runs at most 5 of the reply's guesses, `llm: dropped guess N: …` saying why one does not run, and its inputs say `"source": "guess"`; a run whose target's file is fully covered while such a function still misses a line asks once before it stops, and the summary line still counts only the target's file; `--llm all` switches on every LLM tool pyct has, the four. `--llm-model PROVIDER:MODEL` picks the model, `openai:gpt-6-luna` by default, the provider `openai` or `anthropic`. It needs the provider's extra, `pip install 'pyct[openai]'` or `'pyct[anthropic]'`, and its key in `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`; without either, a run with a seed of its own goes on plain and one without is refused. The target's code goes to the provider, with `--llm guesses` the code of a package function that holds a missed line too, and with `--llm summaries` the code a lost value passes through, libraries' included. Each run with `--llm` whose LLM can be used, and each replay, records its replies to a new file, `<cache>/llm/runs/<UTC time>-<8 hex>.jsonl` under `.pyct_cache/` or `$PYCT_CACHE_DIR`, when that folder can be used. A run that ends with its summary ends stderr with a line that names the file and, when a write failed, why, the lines before it staying in the file; or with a line that says the replies were not recorded and why. `--llm-replay FILE` answers each ask from a recording by its tool, place and try, never by the request text, a guess ask's place being its target and its count among the run's guess asks, asks no model, needs no key or SDK, and reports the recording's model; it does not go with `--llm-model`. `PYCT_GUESSES_WITHOUT_CAUSES=1`, an evaluation switch the help does not list, builds the guesses request with no cause for any missed line: the paragraph that explains the causes and the `: <cause>` after each group's module go, and the rest stays; `1` is on, unset, empty or `0` off, any other value exit 2. A recording made with it says `"guesses_causes": false` on its first line, and a replay of it builds the request the same way; a replay of a recording made with causes while the variable is `1` and guesses are on is refused. `--llm-limit TOKENS` stops the asks once the run's tokens in and out together reach it, 100,000 by default, so the ask that reaches it may pass it; a replay counts each reply at its recorded tokens. The summary line's `llm` entry counts `asks`, `replayed`, `skipped`, `tokens` and `seconds` waited, and lists under `summaries` each loop asked about with its state, `null` without `--llm`. No test calls a model: the tests point `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` at a stub on localhost or a closed port
- sweep: `uv run pyct sweep PACKAGE [--list]` — runs each entry as its own `pyct run` in a temporary directory, and prints one JSON line per entry and per module that did not import or could not be read, then a summary line. `--list` runs none and needs no cvc5
- compare, per merge: `uv run python -m tools.compare_coverage --legacy DIR --set v2 --set fixtures --budget 5 --accepted tools/compare_coverage/accepted-per-merge.jsonl` — healthy: exit 0, every row `same`, `left out` or `accepted`. The file's first line records the 5 s limits it was made with. A change that closes or opens a gap reruns this with `--accept` and commits the file; `--accept` keeps a record its row matches. When a side's `seconds` reached the budget, the row is `same` or `differs`, and its lines only legacy covered fit the record, it widens an unmatched `differs` record instead of replacing it: lines only v2 covered in some runs go under `varies`, and the row says `widened`. It never widens lines only legacy covered; a person adds such a line to `varies` by hand, with a written `reason`, and it counts only in a run where a side ran its whole budget. Delete a widened line to reset it after a real change. A new file under `targets/` needs an entry in `tools/compare_coverage/targets.json`. DIR is a checkout of `main` with its own environment, its library extras included and on this checkout's Python release: `git worktree add DIR main && uv sync --project DIR --frozen --extra realworld --extra library --python X.Y.Z`, where X.Y.Z is what `uv run python -V` prints here. Rows run two at once, each row's v2 side before its legacy side, and print in `targets.json` order; `--jobs N` changes how many, and `--jobs 1` runs them one at a time. More jobs are faster, but on a loaded machine they can push a row that ends near its budget past it. Legacy's side of a row is kept in `--cache DIR`, by default `$PYCT_COMPARE_CACHE` or `~/.cache/pyct/compare-coverage`, and reused while none of these changed: the target's module, its packages' `__init__.py` files and the modules under its root that its `import` statements reach, followed through those modules, the seed, the limits, legacy's checkout path, its commit and the changes to its tracked files, legacy's Python, cvc5, legacy's installed distributions, and the checker's legacy-side files. A checkout with no commit keeps nothing. The summary's `legacy_reused` counts reused rows. `--clear-cache` empties the cache first; `--refresh-budget-spent` reruns each kept legacy side that stopped on legacy's `timeout` or ran its whole budget, failed or not, and `--accept` always does, so no accepted record rests on one such sample; a plain gate reuses them until then. That stop covers a spent budget and a child that died with an input pending, by design for some targets or, for example, killed for lack of memory. Any other failed legacy side is not kept
- compare, full run on demand: `uv run python -m tools.compare_coverage --legacy DIR --accepted tools/compare_coverage/accepted-full.jsonl` — every set at the default 30 s budget, against a file of its own, since a file holds one set of limits and the checker refuses a file made with others. `--accept` widens there as it does per merge. The sets beyond the per-merge two are legacy's `examples`, run in place in DIR, and the `realworld` and `library` entry points of installed libraries, which each side imports from its own environment at the version the entry pins; the `compare-coverage` dependency group installs them here. The `library` set's seeds are the ones legacy's discovery wrote, mostly `0`, so most of its rows stop at the first input and say little about parity until sweep supplies better seeds. `--jobs` and the cache work as in the per-merge run

## Layout

Eleven packages under `src/pyct/`, one per layer, listed top to bottom in
import order. Each is flat except `core`, which has a folder for each of its
own layers. A package imports only what is below it; `import-linter`
enforces this. `cli/` sits above the stack, `config` and `utils` below it.

```
.
├── src/pyct/
│   ├── cli/          entry point: `pyct run` in `__init__.py`, `pyct sweep` in sweep.py,
│   │                 the LLM's flags and stderr lines in llm.py
│   ├── sweep/        a package's entries and their seeds, listed in a process of its own,
│   │                 and one `pyct run` process per entry. `pyct sweep`
│   ├── llm/          the only LLM code. Implements the provider protocols on Connection.ask,
│   │                 each ask to a model in a worker process of its own, `python -I -m
│   │                 pyct.llm.worker`, killed at 60 s for seeds, 30 s for others; a replay answers from its file. Only the
│   │                 worker imports a provider's SDK. Records each reply and keeps the run's
│   │                 token ledger. seeds.py, summaries.py, rewrites.py and guesses.py write
│   │                 each tool's request text; seeds', guesses' and summaries' read their
│   │                 replies, and rewrite/ reads a rewrite's
│   ├── run/          run(target, seed, *, limits, setup, tell) -> RunResult. Setup holds the
│   │                 isolation and the LLM helpers. The budget's clock pauses while it waits
│   │                 for the LLM.
│   │                 Composition root for one run. loop.py holds the loop, stuck.py the stuck
│   │                 moment that hands the LLM tools their missed lines, isolation.py runs each
│   │                 input in a throwaway process, and model_runs.py runs each call on
│   │                 model-written code in a forked child; rewrites.py fills the moment's
│   │                 rewrites slot, guesses.py its guesses slot, and summaries.py its
│   │                 summaries slot, checking each
│   │                 formula's form in summary_form.py and its values in summary_checks.py,
│   │                 and picking the runs a request shows in summary_runs.py. loops_in_use.py
│   │                 puts a checked formula in use, and formula_runner.py runs it only in an
│   │                 input's own process, forked or fresh.
│   │                 token_limit.py holds the token limit every tool shares
│   ├── rewrite/      the LLM rewrite of a condition the solver gives up on: the request, the
│   │                 reply read and checked, the ask on the same path, the tries, the rewrites
│   │                 kept. run passes in the run as the tries see it, through `Around`
│   ├── intercept/    builtin interception, one import hook: the target's package loads with
│   │                 a fixed set of operations, `is True`, `in`, conversions and literal
│   │                 operands, substituted by calls into core, kept in `.pyct_cache/` or
│   │                 `$PYCT_CACHE_DIR`, and runs with `len`, `ord` and `chr` bound to core's own.
│   │                 model_code.py compiles model-written code the same way, and runs none of it.
│   │                 With the pieces switch on, loops.py writes hooks around each loop and
│   │                 comprehension's assignment that changes a name, so core records its runs
│   ├── solver/       solve(prefix, leaves, timeout) -> Answer. The cvc5 subprocess.
│   │                 The only place the word solve appears
│   ├── branches/     the tree. The tree is the queue
│   ├── execution/    one call of the target. execute(ctx, args, deadline) -> ExecutionResult
│   ├── binding/      a dict becomes leaves and concolic values; a model becomes a dict again
│   ├── results/      InputRecord, RunResult, coverage, counters
│   ├── core/         what a concolic value does at runtime. Branch. Six folders, one per layer.
│   │                 entry/in_use.py runs a loop in use on plain values and tracks its changed
│   │                 values through the formula's terms; entry/frames.py rebinds the loop's
│   │                 names in the caller's frame
│   ├── config/
│   └── utils/        fences.py reads the fenced code blocks of a model's reply
├── tests/
│   ├── acceptance/   one test per acceptance criterion, through the CLI or run()
│   ├── unit/         mirrors src/pyct/, one directory per layer
│   ├── compare_coverage/  the compare tool's unit/ and acceptance/ tests, and a stub legacy engine
│   ├── line_limits.py  the size rules ruff has no rule for, run by lint. Tested beside it
│   ├── serial_last.py  a parallel run's scheduling: the tests marked serial run last, alone
│   └── test_timeout.py  the per-test timeout ends a test stuck on coverage's lock
├── tools/            development tools outside pyct's layers. They never import pyct
│   └── compare_coverage/  v2's coverage against legacy's, target by target. `python -m tools.compare_coverage`
└── targets/          the programs pyct is pointed at, by the acceptance tests and the benchmark
    ├── ints/         a follow story's fixtures, under the type it follows
    ├── strs/         the same for strings
    ├── floats/       the same for floats
    ├── lists/        the same for lists as they change
    ├── dicts/        the same for dicts as they change
    ├── nested/       values inside an argument: a dict's, a list's, a tuple's and an object's
    └── sweep/        packages and modules `pyct sweep` lists and runs
```

`core` is the runtime behavior of a concolic value. `intercept` makes the
target's package call core where Python would not, through a fixed set of
substitutions made as Python imports it and the builtin functions it binds
in each module's builtins. Neither is a rewrite: `rewrite` is the LLM's
rewrite of a condition the solver gives up on, which runs only as
model-written code in a forked child.

`core`'s files sit in six folders, one per layer, top to bottom: `entry/`
(entry points and the class table), `dicts/`, `lists/` (lists and ranges),
`strs/`, `numbers/` and `foundation/`. A file imports only its own folder and
those below it. `pyproject.toml` names every folder, so a new file left at
core's top level fails lint.

## Protocols

Four one-method protocols, each declared at its consumer and implemented in
`llm/`: `SeedProvider` in run (`run/llm_seeds.py`), `SummaryProvider` in run
(`run/summary_asks.py`), `RewriteProvider` in rewrite (`rewrite/provider.py`),
`GuessProvider` in run (`run/guess_asks.py`).
`HintProvider` in solver and `TriageProvider` in sweep come with their tools. A provider returns its reply or `Unanswered` and
never raises for an LLM problem. `run()` takes the helpers in
`Setup(isolation=..., helpers=Helpers(...))`, one field per tool; `Helpers()`
with nothing set is pure concolic. A helper never changes the tree and never
reads engine state.

## Conventions

- PEP 8. `snake_case` functions, `PascalCase` classes, `UPPER_SNAKE_CASE` constants. Exceptions end with `Error`.
- Type hints on every public signature and dataclass field. `X | None`.
- `@dataclass(frozen=True)` for config and value objects. No static-only classes. No mutable defaults.
- Explicit imports, grouped stdlib, third-party, local.
- Functions about 20 lines. Five parameters at most, not counting `self` or `cls`. Files under 500 lines.
- Lint fails a function with more than five parameters, more than 20 statements, complexity over 10 or more than 30 body lines, and a file of 500 lines or more. Ruff counts every parameter but `self`, `cls`, `*args`, `**kwargs` and dummy names such as `_` and `_name`, in functions not marked `@override` or `@overload`, and counts a docstring as a statement. `tests/line_limits.py` counts body lines from the line after the signature through the last statement, blank lines and comments between included, less the docstring.
- Logging with lazy `%` formatting. DEBUG internals, INFO milestones, WARNING recoverable, ERROR failures.
- A name or comment says what the code handles. It never lists what the code misses; such a list is never complete. When a review finds a claim that outruns its check, narrow the claim, or widen the check when the missed case is one the code will realistically meet.
- A test compares an error message from Python itself to what plain Python says in the same run. CPython rewords its errors between versions, and the project supports every version from 3.12.
