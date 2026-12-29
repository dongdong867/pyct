# pyct

Concolic testing for Python, rebuilt on the `v2` branch. The old code stays on
`main` as a behavior reference. Never copy from it.

- This is a generic tool. Logic specific to one library or one issue is not allowed.
- `uv` manages the environment. Python 3.12 is the floor.
- en-US spelling everywhere.

## Commands

- test: `uv run pytest tests/ -n 4 --cov` — healthy: every test passes, no fewer pass than on the base branch, the tests marked `serial` run last, one at a time, and it prints `Required test coverage of … reached`: branch coverage of `pyct` and `tools`, every worker and subprocess included, is at or above `fail_under` in pyproject.toml. Four workers, for a quieter machine, about 18 minutes on the Mac. It runs on macOS and on Linux; a machine with more cores takes more workers, and 530Lab at `remote-check.sh`'s default `-n` takes about 9 minutes. Never start it with SIGHUP or SIGINT ignored, as `nohup` ignores SIGHUP and `&` from a shell without job control, such as a script or `bash -c`, ignores SIGINT: the tests that send them then fail, or hang until the per-test timeout ends their worker. To detach a run on Linux, start it with `setsid -f`. Drop `--cov` for a quick run. `-n 0` runs in one process; `-p no:xdist` does not work, since pyproject.toml's `addopts` names xdist's `--dist`. Rerun a parallel run's failures with `-n 4 --lf`: a `serial` test's id carries its group. A test that fails beside a parallel run's other workers, and not for a tight time limit, takes `@pytest.mark.serial`; it then runs after them, alone within this run, but not apart from other sessions' load. No test caps a time to check speed; `tools.speed` below measures it by hand. A limit that is only there to end a hang, or to give a run or a solve its answer, leaves room for a loaded machine: 10 s or more for a solve, or less where a comment says the answers the test needs come far sooner and the rest run out of 10 s too; several times the need for a budget, or about three times where the test always spends it whole. A test may cap a time only where stopping on time is its subject, and then at least 5 s over the expected stop and well under the time the work takes unstopped. Needs cvc5 on PATH, like every run (https://cvc5.github.io/, or `brew install cvc5`). The compare tool's `legacy` tests build a checkout of `main` once per session, shared by every worker, or reuse the one `PYCT_LEGACY_CHECKOUT` names; `-m "not legacy"` skips them
- lint: `uv run ruff check src/ tests/ tools/ && uv run python -m tests.line_limits src/ tests/ tools/ && uv run pyrefly check && uv run lint-imports` — healthy: `Line limits: … 0 broken.`, then `Contracts: 3 kept, 0 broken.` Style, sizes, types, import layers, core's own layers, and the tools never importing pyct
- format: `uv run ruff format src/ tests/ tools/`
- run: `uv run pyct run MODULE::FUNCTION --args '{"arg": value}'` — FUNCTION may be names joined by dots, followed from the module one attribute at a time: a class, which runs its constructor, or `Class.method`, `obj.method`. `--llm seeds` asks the model once, before the first input, for seeds that run after the user's own, so a run with it needs no seed of its own; `--llm rewrites` records the runs of each call that loses a tracked value, such as an operation pyct has not taught, a `math` call it does not follow or a call into code it cannot see; it also records the runs of a call that changes a tracked list or dict it was given, such as `heapq.heappush(xs, v)`. Between passes it asks once per called function, such as `builtins.bin`, for a Python version of it, checks it on the recorded calls, and prints `llm: version of NAME …` lines, and its inputs say `"source": "rewrite"`. A checked version comes into use for every call site of the function, or a `not used` line says why, as when inputs run in pyct's own process. While a version is in use, later inputs track the call's answer, and the list or dict it changes, through it, and the first later call it gets wrong, or that runs past 0.5 s, drops it, said in a `dropped` line. The first solver `timeout` on a fork a version made, one recorded while it ran or one whose condition holds a value it gave, takes that version out of use for the rest of the run, said in a `not used` line, with the state `timed out` in the summary entry; its entry in `<cache>/llm/versions/` stays, since it is slow, not wrong. A version that passes its checks is kept in `<cache>/llm/versions/`, keyed by the called function and, for a Python function, a hash of its source, or by the Python release for a function with no source. A later run with `--llm rewrites` checks the kept version on its own recorded calls and uses it with no ask, said `from the cache`, and the summary entry says `"from": "cache"`; a drop, or a kept version that fails its check, deletes the entry. A replay neither reads nor writes the folder; `--llm summaries`, when the run is stuck on a condition whose ask ended in `timeout`, `unknown` or `unsat`, or on one that records no fork and reads no value lost at a call, one that answered None or an object aside, asks for an expression on the same parameters, or for a new integer with the parameters built from it, never wider than the condition, naming the operations the solver answers quickly on and some it often cannot answer on, solves it alone, keeps the rewrite of a condition with a fork once up to 3 more inputs took the wanted side, a repeated input not counted, refuses a new integer when pyct follows it into no parameter, or when the condition has a fork and the integer's other values build the same input, asks once more after the first rewrite the solver shows to hold for one input only, while one of the condition's 4 asks at the moment, a token and the budget are left, keeps that rewrite unless the next one is kept in its place, says the condition `ended on a fixed input, not a symbolic summary` when the one kept is so shown, stops every LLM ask about a condition and side for the rest of the run once the model answers `impossible`, though the solver still tries it, once all 4 tries about a condition and side failed, asks about it again at a later moment only when its first request has changed, prints `llm: summary for F:L:C: …` lines, and its inputs say `"source": "summary"`; `--llm all` switches on every LLM tool pyct has. `--llm-model PROVIDER:MODEL` picks the model, `openai:gpt-6-luna` by default, the provider `openai` or `anthropic`. It needs the provider's extra, `pip install 'pyct[openai]'` or `'pyct[anthropic]'`, and its key in `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`; without either, a run with a seed of its own goes on plain and one without is refused. The target's code goes to the provider, and with `--llm rewrites` the code a lost value passes through too, libraries' included. Each run with `--llm` whose LLM can be used, and each replay, records its replies to a new file, `<cache>/llm/runs/<UTC time>-<8 hex>.jsonl` under `.pyct_cache/` or `$PYCT_CACHE_DIR`, when that folder can be used. A run that ends with its summary ends stderr with a line that names the file and, when a write failed, why, the lines before it staying in the file; or with a line that says the replies were not recorded and why. `--llm-replay FILE` answers each ask from a recording by its tool, place and try, never by the request text, asks no model, needs no key or SDK, and reports the recording's model; it refuses, with exit 2, a recording made before the tools were renamed, a version 1 file; it does not go with `--llm-model`. `--llm-limit TOKENS` stops the asks once the run's tokens in and out together reach it, 100,000 by default, so the ask that reaches it may pass it; a replay counts each reply at its recorded tokens. The summary line's `llm` entry counts `asks`, `replayed`, `skipped`, `tokens` and `seconds` waited, and lists under `rewrites` each called function asked about with its state, and counts under `summaries` the conditions whose asks at a moment ended with a kept rewrite, `fixed` when the solver showed that it holds for one input only, else `symbolic`; the entry is `null` without `--llm`. No test calls a model: the tests point `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` at a stub on localhost or a closed port
- sweep: `uv run pyct sweep PACKAGE [--list]` — runs each entry as its own `pyct run` in a temporary directory, and prints one JSON line per entry and per module that did not import or could not be read, then a summary line. `--list` runs none and needs no cvc5
- speed, by hand: `uv run python -m tools.speed [--runs N]` — prints what running each input in its own process costs, and what a warm import under pyct costs, each with its limit and `held` or `not held`. A limit that did not hold still exits 0. Run it on a quiet machine, after a change to either: no test checks these limits. It needs cvc5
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
│   │                 pyct.llm.worker`, killed at 30 s; a replay answers from its file. Only the
│   │                 worker imports a provider's SDK. Records each reply and keeps the run's
│   │                 token ledger. seeds.py, summaries.py and rewrites.py write each tool's
│   │                 request text; seeds' and summaries' read their replies, and
│   │                 rewrite/ reads a rewrite's
│   ├── run/          run(target, seed, *, limits, setup, tell) -> RunResult. Setup holds the
│   │                 isolation, the LLM helpers and the kept versions, which kept_versions.py
│   │                 keeps. The budget's clock pauses while it waits
│   │                 for the LLM.
│   │                 Composition root for one run. loop.py holds the loop, stuck.py the stuck
│   │                 moment that hands the LLM tools their missed lines, isolation.py runs each
│   │                 input in a throwaway process, and model_runs.py runs each call on
│   │                 model-written code in a forked child; rewrites.py fills the moment's
│   │                 rewrites slot, and summaries.py its summaries slot, checking each
│   │                 version's form in version_form.py and its answers in version_checks.py,
│   │                 and picking the calls a request shows in summary_runs.py. call_turns.py
│   │                 and call_summaries.py hold the asks between passes, one per called
│   │                 function, for a Python version of it, and version_runner.py runs a
│   │                 version only in an input's own process, forked or fresh.
│   │                 token_limit.py holds the token limit every tool shares
│   ├── rewrite/      the LLM rewrite of a missed branch's condition: the request, the reply
│   │                 read and checked, the ask of the expression alone, the tries, the rewrites
│   │                 kept. run passes in the run as the tries see it, through `Around`
│   ├── intercept/    builtin interception, one import hook: the target's package loads with
│   │                 a fixed set of operations, `is True`, `in`, index reads `x[k]`,
│   │                 conversions and literal operands, substituted by calls into core, kept
│   │                 in `.pyct_cache/` or `$PYCT_CACHE_DIR`, and runs with `len`, `ord` and
│   │                 `chr` bound to core's own.
│   │                 model_code.py compiles model-written code the same way, and runs none of it.
│   ├── solver/       solve(prefix, leaves, timeout) -> Answer. The cvc5 subprocess.
│   │                 The only place the word solve appears
│   ├── branches/     the tree. The tree is the queue
│   ├── execution/    one call of the target. execute(ctx, args, deadline) -> ExecutionResult
│   ├── binding/      a dict becomes leaves and concolic values; a model becomes a dict again
│   ├── results/      InputRecord, RunResult, coverage, counters
│   ├── core/         what a concolic value does at runtime. Branch. Six folders, one per layer.
│   │                 entry/in_use.py keeps the versions in use, by the called function's
│   │                 name, and marks the forks that read a version's value
│   ├── config/
│   └── utils/        fences.py reads the fenced code blocks of a model's reply
├── tests/
│   ├── acceptance/   one test per acceptance criterion, through the CLI or run()
│   ├── unit/         mirrors src/pyct/, one directory per layer
│   ├── compare_coverage/  the compare tool's unit/ and acceptance/ tests, and a stub legacy engine
│   ├── speed/        the speed script prints its measures. They check no speed
│   ├── line_limits.py  the size rules ruff has no rule for, run by lint. Tested beside it
│   ├── serial_last.py  a parallel run's scheduling: the tests marked serial run last, alone
│   └── test_timeout.py  the per-test timeout ends a test stuck on coverage's lock
├── tools/            development tools outside pyct's layers. They never import pyct
│   ├── compare_coverage/  v2's coverage against legacy's, target by target. `python -m tools.compare_coverage`
│   └── speed/        what isolation costs an input and pyct a warm import. `python -m tools.speed`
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
rewrite of a missed branch's condition, which runs only as
model-written code in a forked child.

`core`'s files sit in six folders, one per layer, top to bottom: `entry/`
(entry points and the class table), `dicts/`, `lists/` (lists and ranges),
`strs/`, `numbers/` and `foundation/`. A file imports only its own folder and
those below it. `pyproject.toml` names every folder, so a new file left at
core's top level fails lint.

## Protocols

Three one-method protocols, each declared at its consumer and implemented in
`llm/`: `SeedProvider` in run (`run/llm_seeds.py`), `SummaryProvider` in run
(`run/summary_asks.py`), `RewriteProvider` in rewrite (`rewrite/provider.py`).
`HintProvider` in solver and `TriageProvider` in sweep come with their tools. A provider returns its reply or `Unanswered` and
never raises for an LLM problem. `run()` takes the helpers in
`Setup(isolation=..., helpers=Helpers(...))`, one field per tool; `Helpers()`
with nothing set is pure concolic. A helper never changes the tree and never
reads engine state.

Inside the code the names run the other way from `--llm`: `summaries`
(`SummaryProvider`, `Helpers.summaries`, `run/summaries.py`, `llm/summaries.py`)
is the tool `--llm rewrites` switches on, and `rewrite` (`RewriteProvider`,
`Helpers.rewrites`, `rewrite/`, `run/rewrites.py`, `llm/rewrites.py`) the one
`--llm summaries` switches on.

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
