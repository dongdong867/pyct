"""The fixtures and replies of the summarize-a-lost-call, track-a-lost-call-through-a-version,
track-a-version-s-tuple-and-list-answers and track-an-argument-a-lost-call-changes stories'
criteria: `C`, its functions, the versions and formulas a fake replies with, and how a test names a
called function and a loss site."""

from __future__ import annotations

from tests.acceptance.harness import REPO_ROOT
from tests.acceptance.llm_summaries import FakeSummaries, code_reply

# `C` of the criteria
C = str(REPO_ROOT / "targets" / "summaries" / "calls.py")
SHIFTED = "targets.summaries.calls::shifted"
SQUARED = "targets.summaries.calls::squared"
BINNED = "targets.summaries.calls::binned"
DEEP = "targets.summaries.calls::deep"
LATE = "targets.summaries.calls::late"
MEASURED = "targets.summaries.calls::measured"
DEDENTED = "targets.summaries.calls::dedented"
WRAPPED = "targets.summaries.calls::wrapped"
BOUNDED = "targets.summaries.calls::bounded"
COMMON = "targets.summaries.calls::common"
BOTH = "targets.summaries.calls::both"
FRACTIONAL = "targets.summaries.calls::fractional"
FIRST_FIELD = "targets.summaries.calls::first_field"
CAPPED = "targets.summaries.calls::capped"
# the function the loss sites of `shifted`, `squared` and `deep` call, as an ask names its place
POW_NAME = "builtins.int.__pow__"

QUARTER_CODE = 'def summary(n):\n    return {"answer": n % 4}'
WRONG_CODE = 'def summary(n):\n    return {"answer": n * n}'
# formulas of a loss site's answer, as the summaries tool asked for before versions: replies a
# version's form refuses
QUARTER = code_reply(QUARTER_CODE)
WRONG = code_reply(WRONG_CODE)

# a version of `bin` that gives its answer on every int, and one that leaves out its prefix
BIN_CODE = (
    "def bin(x):\n"
    "    if x == 0:\n"
    '        return "0b0"\n'
    '    digits = ""\n'
    "    n = abs(x)\n"
    "    while n > 0:\n"
    "        digits = str(n % 2) + digits\n"
    "        n = n // 2\n"
    "    if x < 0:\n"
    '        return "-0b" + digits\n'
    '    return "0b" + digits'
)
BIN = code_reply(BIN_CODE)
BIN_WRONG = code_reply("def bin(x):\n    return str(x)")
# a version of int's `__pow__`, and one that gives 0 on every call
POW_CODE = (
    "def __pow__(self, other, mod=None):\n"
    "    if mod is None:\n"
    "        return self ** other\n"
    "    return self ** other % mod"
)
POW = code_reply(POW_CODE)
POW_WRONG = code_reply("def __pow__(self, other, mod=None):\n    return 0")
# a version of `math.gcd`
GCD = code_reply("def gcd(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return abs(a)")
# a version of `math.modf`, and one of `re.split` with the real one's parameters
MODF = code_reply("def modf(x):\n    whole = math.trunc(x) * 1.0\n    return (x - whole, whole)")
RE_SPLIT = code_reply(
    "def split(pattern, string, maxsplit=0, flags=0):\n"
    "    if maxsplit:\n"
    "        return string.split(pattern, maxsplit)\n"
    "    return string.split(pattern)"
)
# a version of `_heapq.heappush` written as the real function is: it changes the list it is given
HEAPPUSH = code_reply(
    "def heappush(heap, item):\n"
    "    heap.append(item)\n"
    "    pos = len(heap) - 1\n"
    "    while pos > 0:\n"
    "        parent = (pos - 1) // 2\n"
    "        if item < heap[parent]:\n"
    "            heap[pos] = heap[parent]\n"
    "            pos = parent\n"
    "        else:\n"
    "            break\n"
    "    heap[pos] = item"
)
# a version of `_heapq.heappush` that puts the pushed item first: the list it changes differs from
# the real call's
HEAPPUSH_REVERSED = code_reply("def heappush(heap, item):\n    heap.insert(0, item)")
# a version of `_heapq.heappush` that sorts the whole list: right on a list of one item, and on a
# longer one wrong where the real call leaves the list unsorted
HEAPPUSH_SORTED_CODE = (
    "def heappush(heap, item):\n"
    "    heap.append(item)\n"
    "    i = 1\n"
    "    while i < len(heap):\n"
    "        j = i\n"
    "        while j > 0:\n"
    "            if heap[j - 1] <= heap[j]:\n"
    "                break\n"
    "            lower = heap[j - 1]\n"
    "            heap[j - 1] = heap[j]\n"
    "            heap[j] = lower\n"
    "            j = j - 1\n"
    "        i = i + 1"
)
HEAPPUSH_SORTED = code_reply(HEAPPUSH_SORTED_CODE)
# a version of `_heapq.heappop` written as the real function is: it changes the list it is given
# and answers with the item it took out
HEAPPOP = code_reply(
    "def heappop(heap):\n"
    "    last = heap.pop()\n"
    "    if len(heap) == 0:\n"
    "        return last\n"
    "    top = heap[0]\n"
    "    end = len(heap)\n"
    "    pos = 0\n"
    "    child = 1\n"
    "    while child < end:\n"
    "        right = child + 1\n"
    "        if right < end:\n"
    "            if heap[right] <= heap[child]:\n"
    "                child = right\n"
    "        heap[pos] = heap[child]\n"
    "        pos = child\n"
    "        child = 2 * pos + 1\n"
    "    while pos > 0:\n"
    "        parent = (pos - 1) // 2\n"
    "        if last < heap[parent]:\n"
    "            heap[pos] = heap[parent]\n"
    "            pos = parent\n"
    "        else:\n"
    "            break\n"
    "    heap[pos] = last\n"
    "    return top"
)


def at(line: int, col: int) -> str:
    """A site in `C` as stderr writes a loss site's: ``file:line:col``."""
    return f"{C}:{line}:{col}"


def places(provider: FakeSummaries) -> list[str]:
    """The place of each ask the provider got, in order: the function it asks a version of."""
    return [request.place for request in provider.requests]
