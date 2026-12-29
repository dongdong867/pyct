"""Measure what pyct promises about its own speed, by hand.

``uv run python -m tools.speed`` prints the cost of isolation per input and the cost of a warm
substituted import, each with its promised limit and whether it held. A slow or busy machine
moves the numbers, so no test checks them: run it alone on a quiet machine.
"""
