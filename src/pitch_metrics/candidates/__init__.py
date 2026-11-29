"""The 100 candidate Stuff+ / Location+ features (experiments only; no warehouse table).

Plan: ``data/research/reports/100 Stuff+ and Location+ features 2026-11-27.md``. Every
function is named after its row in that plan, takes a :class:`FeatureContext` and returns one
float per pitch, in the context's row order, with ``NaN`` where an input is missing.
"""
