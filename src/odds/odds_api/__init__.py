"""The Odds API: pulling historical odds, loading them, matching events to games, closing lines.

Run in order (README runbook): ``python -m src.odds.odds_api.pull`` (paid API requests),
``python -m src.odds.odds_api.load``, ``python -m src.odds.odds_api.match`` and
``python -m src.odds.odds_api.close``, which writes ``platinum.game_odds`` and
``platinum.game_spread_total``.
"""
