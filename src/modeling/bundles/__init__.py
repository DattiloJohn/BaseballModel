"""The testing plan's Phase 5 input bundles B1-B10 (README §9 item 52). Experiments only.

Each module builds one bundle's inputs in memory from the read-only warehouse, one row per game
(``table(connection, last_season)``, indexed by ``game_pk``, never missing). No table is built.
"""
