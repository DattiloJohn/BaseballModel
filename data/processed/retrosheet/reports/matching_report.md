# Retrosheet ↔ MLB Matching Report

_Generated: 2026-07-07T02:07:53.314658+00:00_

## Totals

| Metric | Value |
|---|---|
| Total Retrosheet games | 25193 |
| Matched (confidence ≥ 90) | 9693 |
| Exact matches (100) | 9505 |
| High-confidence (90–99) | 188 |
| Manual review (70–89) | 0 |
| Unmatched (in MLB seasons) | 25 |
| No MLB data (season not in DB) | 15475 |
| Duplicate matches | 0 |
| Potential collisions | 0 |

## By validation status

| Status | Games |
|---|---|
| no_mlb_data | 15475 |
| matched | 9693 |
| unmatched | 25 |

## Matched games per season

| Season | Matched |
|---|---|
| 2021 | 2421 |
| 2022 | 2420 |
| 2023 | 2427 |
| 2024 | 2425 |

## Notes

- Matching key: park-local date + home code + away code + doubleheader number, validated by final score and winning team.
- MLB database covers 2021–2024 only; Retrosheet 2015–2020 and 2025 games are labelled `no_mlb_data` (no counterpart to match, not a failure).
- Start time / venue / innings are not present on the MLB side, so they are not used as validation fields.
