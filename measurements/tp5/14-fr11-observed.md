# VT-11.1 observed

Oracle read 232 rows from the table with one raw SELECT and applied the
filter predicates in Python, independently of the repository under test.

| # | Filter | API total | oracle count | set diff | pages==unpaged | dupes across pages | verdict |
|---|---|---|---|---|---|---|---|
| 1 | `area_id=1` | 159 | 159 | 0 | yes | 0 | PASS |
| 2 | `camera_id=2` | 82 | 82 | 0 | yes | 0 | PASS |
| 3 | `min_confidence=0.72` | 119 | 119 | 0 | yes | 0 | PASS |
| 4 | `starred=true` | 45 | 45 | 0 | yes | 0 | PASS |
| 5 | `from=2026-12-12T00:00:00Z` | 146 | 146 | 0 | yes | 0 | PASS |
| 6 | `to=2026-12-13T00:00:00Z` | 123 | 123 | 0 | yes | 0 | PASS |
| 7 | `area_id=1&starred=true` | 30 | 30 | 0 | yes | 0 | PASS |
| 8 | `camera_id=1&min_confidence=0.8` | 29 | 29 | 0 | yes | 0 | PASS |
| 9 | `area_id=2&has_clip=true` | 73 | 73 | 0 | yes | 0 | PASS |
| 10 | `starred=false&has_clip=false` | 59 | 59 | 0 | yes | 0 | PASS |
| 11 | `from=2026-12-11T00:00:00Z&to=2026-12-13T00:00:00Z` | 74 | 74 | 0 | yes | 0 | PASS |
| 12 | `camera_id=3&starred=true` | 15 | 15 | 0 | yes | 0 | PASS |
| 13 | `min_confidence=0.5&has_clip=true` | 121 | 121 | 0 | yes | 0 | PASS |
| 14 | `from=2026-12-12T20:20:20Z` | 117 | 117 | 0 | yes | 0 | PASS |
| 15 | `to=2026-12-12T20:20:20Z` | 115 | 115 | 0 | yes | 0 | PASS |
| 16 | `to=2026-12-15` | 196 | 196 | 0 | yes | 0 | PASS |
| 17 | `min_confidence=0.615` | 148 | 148 | 0 | yes | 0 | PASS |
| 18 | `min_confidence=1.0` | 0 | 0 | 0 | yes | 0 | PASS |
| 19 | `camera_id=999` | 0 | 0 | 0 | yes | 0 | PASS |
| 20 | `area_id=1&camera_id=3` | 0 | 0 | 0 | yes | 0 | PASS |

## The criteria the case names, checked one by one

| Criterion | Observed | Verdict |
|---|---|---|
| zero set differences across all combinations | 0 combinations differ | PASS |
| reported totals equal true counts | checked per combination above | PASS |
| page union equals the unpaged set, no duplicates | checked per combination above | PASS |
| a threshold equal to a stored confidence includes that event | 28 events at 0.615, all present: True | PASS |
| a selected end date includes events occurring throughout that day, for the request the dashboard forms | 36 events on 15 December, 36 returned for `to=2026-12-16T00:00:00` | PASS |
| the same day bounded on both sides returns that day and nothing else | 36 returned against 36 stored | PASS |
| (recorded, not a criterion) the raw end date sent unchanged | 0 of 36 returned for `to=2026-12-15` | excludes the day, as the exclusive bound specifies |

Bound behaviour, recorded for completeness: `from` equal to a stored timestamp includes it (True); `to` equal to a stored timestamp excludes it (True), the bound being exclusive.

## Verdict

**PASS**

