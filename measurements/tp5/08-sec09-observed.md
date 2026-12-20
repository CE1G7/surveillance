# VT-S09 observed

Baseline: highest audit id before the stimuli is 75. Only entries above it are judged.

1. successful login -> HTTP 200
2. failed login -> HTTP 401
3. denied access -> admin-only endpoint HTTP 403, foreign area HTTP 404
4. privilege change (area_ids + area 1) -> HTTP 200
5. event record fields: ['area_id', 'bbox', 'camera_id', 'clip_url', 'confidence', 'config_version', 'detected_at', 'has_clip', 'id', 'received_at', 'seq', 'snapshot_url', 'starred', 'zone_id']
5. clip fetch via signed URL -> HTTP 200

## New audit entries (6)

| id | timestamp | user_id | action | area_id | detail present |
|---|---|---|---|---|---|
| 76 | 2026-12-20T12:42:05.865225Z | 1 | `login` | None | no |
| 77 | 2026-12-20T12:42:05.954869Z | 1 | `login_failed` | None | no |
| 78 | 2026-12-20T12:42:06.054361Z | 3 | `login` | None | no |
| 79 | 2026-12-20T12:42:06.108662Z | 1 | `user_updated` | None | yes |
| 80 | 2026-12-20T12:42:06.158429Z | 1 | `user_updated` | None | yes |
| 81 | 2026-12-20T12:42:06.209954Z | 1 | `clip_viewed` | 1 | yes |

## Class coverage

| Class | Recorded | Action observed |
|---|---|---|
| 1 successful login | yes | `login` |
| 2 failed login | yes | `login_failed` |
| 3 denied access | **no** | none. Neither the 403 from the admin-only endpoint nor the 404 from the foreign area produced any entry |
| 4 privilege change | yes | `user_updated` |
| 5 clip view or export | yes | `clip_viewed` |

The class-3 result was checked two ways: no new entry appeared for either
denial, and the action vocabulary served by the build holds no name for a
denial at all. The gap is in the application, not in the matching.

## Field completeness over the new entries

- entries missing an actor: **0**
- entries missing a timestamp: **0**
- entries missing an action: **0**

## Sensitive-content scan

Scanned 81 entries, 81 in the log. Counts only, no matched value is reproduced.

| Pattern | Occurrences |
|---|---|
| seed password | 0 |
| operator test password | 0 |
| JWT-shaped token | 0 |
| bcrypt or argon hash | 0 |
| password/secret/token key | 0 |
| base64 media blob (>200 chars) | 0 |

Total sensitive occurrences: **0**

## Verdict

Classes recorded: 4 of 5. Sensitive occurrences: 0.
**FAIL** against the pass criterion, which needs all five classes and zero occurrences.
