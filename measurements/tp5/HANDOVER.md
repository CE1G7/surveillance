# TP-5 handover, 20 December 2026

## What was asked and what was done

| Task | State |
|---|---|
| SEC-09, VT-S09 | executed, **FAIL** on one of five action classes |
| SEC-03, VT-S03.3 | executed, **PASS**, which closes SEC-03 |
| SEC-07, VT-S07.1 sub-case c and VT-S07.2 | executed, both **PASS** |
| Record the media-path observation as a finding | done, **F-1** |
| Update `CLAUDE.md` so the stale audit path does not come back | done, **but see the caveat below** |
| Check the chapter numbering | done, answer below |
| Leave FR-11 | left, recorded as not run |
| Update `sections/testing.tex` | done, TP-5 written |

Nothing was pushed to Overleaf.

## The chapter-numbering answer

**Testing is chapter 8 and the allocation table is Table 8.1.**

The PDF showing "Table 9.1" was real but the cause was not a renumbering.
`sections/testing.tex` carried **two** `\chapter{Testing}` commands. The second
opened a further chapter, the allocation table sat after it, and the discussion
and conclusion rendered as 10 and 11. `implementation.tex` has been enabled
throughout and is chapter 7. Marius removed the duplicate at 12:41 on
20 December. The file now holds one `\chapter`, the report has ten chapters,
and testing is the eighth. Chapter 8 and Table 8.1 are safe to cite.

## The thing that most needs attention

Marius pushed eleven commits to Overleaf between 12:22 and 12:55 on 20 December
and **replaced chapter 8 entirely**. All eight verification cases that TP-5 was
to execute, VT-11.1, VT-11.2, VT-S03.1, VT-S03.2, VT-S03.3, VT-S07.1, VT-S07.2
and VT-S09, no longer appear anywhere in the report, and neither do the former
sections 8.1 to 8.8 or the other thirty case specifications. The chapter is now
TP-1 to TP-4 only.

The cases were executed as written before they were removed, so the evidence in
this directory stands on its own. TP-5 was allocated in Table 8.1 and had no
section, so the results were written there, in the format TP-1 to TP-4 use.

**Someone still has to get TP-5 into Overleaf**, and it is worth agreeing with
Marius before he rewrites the chapter a twelfth time.

## Caveat on CLAUDE.md

`CLAUDE.md` is listed in `.gitignore`, so the correction to the audit-log path
exists only on this machine and will not reach the group. It was not
force-added, because the ignore entry looks deliberate. If the correction
should be shared it needs a different home or an explicit `git add -f`.

## Branches in the report clone, none pushed

| Branch | Head | Keep? |
|---|---|---|
| `tp5-results` | `fc126c1` | **yes.** TP-5 with its results, rebased onto `origin/main` `5db3d4a`, applies cleanly |
| `tp5-execution` | `c43078e` | no, superseded by `tp5-results` |
| `testing-tp-sections` | `a93f282` | no. It rewrote TP-1 to TP-3 and repaired the block, and Marius has since rewritten all of it himself |
| `punctuation-cleanup` | `1b2d592` | **decide.** Removes 167 semicolons and em dashes across nine files from base `18df194`. The testing chapter it touched no longer exists in that form, so it would need redoing for chapter 8. The other eight files still apply |
| `report-completion` | `a11b799` | no. The 31 commits you rejected on 17 December. Kept because deleting it was never authorised |

`main` is still at `18df194` locally and has not been touched.

## Rig left running, as instructed

Postgres container up, API on `127.0.0.1:8000` restarted at the default
configuration, TC-1 objects intact: area 2 "TP5 Area Two", camera 3, user 3
`tp5.operator@example.com`. TC-2 reverted in `api/.env`, which stays untracked.
The uvicorn stdout logs are on disk but ignored by git, because the access log
recorded a signed media URL and a bearer token.

## Open, not started, not authorised

A SEC-04 case reaching the media path. F-1 established that clips and snapshots
are guarded by a signed URL rather than by the session, but whether a URL issued
for one area's clip can be replayed for another's was never tested, and TP-7 has
no case that reaches the media path at all.
