# Warmup 4.1.3–4.1.4 verification (offline operator run)

Status: **not completed** — the authorized warmup and its one-time
continuation were both blocked mid-run; `--check-only` was not run
as a success claim. Tasks 4.1.3/4.1.4 remain open.

## Timing (journal)

- Window: **20:43:30–20:44:08 UTC**, 38.8 s by journal `ts`.

## Dry-run (before any inference)

- Status: `dry_run`, pins verified, plan digest recorded in the
  operator kit report (outside git).
- The `12` figure is the shared-series preliminary estimate in the
  journal (wd_full 4 + yolo_geometry 8) — **not** a per-profile total.
  It excludes per-group model loads and future WD crops (8 deferred
  regions). Shared-series estimate within approved limits
  (1800 s wall / 1200 s compute / 200 calls incl. loads / 512 crops /
  reserve 768 MiB / tree 4608 MiB).

## Warmup (exactly one run, confirmed digest)

- Outcome: `blocked`, reason `group_counters_invalid` (the only cause
  recorded by that run).
- Guard: groups_checked=2, groups_executed=1, reserved_calls=10,
  confirmed actual_calls=5 (first YOLO group: load + 4 frame
  inferences), reserved/actual crops=0 at block time.
  `groups_executed=1` counts only groups with valid counters; the
  second group had started. The recorded 5 calls are the confirmed
  part — **total spend is unknown**. WD: 0 saved artifacts.
- Independent store check (copy of the store, stock planning without
  inference): exactly **6 of 8** planned YOLO keys published and
  SHA-verified — person 4/4, face 2/4. One further face key has an
  expired claim without a result; the last has no claim. No active
  claims.
- Journal: `warmup_started` then `warmup_interrupted`
  (reason `group_counters_invalid`, actual_calls=5 recorded).
  Any repeat under the same confirmation is refused by design
  (`uncertain_previous_run`); digest was not changed to bypass.
- Cause detail: **not proven**. That run did not capture the inner
  group report, so refused / launch_failed / stopped /
  worker_result_missing / unknown cannot be distinguished
  retrospectively; a worker-result-missing cause is not established.
  The driver now captures a safe projection (status/stop_reason/
  failure/monitor/returncode counters) before counter checks and
  persists it in journal/report for any future authorized run —
  verified offline only, no rerun.

## One-time continuation (separately authorized, same digest/store)

- Mechanism: token bound to SHA-256 of the previous interrupted
  journal, plan_digest and confirmed evidence keys, appended as
  `continuation_authorized` under the journal lock before execution;
  reuse and old-confirmation-only retries are refused (tested
  offline). Prior attempt deducted conservatively: 10 reserved calls
  and 39 s from the original totals (200 calls / 1200 s compute /
  1800 s wall), full first-attempt spend still unknown.
- Outcome: `blocked`, reason `group_stopped` — the stock monitor
  stopped the first continuation group with
  `reserve_below_minimum`: min available 765.2 MiB vs 768 MiB reserve
  (short by 2.83 MiB) during the YOLO load, before any action
  completed. Window 23.6 s by journal ts; groups_executed=0,
  computed_actions=0, confirmed continuation calls=0 (report total
  10 = prior reservation only). Journal:
  `continuation_authorized` → `warmup_started` →
  `warmup_interrupted` (group_stopped). No self-retry performed; the
  one-time continuation is spent.
- Cache: no new publications and no recomputation of the 6 confirmed
  keys in this run (0 executed groups). Previously verified state
  stands (person 4/4, face 2/4 published; one expired face claim,
  one unclaimed). Claim state left by the stopped group was not
  re-verified by planning here.

## Check-only

Not executed: neither warmup nor its continuation completed, so
24/24 reuse_only readiness (incl. D-without-person and raw_scores)
is **not** established.

## Remaining blockers

- New operator authorization plus materially more free-memory
  headroom: preflight passed (~1708 MiB free) but available memory
  dipped below the 768 MiB reserve during the first group load.
- The in-driver continuation token is one-time per plan; any further
  continuation needs a new operator decision/mechanism.
- Live 4.1.4 check (24/24 reuse_only, D without person) still owed.
