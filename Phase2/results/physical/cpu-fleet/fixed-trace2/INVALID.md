# CPU fleet, trace 2: invalid runs (kept as a record)

These runs (2026-12-09, from 05:20 UTC) shared C1, C2 and C3 with another experiment that was
already running on the same fleet (a teammate's verification run, started 05:07 UTC under the
router's `fleet-run` lock). These runs were launched without the lock, so the two experiments
overloaded the fleet together.

- `ect/`: 937 of 1,000 successful (63 failed when the C2 server restarted at about 1,457 s),
  p95 2,524 s. Not comparable with any other run.
- `least-outstanding/`: stopped after about 40 requests (no result.json).

The remaining policies were never started. Nothing here is used in the report's results.
