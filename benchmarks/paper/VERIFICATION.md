# Verification

From the repository root, use the locked Python environment and verify the
paper benchmark inventory and the focused benchmark tests:

```sh
uv sync --locked
uv run --locked python -m benchmarks.paper verify
uv run --locked python -m pytest -q \
  tests/unit/test_benchmark_run.py \
  tests/unit/test_plot_paper_results.py \
  tests/unit/test_paper_cli.py \
  tests/unit/test_paper_diagnostics.py \
  tests/unit/test_paper_inventory.py \
  tests/unit/test_paper_lifted.py
```

The inventory checks the 120 published source and input files against their
recorded SHA-256 hashes. The tests exercise the registered help entry points
with an isolated working directory, input encoding and validation, controller
and analysis behavior, and output guards. They use small fixtures and do not
start the Java baseline, Ganak, or a timing campaign.

The [benchmark guide](../README.md) covers data verification, figure generation,
and the requirements for running native comparisons and auditing historical runs.

In a fresh locked checkout, the default test suite passed 804 tests with
five skips. The four regenerated figures used the same
numerical summary as the archived paper results. The summary covers 336
instances, with 271 solved by BP-DP, 192 by FastWFOMC, and 199 by Incremental3.
The archived full-grid analysis passed its validation with the original
catalog and recorded samples. A planner ablation smoke test at domain size 1
completed all 16 family/strategy combinations.

With the pinned JAR and Java 25, an asymmetric smoke test at domain size 1
completed on BP-DP, LVE, and LJT. At domain sizes 2 and 4, BP-DP and LVE
completed. LJT failed at size 2 and skipped size 4 under the stop rule,
matching the archived run. A fresh Linux full-grid timing run requires the
environment described in the benchmark guide.
