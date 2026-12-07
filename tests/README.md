# Test layout

Tests are organized by responsibility, not by the historical source layout:

- `unit/` checks one typed contract or implementation boundary at a time;
- `integration/` parses complete problems and exercises one or more algorithms;
- `WFOMC_RUN_SLOW=1` enables known slow algorithm combinations.

All modules use the `test_*.py` naming convention. New tests should stay close
to the domain they protect and should use local helpers unless a fixture is
genuinely shared by several files.

Unit tests protect behavior at typed boundaries. They should not freeze source
file names, package layout, removed attributes, or exact `__all__` contents.
Use one table-driven test for variants of the same contract, and put
cross-algorithm/model agreement in `integration/` instead of repeating it in
`unit/`.

The paper benchmark tests check the source and data inventory,
hash-pinned fixtures, CLI help, portable paths, and selected semantic,
controller, and analysis contracts without starting benchmark jobs. The
[benchmark guide](../benchmarks/README.md#tests-and-verification)
describes the separate requirements for native and archive tests.

## Running tests

```bash
uv run --locked python -m pytest -q tests/unit
uv run --locked python -m pytest -q
```
