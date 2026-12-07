# AAAI 2027 benchmark data

These CSV files preserve the recorded results used for the paper figures and
planner ablation. The [benchmark guide](../../README.md) gives the commands
for rebuilding the figures and running fresh benchmarks. Each row records one
algorithm and case, or one planner strategy and case for the ablation.

| Dataset | Role | Rows |
| --- | --- | ---: |
| `paper-core-additional-2x` | Two-repetition run on the 336-case plotting grid | 1,008 |
| `paper-core` | Third measurements for the original core cases | 453 |
| `typed-sparse-interaction` | Third measurements for the typed sparse-interaction cases | 147 |
| `new-paper-cases` | Third measurements for the additional combinatorial cases | 234 |
| `paper-new-mln-additional-1x` | Third measurements for the relational cases | 174 |
| `decomposition-ablation` | Planner strategy comparison | 16 |

Every CSV row records historical run commit
`3107031fb30c27690582e3b557edd106cf086fa7`. The four additional plotting cohorts
also record tracked working-tree changes in their original run manifests.
The `paper-core` manifest records an empty tracked diff. The planner ablation
records the commit as its source identifier. The plotting script in this
checkout aggregates those historical measurements.

`benchmark_problem_instances.tex` is the supplement input used to validate the
asymmetric benchmark graph. From this directory, verify the CSV and TeX files
with `sha256sum -c SHA256SUMS` or `shasum -a 256 -c SHA256SUMS`.
