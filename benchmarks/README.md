# WFOMC benchmarks

The benchmark entry points are:

- `cases.py`: the complete deterministic catalog of 165 concrete problems;
- `run.py`: run all 165 cases;
- `run_paper.py`: run the 336 fixed-grid Core cases used by the paper
  experiments;
- `run_decomposition_ablation.py`: compare the BP-tree candidate strategies
  on the four eight-type sparse-interaction graphs.

The runners have no inventory selectors.  Each entry point owns one explicit
catalog, while both runners use the same BP-DP, Fast, and Incremental3
measurement implementation.

Run the commands below from the repository root after `uv sync --locked`.
The benchmark scripts and data are available in the repository checkout.

## Reproduce the paper figures from recorded measurements

The [AAAI-27 data directory](paper/data/README.md) contains the five input CSVs
for the four scaling figures and the recorded planner ablation. To regenerate
the figures and numerical summary without rerunning the solvers:

```console
uv run --locked python scripts/plot_paper_results.py \
  benchmarks/paper/data/paper-core-additional-2x/results.csv \
  --third-results \
    benchmarks/paper/data/paper-core/results.csv \
    benchmarks/paper/data/typed-sparse-interaction/results.csv \
    benchmarks/paper/data/new-paper-cases/results.csv \
    benchmarks/paper/data/paper-new-mln-additional-1x/results.csv \
  --aggregate-csv benchmark-results/paper-aggregate-3x/results.csv \
  --summary benchmark-results/paper-aggregate-3x/summary.json \
  --figure-dir benchmark-results/paper-aggregate-3x/figures
```

The aggregator requires all three measurements to succeed before reporting
their median. It also validates case metadata, sample counts, exact result
strings, and the expected coverage of 336 instances in 28 families.

## Run

```console
uv run python benchmarks/run.py \
  --protocol compile-once \
  --repetitions 3 \
  --timeout 30 \
  --memory-gib 4
```

To collect a new timing cohort for the paper benchmark and plot it with the same
aggregation script, collect two and one cold repetitions in separate output
directories:

```console
uv run --locked python benchmarks/run_paper.py \
  --repetitions 2 --memory-gib 4 --out benchmark-results/paper-new-2x
uv run --locked python benchmarks/run_paper.py \
  --repetitions 1 --memory-gib 4 --out benchmark-results/paper-new-1x
```

Use the new two-repetition CSV as the first plotting input and the new
one-repetition CSV as the sole `--third-results` input. Choose a fresh aggregate
output directory. Solver times depend on the selected machine and tool versions.

For the paper's planner ablation, run:

```console
uv run python -m benchmarks.run_decomposition_ablation \
  --domain-size 40 \
  --timeout 300 \
  --memory-gib 4 \
  --repetitions 1 \
  --out benchmark-results/decomposition-ablation
```

The ablation records the selected strategy, BP- and join BP-widths, planner
work estimates, peak RSS, exact-result hash, and cold runtime for
heuristic-only, exact subset-cost, forced tail-caterpillar, and forced greedy
agglomeration.

The paper runner fixes all 28 problem-specific domain grids in
`run_paper.py`.  It defaults to three cold repetitions, a 300-second timeout,
and early stopping for larger domains in the same algorithm/family series.
Four cell sparse-interaction families, five properly coloured regular-graph
configurations, Friends & Smokers, Academic Advising, ID2 Gene Regulation,
the IMDB WorkedUnder FO2 fragment, and WebKB link classification are
paper-only and do not extend the general catalog in `cases.py`.  The
supplementary figures follow the same grouping: cell sparse-interaction
families, all 19 combinatorial structures in one figure, and relational
models.

The full runner defaults to `benchmark-results/`; the paper runner defaults to
`benchmark-results/paper-core/`.  Use `--out` to choose a different location.
A run writes `manifest.json`, `results.csv`, and `summary.md`; resumption is
allowed only when the complete manifest identity matches.  Use `--no-resume`
to replace an existing run.

`cold` gives every measured solve a fresh runtime.  `compile-once` groups only
cases with exactly the same domain-free problem, compiles once per repetition,
and evaluates the group's domains in increasing order.  These protocols answer
different questions and should not be combined into one speed ratio.

Statuses distinguish unsupported inputs, invalid inputs, timeouts, memory
limits, and worker failures.  Correctness compares algorithms on identical
cases and applies each case's correction divisor when comparing alternative
encodings of the same mathematical problem.

## BP diagnostics and LVE/LJT benchmarks

Use the paper experiment CLI to list runs, verify inputs, and inspect native options.

```sh
uv run --locked python -m benchmarks.paper list
uv run --locked python -m benchmarks.paper verify
uv run --locked python -m benchmarks.paper run --dry-run relational-direct
uv run --locked python -m benchmarks.paper run relational-direct -- --help
```

`list`, `verify`, `doctor`, `--dry-run`, and native `--help` do not launch
inference or create result directories. Native arguments follow `--`; shared
configuration options precede the subcommand. For example:

```sh
uv run --locked python -m benchmarks.paper --output-root /path/to/new-runs \
  run --dry-run relational-direct -- --families imdb-worked-under-fo2 --domains 4 8
```

The explicit family/domain selectors above replace the default direct-input
grid; they are not silently overridden by it. A normal run refuses existing
result directories according to the underlying protocol. Supply a fresh
`--output`, `--output-dir`, or `--tag` to retain separate runs.

### Experiment map

Sources in the table are under `benchmarks/paper/`. Each entry describes a
specific encoding, engine, or timing protocol.

| Maintained name(s) | Source | Purpose and important distinction |
|---|---|---|
| `diagnostics-case`, `diagnostics-pilot` | `run_odsq_diagnostics.py`, `run_odsq_batch.py` | Nonoverlapping stage timers, widths, selected 84-case pilot |
| `full-grid`, `width-census` | `full-grid/run_full_grid.py`, `full-grid/census.py` | All 336 cases; cold, tree reuse, cell-graph/tree reuse; structural census |
| `full-grid-analysis`, `full-grid-status` | `full-grid/analyze.py`, `full-grid/status.py` | Offline coverage and accounting analysis, read-only status for a server-layout run |
| `diagnostics-analysis`, `diagnostics-recovery` | `analyze_odsq_results.py`, `run_odsq_recovery.py` | Original pilot/recovery artifacts with strict provenance matching |
| `sparse-pilot`, `imdb-pilot` | `lve-ljt-pilot-20261027/run_pilot.py`, `imdb-pilot/` | Initial LVE/LJT pilots; sparse input is edge-marginalized and bit encoded |
| `relational-direct`, `relational-folded`, `relational-analysis` | `lve-ljt-pilot-20261027/relational-direct-20261027/` | All original predicates; equivalent prior factorization; fresh-run analysis |
| `fs-signed`, `fs-pair`, `fs-scaling`, `fs-operators` | `lve-ljt-pilot-20261027/fs-signed-skolem-20261027/` | Signed existential elimination, distinct pair-preprocessed encoding, bounded operator diagnostics |
| `academic`, `academic-collapsed`, `id2`, `webkb` | `lve-ljt-pilot-20261027/other-models-20261027/` | Additional retained/marginalized/recoded representation controls |
| `proper-colouring`, `cardinality-grounded`, `cardinality-counted`, `existential`, `asymmetric` | `lve-ljt-pilot-20261027/remaining-models-20261027/` | Further families and explicitly different counting/existential encodings |
| `imdb-scaling`, `bp-scaling`, `bp-repetitions`, `encoding-scout` | `lve-ljt-pilot-20261027/scaling-20261027/` | Scaling and representation scouts |

The source inventory covers 92 Python/Java sources, three JSON inputs, 23
small BLOG fixtures, and two frozen Java inputs. `migration-manifest.json`
records the original and published SHA-256 hashes for all 120 imported files.
It also records the original SHA-256 of the archived server launcher.

These protocols must not be pooled: original versus compiled input, direct
versus marginalized relations, categorical/bit recoding, cold versus reused
structure, Java floating point versus BP exact arithmetic, and diagnostic versus
quiet timing all remain explicit distinctions. Failed counts are not timings;
array limits, heap exhaustion, timeouts and skipped slots stay separate.

### Paths and native tools

Configuration precedence is the CLI option, the environment variable, then
the default shown below.

| Shared CLI option | Environment | Default |
|---|---|---|
| `--repo` | `WFOMC_REPO` | This checkout |
| `--python` | `WFOMC_PYTHON` | Current Python interpreter |
| `--java`, `--javac` | `WFOMC_JAVA`, `WFOMC_JAVAC` | `JAVA_HOME/bin`, then PATH |
| `--jar` | `WFOMC_LIFTED_JAR` | `.cache/wfomc/lifted/fojt.jar` in the checkout |
| `--output-root` | `WFOMC_PAPER_OUTPUT` | `benchmark-results/paper/runs/` |
| `--archive-root` | `WFOMC_PAPER_ARCHIVE` | `benchmark-results/paper/archive/` |

Explicit native path options override shared defaults. Repeated managed path
options are rejected rather than letting a later unchecked argument bypass
output protection. The maintained launcher gives children a clean PYTHONPATH
containing the checkout and experiment sources, not unrelated workspace modules.
New outputs cannot target source directories or the configured evidence archive.
`WFOMC_NATIVE_LOCK` optionally selects the shared native-resource lock.

Download the
[pinned IFIS LVE/LJT distribution](https://github.com/StatisticalRelationalAI/LiftedCausalInference/blob/2fa9fd6b21e70345ffef62424a4107e4f022e7a5/instances/ljt-v1.0-jar-with-dependencies.jar)
from upstream and configure its location. See the
[upstream license](https://github.com/StatisticalRelationalAI/LiftedCausalInference/blob/2fa9fd6b21e70345ffef62424a4107e4f022e7a5/LICENSE).
The required JAR SHA-256 is:

```text
1651dc05d96c74a50c74f5b0e69386e521725afb0dcec07b8b8aa44ed1341d14
```

Actual native execution checks this digest and Java/Javac availability first.
The historical local runs used Java 25; select the matching JDK explicitly when
reproducing that environment. Merely having a different Java on PATH does not
reproduce the old runtime environment.

For the initial sparse pilot, prepare the adapter/worker workspace separately
from timed runs:

```sh
uv run --locked python -m benchmarks.paper --jar /path/to/fojt.jar prepare-native
uv run --locked python -m benchmarks.paper --jar /path/to/fojt.jar run sparse-pilot
```

For new direct/folded experiments, the maintained defaults form this sequence:

```sh
uv run --locked python -m benchmarks.paper --jar /path/to/fojt.jar run relational-direct
uv run --locked python -m benchmarks.paper --jar /path/to/fojt.jar run relational-folded
uv run --locked python -m benchmarks.paper run relational-analysis
```

Folded runs consume the matching **new** direct BP cohort, never silently reuse
the archived cohort with different source fingerprints. If using custom outputs
or grids, provide matching `--bp-results`, `--case-grid`, `--direct-results` and
`--folded-results` explicitly. `relational-analysis` has no required historical
archive and accepts optional `--operator-audit`; its strict source, count, grid
and cohort checks are retained.

### BP diagnostics on Linux

The fixed-grid numerical campaign and census retain their Linux `taskset`,
affinity, fork and process-monitoring requirements. They require a working
pinned Ganak installation and the same environment preflight as the original
protocol. Set `GANAK` and any required library paths explicitly. No fallback
environment is silently accepted by the full-grid preflight. CPU assignments
must be valid on the selected host; use native `--help` to configure them.

For example, inspect rather than launch a new full-grid campaign with:

```sh
uv run --locked python -m benchmarks.paper run --dry-run full-grid
uv run --locked python -m benchmarks.paper run full-grid -- --help
```

For a fresh campaign, use the `full-grid` entry with explicit checkout,
output, and CPU settings. The original server launcher is in the historical
archive. The public catalog keeps the same 28 families and 336 cases and has
its own SHA-256. New width censuses use the public catalog by default.

Asymmetric-input experiments validate the graph against the
[archived paper input](paper/data/benchmark_problem_instances.tex):

```sh
uv run --locked python -m benchmarks.paper run --dry-run asymmetric -- \
  --supplement benchmarks/paper/data/benchmark_problem_instances.tex
```

Supply the pinned JAR and omit `--dry-run` to execute the benchmark.
FS pair scaling requires a newly generated
`--validate-oracle-only` audit matching the migrated runner bytes; an old oracle
audit does not certify new source bytes.

## Historical evidence and archived controls

Set `--archive-root` to the original results archive for commands that
use historical raw files. Run manifests record the checkout path and tool environment for
provenance. Historical full-grid audits must supply the archive's original
catalog explicitly so its SHA-256 matches the recorded census:

```sh
uv run --locked python -m benchmarks.paper run full-grid-analysis -- \
  --catalog "$ARCHIVE/full-grid/catalog.json" \
  --results "$ARCHIVE/full-grid/profile-results" \
  --census "$ARCHIVE/full-grid/census-results.json" \
  --output-dir benchmark-results/historical-full-grid-analysis
```

Here `ARCHIVE` points to an unchanged historical archive. Recovery checks use
the original source bytes, tools, and environment. `full-grid-status` expects
a server-layout `--root` containing `profile-results/`, `full-grid/catalog.json`,
launch metadata, and census results.

Several one-shot analyses and heap/grounding controls are retained for source
inspection but guarded as historical-only. They depend on original frozen
source hashes and datasets, so they are not advertised as runnable maintained
commands. Pure model/reference/controller functions remain usable. See the
[lifted source inventory](paper/lve-ljt-pilot-20261027/README.md) for the exact list.
The original copies in the paper workspace remain untouched and available for
their original audit context. No changed runner is substituted into old hashes.

## Tests and verification

```sh
uv run --locked python -m pytest -q tests/unit/test_paper_cli.py \
  tests/unit/test_paper_diagnostics.py \
  tests/unit/test_paper_inventory.py \
  tests/unit/test_paper_lifted.py
```

These normal-suite tests cover the imported source/input inventory, byte-pinned
helpers/fixtures, all maintained help entry points from an unrelated directory,
path precedence and write guards, fresh-run analysis with synthetic strict-audit
fixtures, accounting/checkpoints and pure count/encoding/controller contracts.
They run the 45 original solver-free diagnostics tests in isolated processes.
They do not require a native JAR, launch Java/Ganak, or start benchmark jobs.

Original adjacent test files mix semantic tests with historical-data or native
engine audits. The normal test bridges select only safe classes. Native
contract tests require explicit `WFOMC_PAPER_RUN_ENGINE_TESTS=1` and are not
part of ordinary verification. Historical hash assertions remain historical;
they are not rewritten to pass against migrated sources.

See [verification](paper/VERIFICATION.md) for the checks and their coverage.

## Case keys

Keys describe the mathematical problem and encoding.  Representative examples
are:

```text
core/permutations/fo2-cardinality-reduction/n100
core/derangements/fo2-cardinality-reduction/n100
core/undirected-3-regular/fo2-cardinality-reduction/n60
core/3-edge-disjoint-perfect-matchings/fo2-cardinality-reduction/n20
core/typed-path-relation-k8/n120
core/properly-4-coloured-undirected-3-regular/fo2-cardinality-reduction/n20
core/properly-4-coloured-undirected-4-regular/fo2-cardinality-reduction/n20
core/friends-smokers/n100
core/academic-advising/n20
core/id2-gene-regulation/n14
core/imdb-worked-under-fo2/n64
core/webkb-link-classification/n20
c2/undirected-3-regular/direct-c2/n20
c2/undirected-3-regular/fo2-cardinality-reduction/n20
unary/bi-total-relation/sx-cardinality/exact/n100
```

For cases 1--4 and 9--14 of the original 14-family Core suite, Incremental3
receives the original C2
sentence with counting quantifiers.  BP-DP and Fast receive the corresponding
weighted-Skolem FO2 matrix completed by binary cardinality constraints.  The
CSV records this algorithm-specific choice in `input_variant`.  An undirected
`k`-regular reduction carries a `(k!)^n` correction divisor, while its original
C2 input has divisor one.  The five properly coloured regular-graph
configurations use the same split: BP-DP and Fast receive the reduction, while
Incremental3 receives the parameter-matched original C2 sentence.
