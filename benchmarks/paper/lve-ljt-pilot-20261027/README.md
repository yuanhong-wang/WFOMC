# LVE/LJT benchmark protocols

This tree integrates all 80 non-snapshot experiment source files from the
2026-10-27 pilot and its 2026-10-28 diagnostic extensions. It preserves the
historical directory layout and separate protocols. It is not a new experiment
campaign, and no recorded timings or outcomes are vendored here.

Use the maintained `python -m benchmarks.paper` command to discover supported
entry points and inspect their help. Direct Python script help also works from
another working directory when the project's development dependencies are
installed. Java is optional until an explicitly requested native run.

## Configuration and outputs

Shared configuration is in `../paths.py`. Repository, Python, Java/Javac and
baseline JAR defaults are portable and configurable through the documented
`WFOMC_*` environment variables. The public command also accepts explicit path
options. A new `--tag` resolves below the configured output root, retaining the
protocol's relative directory; existing result directories are never reused.
Explicit output destinations cannot be inside source or historical-evidence
trees. `WFOMC_NATIVE_LOCK` optionally overrides the single shared native lock
under the operating system's temporary directory.

No model generator, correction factor, timer boundary, numerical precision,
failure classification, or cohort-completeness gate was changed by migration.
All Java sources retain their original bytes. The baseline JAR is not bundled;
the required SHA-256 is
`1651dc05d96c74a50c74f5b0e69386e521725afb0dcec07b8b8aa44ed1341d14`.

The original sparse pilot still requires an explicit `--work` containing its
compiled adapter and BP worker. Asymmetric runs check the graph transcription
against `--supplement benchmarks/paper/data/benchmark_problem_instances.tex`
from the repository root.

## Protocol inventory

| Directory | Sources | Scope |
|---|---:|---|
| Root | 5 | Sparse eight-cell pilot, exact checks, worker, historical analyzer |
| `imdb-pilot` | 3 | Three-clause original MLN pilot |
| `scaling-20261027` | 8 | IMDB scaling, BP scout/repetitions, categorical encoding scout |
| `other-models-20261027` | 10 | Academic advising, ID2, WebKB and independent references |
| `remaining-models-20261027` | 18 | Asymmetric, counted/grounded cardinality, existential, colouring, heap controls |
| `fs-signed-skolem-20261027` | 18 | Signed elimination, pair preprocessing, semantic audits and controls |
| `relational-direct-20261027` | 12 | Direct/folded models, references, controller tests, quiet-counter adapter |
| `additional-smoke` | 1 | Historical native-CLI discrepancy control |
| Three width/partition audit directories | 5 | Read-only Java observers and partition-interface controls |

Inputs retained are the direct experiment's grid, two explicit control BLOG
files, and 21 small diagnostic BLOG models. Generated run models, results,
manifests, logs, traces, compiled classes, and cache files remain external.

Two deliberately frozen runtime dependencies are retained under `fixtures/`:

| Fixture | Original source location | SHA-256 |
|---|---|---|
| `encoding-scout/CountAdapter.java` | `scaling-20261027/encoding-scout/results/CountAdapter.java` | `017c271fecf6cee8f8861bcee95c6f1617d00703117d29f7427d9bd1a9714d8a` |
| `joint-range/InspectRange.java` | `fs-signed-skolem-20261027/pair-marginalized-no-constraint-scout/source-snapshot/InspectRange.java` | `e8b1266ffe5a9d2c6b3d35f7cdd00a6839786f24be607b0308b3151b8ad68acf` |

The first is the exact adapter selected by `encoding-scout/reproduce.py`. The
second inspects the Joint rather than Cell type for the FS scaling controller.
They are execution dependencies, not a general import of historical snapshots.

## Historical evidence and hash boundaries

Set `WFOMC_PAPER_ARCHIVE` to the original results archive or an unchanged
copy containing `lve-ljt-pilot-20261027/`. Archive-aware comparator
lookups use this root; original recorded paths and source hashes are not
rewritten. Folded runs reuse the fresh migrated direct-run output through
`--bp-results`; their strict source checks do not accept a historical cohort
made by different source bytes. Alpha-one controls require the earlier
encoding-control cohort.

`relational-direct-20261027/analyze_direct.py` is a maintained, engine-free
analyzer for fresh runs. Supply `--direct-results`, `--folded-results` and a
fresh `--output-dir`. It strictly audits both batches, verifies their baseline
relationship and matching grids/repetitions, and creates `analysis.json`,
`comparison.csv` and `timing-table.md` outside either input tree. The grid size
and repetition count come from the audited manifests, not historical constants.
`--operator-audit` is optional; if supplied, its diagnostic-only status and raw
artifact hashes are checked. No old manuscript archive or test-snapshot name is
required. The old fixed-context analyzer remains as `historical_main` solely
for source inspection.

FS pair scaling deliberately still checks that its oracle audit matches the
runner's exact source hash. Historical audits do not certify the modified path
glue. Before any future scaling run, explicitly generate a new audit using
`--validate-oracle-only`; its default destination is outside this source tree.
The historical audit is never updated or silently accepted for new source bytes.

Historical analyzers and fixed one-shot controls are preserved for inspection,
but their executable guards report that they are not maintained entry points.
These are the root analyzer; the FS analyzers and `verify_ground_ve`,
`verify_ljt_alpha`, `verify_signed_toy`; the ID2
analyzer and heap-sensitivity wrapper; the existential analyzer; both nested
heap-3g wrappers; and the additional-smoke native-CLI script. Their functions
remain available as historical source. Reproducing those original audit
contexts requires their original frozen code and external evidence, not
substitution of migrated files into old SHA assertions.

## Verification without benchmark execution

`tests/unit/test_paper_lifted.py` selects the original pure semantic and
mocked-controller test classes, checks runtime fixture hashes and source/input
coverage, and checks supported `--help` entry points from an empty directory.
It does not launch a Java compiler, a native engine, or a WFOMC benchmark job.

Original mixed test files remain next to their sources. Historical-data classes
are explicitly skipped because they assert old runner hashes and absolute
artifact paths; run the original frozen suite for those archive assertions.
The Java contract class is disabled unless
`WFOMC_PAPER_RUN_ENGINE_TESTS=1` is explicitly set. It is not selected by the
normal migrated test bridge.
