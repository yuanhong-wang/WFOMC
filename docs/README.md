# WFOMC Documentation

This directory contains developer guides, architecture decisions, and
experiment reports for WFOMC.

## Developer Guides

- `adding-an-algorithm.md`: step-by-step guide to algorithm package ownership,
  staged input templates, registration, cache behavior, and verification.

## Current Architecture

- `architecture-ownership-review-2026-07-18.md`: implemented module ownership,
  stage-boundary, cache-lifetime decisions, migration record, and verification
  for the domain-separated engine.
- `adr/0013-evidence-stage-boundaries.md`: raw, reduced, and materialized
  evidence ownership.
- `adr/0014-cell-graph-build-boundary.md`: immutable cell-graph output,
  branch-owned arithmetic, and fast composition.
- `adr/0018-cell-graph-predicate-universe.md`: predicate-vocabulary
  preservation and sound unary/binary pair-table construction.
- `adr/0019-pysat-pysdd-cell-graph-backend.md`: projected cell enumeration and
  exact hybrid pair-factor construction.
- `adr/0023-bounded-pysat-and-metadata-predicate-universe.md`: bounded PySAT
  pair fast path, analytical free atoms, and compact condition factors.
- `adr/0024-ganak-primary-pair-factor-backend.md`: one-shot exact Ganak
  pair-factor WMC with PySDD as an automatic in-process backup.
- `adr/0025-native-boundary-profile-dp.md`: native boundary-profile evaluation,
  factorial-scaled messages, and decomposition planning.
- `adr/0020-unified-cell-graph-package.md`: one shared cell-graph package for
  construction, components, and evidence materialization.
- `adr/0021-error-ownership-and-public-hierarchy.md`: stable public error
  categories, domain ownership, and removal of the ambiguous planning error.
- `adr/0022-standard-library-logging.md`: default-silent library logging,
  CLI verbosity, and bounded phase/timing diagnostics.
- `adr/0015-algorithm-package-convention.md`: consistent spec/input/solve
  ownership across algorithm packages.
- `adr/0026-domain-separated-compilation.md`: separates reusable logical
  compilation from concrete-domain instantiation and stages algorithm-owned
  input templates.

The ownership review and ADR-0026 describe the current engine.

## Experiments

- [AAAI-27 benchmark guide](../benchmarks/README.md) for the paper figures,
  recorded measurements, benchmarks, BP diagnostics, and LVE/LJT comparisons.
- `experiments/cell-graph-pysdd-ganak-polynomial-2026-07-13.md`: exact batched
  PairFactor comparison between the current PySDD evaluator and one-shot Ganak
  polynomial WMC on real and signature-scaling workloads.
- `experiments/incremental3-existential-strategies-2026-07-12.md`: exact-result
  and runtime comparison of counting versus Skolemization.
- `experiments/pre-refactor-test-parity-2026-07-12.md`: restored test coverage,
  exact-result parity, timings, fixed regressions, and remaining slow paths.

## Current Core Flow

```text
Problem (domain-free) + AlgoSpec/options
  -> source feature analysis
  -> CompiledProblem (reusable)
       -> engine applies declared reduction policy
       -> lifted algorithms: one ReducedProblem + compiled weights
       -> direct propositional: compiled source formula + weights
  + Domain
  -> ProblemExecution
       -> engine selects/caches algorithm-owned InputTemplate
       -> nominal Reduced/Grounding InputTemplate.instantiate creates AlgoInput
       -> ExecutionBranch holds problem stage + AlgoInput + decoder
  -> solve
  -> decode
  -> WFOMCResult
```

All registered algorithms use this staged flow. Cell-graph inputs reuse
structural graphs across compatible domain sizes. Propositional inputs reuse
compilation but necessarily ground a fresh CNF for each domain. Incremental3
includes its simplified counting automaton in the input-template key, so a
template is rebuilt only when that automaton's structure changes.

The dependency boundary is strict, including type-only imports: `algo` and
`reduction` depend only on neutral `problem`/`options` contracts, while `engine`
is the sole orchestration layer that depends on both.
