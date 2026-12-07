"""Named, explicitly different experiment protocols.

Only argparse-based public entry points are dispatched here. Frozen one-shot
server launchers, worker modules, Java observers and archive-only analyses
remain available as sources but are not silently executed by discovery.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    name: str
    script: str
    group: str
    description: str
    requires_jar: bool = False
    linux_only: bool = False
    requires_archive: bool = False
    native_workspace: bool = False


PILOT = "lve-ljt-pilot-20261027/"
EXPERIMENTS = (
    Experiment("diagnostics-case", "run_odsq_diagnostics.py", "BP diagnostics", "One-family cold/reuse/width instrumentation"),
    Experiment("diagnostics-pilot", "run_odsq_batch.py", "BP diagnostics", "Selected 84-case CPU-pinned pilot", linux_only=True),
    Experiment("diagnostics-recovery", "run_odsq_recovery.py", "Historical audit", "Explicit recovery of matching pilot artifacts", linux_only=True, requires_archive=True),
    Experiment("diagnostics-analysis", "analyze_odsq_results.py", "Historical audit", "Validate pilot/recovery cohorts without inference", requires_archive=True),
    Experiment("full-grid", "full-grid/run_full_grid.py", "BP diagnostics", "336 cases, three cold/reuse protocols, three repetitions", linux_only=True),
    Experiment("width-census", "full-grid/census.py", "BP diagnostics", "Structural census of all 336 cases", linux_only=True),
    Experiment("full-grid-analysis", "full-grid/analyze.py", "Historical audit", "Validate full-grid timing/width/coverage artifacts"),
    Experiment("full-grid-status", "full-grid/status.py", "Historical audit", "Read a server-layout dataset without launching work"),
    Experiment("sparse-pilot", PILOT + "run_pilot.py", "Lifted baselines", "Path/Tree/Cycle; edge-marginalized bit encoding", requires_jar=True, native_workspace=True),
    Experiment("imdb-pilot", PILOT + "imdb-pilot/run_imdb_pilot.py", "Lifted baselines", "Faithful three-factor IMDB pilot", requires_jar=True),
    Experiment("relational-direct", PILOT + "relational-direct-20261027/run_direct_relational.py", "Lifted baselines", "All original predicates; independent count validation", requires_jar=True),
    Experiment("relational-folded", PILOT + "relational-direct-20261027/run_folded_lve.py", "Lifted baselines", "Equivalent prior-factorization sensitivity; no BP reruns", requires_jar=True),
    Experiment("relational-analysis", PILOT + "relational-direct-20261027/analyze_direct.py", "Analysis", "Strict validation and comparison of fresh direct/folded batches"),
    Experiment("fs-signed", PILOT + "fs-signed-skolem-20261027/run_fs_signed.py", "FS controls", "Signed first-order existential elimination", requires_jar=True),
    Experiment("fs-pair", PILOT + "fs-signed-skolem-20261027/run_pair_marginalized.py", "FS controls", "Explicit pair-marginalized alternative, not direct input", requires_jar=True),
    Experiment("fs-scaling", PILOT + "fs-signed-skolem-20261027/run_pair_scaling.py", "FS controls", "Pair encoding scaling with separately validated oracle", requires_jar=True),
    Experiment("fs-operators", PILOT + "fs-signed-skolem-20261027/run_fs_diagnostics.py", "Operator diagnostics", "Bounded native operator trace, never benchmark timing", requires_jar=True),
    Experiment("academic", PILOT + "other-models-20261027/academic-advising/run_academic_pilot.py", "Alternative encodings", "Retained relation, recoded attributes", requires_jar=True),
    Experiment("academic-collapsed", PILOT + "other-models-20261027/academic-advising/run_collapsed_pilot.py", "Alternative encodings", "Relation-marginalized Academic Advising", requires_jar=True),
    Experiment("id2", PILOT + "other-models-20261027/id2-gene-regulation/run_id2.py", "Alternative encodings", "Retained- and marginalized-relation ID2 controls", requires_jar=True),
    Experiment("webkb", PILOT + "other-models-20261027/webkb-link-classification/run_webkb.py", "Alternative encodings", "Retained/marginalized Links encodings", requires_jar=True),
    Experiment("proper-colouring", PILOT + "remaining-models-20261027/proper-colouring/run_proper_colouring.py", "Other families", "Proper-colouring direct inference controls", requires_jar=True),
    Experiment("cardinality-grounded", PILOT + "remaining-models-20261027/cardinality-grounded/run_cardinality.py", "Other families", "Explicitly grounded-cardinality controls", requires_jar=True),
    Experiment("cardinality-counted", PILOT + "remaining-models-20261027/cardinality-counted/run_counted.py", "Other families", "Counted-cardinality alternative", requires_jar=True),
    Experiment("existential", PILOT + "remaining-models-20261027/existential-models/run_existential.py", "Other families", "Explicit existential-elimination alternatives", requires_jar=True),
    Experiment("asymmetric", PILOT + "remaining-models-20261027/asymmetric-and-feasibility/run_asymmetric.py", "Other families", "Asymmetric graph and feasibility controls", requires_jar=True),
    Experiment("imdb-scaling", PILOT + "scaling-20261027/imdb-scaled/run_imdb_scaled.py", "Scaling controls", "Numerically rescaled IMDB encoding", requires_jar=True),
    Experiment("bp-scaling", PILOT + "scaling-20261027/bp-scout/run_bp_scout.py", "Scaling controls", "Original-input BP scaling scout"),
    Experiment("bp-repetitions", PILOT + "scaling-20261027/bp-scout/run_bp_repetitions.py", "Scaling controls", "Fresh repetitions of the BP scout"),
    Experiment("encoding-scout", PILOT + "scaling-20261027/encoding-scout/run_enum_scout.py", "Scaling controls", "Explicit enumeration-encoding scout", requires_jar=True),
)


def experiment(name: str) -> Experiment:
    for entry in EXPERIMENTS:
        if entry.name == name:
            return entry
    raise ValueError(f"Unknown paper experiment: {name}")
