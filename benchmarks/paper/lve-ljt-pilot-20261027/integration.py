"""Path glue for migrated protocols; no inference or filesystem writes on import.

Historical results and their frozen source bytes are external evidence. Never
substitute a migrated source file into a historical SHA-256 assertion.
"""
from pathlib import Path
import os
import sys
import tempfile

from benchmarks.paper.paths import artifact_path, output_root, validate_output

PILOT_ROOT = Path(__file__).resolve().parent


def output_for(source, tag):
    """Resolve a fresh protocol output while retaining its historical topology."""
    relative = Path(source).resolve().relative_to(PILOT_ROOT).parent
    tag = Path(tag)
    if tag.is_absolute():
        validate_output(tag)
        return tag
    if ".." in tag.parts:
        raise ValueError("Output tags must not contain '..'; use --output for an explicit destination")
    destination = output_root() / PILOT_ROOT.name / relative / tag
    validate_output(destination)
    return destination


def archive_for(source, relative="", *, required=False):
    """Resolve external evidence without rewriting its original recorded paths."""
    parent = Path(source).resolve().relative_to(PILOT_ROOT).parent
    # Some historical controls reference a sibling cohort using ../. Normalize
    # that within this pilot before the shared archive containment check.
    combined = Path(os.path.normpath(str(Path(PILOT_ROOT.name) / parent / relative)))
    if combined.parts[0] != PILOT_ROOT.name:
        raise ValueError("Historical evidence must remain within the lifted pilot")
    return artifact_path(combined, required=required)


def historical_only():
    """Stop one-shot archived controls before they launch engines or write files."""
    message = (
        "This historical one-shot control is preserved for inspection only. "
        "Its original frozen sources, inputs and hash-bound records belong to "
        "the external archive (WFOMC_PAPER_ARCHIVE). It is not a maintained "
        "experiment entry point; no engines have been started."
    )
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print(message)
        raise SystemExit(0)
    raise SystemExit(message)


def native_lock():
    """All migrated native controls share the same configurable system lock."""
    return Path(os.environ.get("WFOMC_NATIVE_LOCK", str(Path(tempfile.gettempdir()) / "wfomc-native-3g.lock")))
