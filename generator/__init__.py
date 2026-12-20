"""Steam Frame Interface Studio - Custom & Generic Facial Interface Generator."""
from __future__ import annotations

from pathlib import Path

GEN_ROOT = Path(__file__).resolve().parent
REPO_ROOT = GEN_ROOT.parent
VENDORED_VALVE_CAD = GEN_ROOT / "assets" / "valve_cad"


def resolve_valve_cad(override: str | Path | None = None) -> dict[str, Path | None]:
    """Locate Valve CAD assets (vendored turnkey pack + optional full 209-part CAD)."""
    full_dir: Path | None = None
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(VENDORED_VALVE_CAD)

    for c in candidates:
        if (c / "cad" / "head_strap" / "SOFT_GOODS__08.stl").exists():
            full_dir = c / "cad"
            break
        if (c / "head_strap" / "SOFT_GOODS__08.stl").exists() and len(list((c / "head_strap").glob("*.stl"))) > 20:
            full_dir = c
            break

    head_strap = VENDORED_VALVE_CAD / "head_strap"
    core = VENDORED_VALVE_CAD / "core"
    magnets = VENDORED_VALVE_CAD / "magnets.json"
    if not (head_strap / "SOFT_GOODS__08.stl").exists() and full_dir is not None:
        head_strap = full_dir / "head_strap"
        core = full_dir / "core"
        if (full_dir.parent / "work" / "magnets.json").exists():
            magnets = full_dir.parent / "work" / "magnets.json"

    return dict(
        head_strap=head_strap,
        core=core,
        magnets_json=magnets,
        full_cad_dir=full_dir,
    )
