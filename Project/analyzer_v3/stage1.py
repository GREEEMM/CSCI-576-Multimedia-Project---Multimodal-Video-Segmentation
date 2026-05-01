"""Stage 1 — call own TS pipeline (`signals.pipeline.compute_ts_candidates`)
and filter to `decision != drop`.

Self-contained: no cross-folder imports; caches its compute output at
`analyzer_v3/cache/ts_signals/<vid>.json`.
"""
from __future__ import annotations
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

from .config import Stage1Config
from .signals.pipeline import compute_ts_candidates

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    """A single TS-fused candidate forwarded to Stage 2."""
    start: float
    end: float
    duration: float
    fused: float                # L1 fused score
    margin: float               # L2 CLIP margin_mean
    prog: float                 # L2 CLIP prog_mean
    combined: float             # L2.5 score
    layer2_label: str           # keep | uncertain | drop
    decision: str               # ad | sub | drop  (TS's bucket label)
    contributions: dict         # per-signal contribution
    snapped: dict | None        # TS's edge-trim refinement

    def to_dict(self) -> dict:
        return asdict(self)


def load_ts_candidates(video_id: str, cfg: Stage1Config) -> list[Candidate]:
    """Invoke our own TS pipeline, return the filtered candidate list."""
    all_rows = compute_ts_candidates(video_id)
    keep = [r for r in all_rows if r.get("decision") in cfg.keep_decisions]
    logger.info(
        f"[stage1] {video_id}: {len(all_rows)} TS candidates → "
        f"{len(keep)} forwarded "
        f"(ad={sum(1 for r in keep if r['decision']=='ad')}, "
        f"sub={sum(1 for r in keep if r['decision']=='sub')}; "
        f"drop={sum(1 for r in all_rows if r['decision']=='drop')} skipped)"
    )
    return [
        Candidate(
            start=float(r["start"]),
            end=float(r["end"]),
            duration=float(r["duration"]),
            fused=float(r.get("fused", 0.0)),
            margin=float(r.get("margin", 0.0) or 0.0),
            prog=float(r.get("prog", 0.0) or 0.0),
            combined=float(r.get("combined", 0.0)),
            layer2_label=str(r.get("layer2_label", "uncertain")),
            decision=str(r.get("decision", "sub")),
            contributions=dict(r.get("contributions", {})),
            snapped=dict(r["snapped"]) if r.get("snapped") else None,
        )
        for r in keep
    ]


def write_candidates(out_path: str | Path, candidates: list[Candidate]) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        [c.to_dict() for c in candidates], indent=2, ensure_ascii=False))
