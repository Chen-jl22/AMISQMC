from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Point:
    d: int
    method: str
    samplenum: int
    rmse: float
    mean_runtime_s: float


_SECTION_RE = re.compile(r"^\[MixGaussian\]\s+d=(?P<d>\d+)\s+method=(?P<method>\S+)\s+T=(?P<T>\d+)\s+J=(?P<J>\d+)\s*$")
_SAMPLENUM_RE = re.compile(r"^\s*-\s*samplenum=(?P<samplenum>\d+)\s*\.\.\.\s*$")
_METRICS_RE = re.compile(
    r"^\s*rmse=(?P<rmse>[0-9eE+\-\.]+)\s+mean_rt=(?P<rt>[0-9eE+\-\.]+)s\s*$"
)
_RUNID_RE = re.compile(r"^\[Resume\]\s+run_id=(?P<run_id>[0-9a-fA-F]+)\s*$")


def _safe_float(s: str) -> float:
    # Accept plain float and scientific notation
    return float(s)


def parse_dimsweep_log(text: str) -> Tuple[Optional[str], List[Point], Dict[str, Any]]:
    run_id: Optional[str] = None
    points: List[Point] = []

    current_d: Optional[int] = None
    current_method: Optional[str] = None
    current_T: Optional[int] = None
    current_J: Optional[int] = None
    pending_samplenum: Optional[int] = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")

        m_run = _RUNID_RE.match(line)
        if m_run:
            run_id = m_run.group("run_id")
            continue

        m_sec = _SECTION_RE.match(line)
        if m_sec:
            current_d = int(m_sec.group("d"))
            current_method = m_sec.group("method")
            current_T = int(m_sec.group("T"))
            current_J = int(m_sec.group("J"))
            pending_samplenum = None
            continue

        m_n = _SAMPLENUM_RE.match(line)
        if m_n:
            pending_samplenum = int(m_n.group("samplenum"))
            continue

        m_met = _METRICS_RE.match(line)
        if m_met and pending_samplenum is not None and current_d is not None and current_method is not None:
            rmse = _safe_float(m_met.group("rmse"))
            rt = _safe_float(m_met.group("rt"))
            points.append(
                Point(
                    d=current_d,
                    method=current_method,
                    samplenum=pending_samplenum,
                    rmse=rmse,
                    mean_runtime_s=rt,
                )
            )
            pending_samplenum = None
            continue

    meta: Dict[str, Any] = {
        "run_id": run_id,
        "T": current_T,
        "J": current_J,
        "n_points": len(points),
        "methods": sorted({p.method for p in points}),
        "dims": sorted({p.d for p in points}),
        "samplenums": sorted({p.samplenum for p in points}),
    }
    return run_id, points, meta


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw",
        type=str,
        required=True,
        help="Path to the raw terminal log text file",
    )
    ap.add_argument(
        "--outdir",
        type=str,
        default=str(Path("revision_experiments") / "extracted_terminal_data"),
        help="Output directory for CSV/JSON artifacts",
    )
    ap.add_argument(
        "--summary",
        type=str,
        default="results_summary.json",
        help="Path to results_summary.json to update (adds DimSweepPoints)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Seed to store in extracted JSON meta",
    )
    ap.add_argument(
        "--mode",
        type=str,
        default="paper",
        help="Mode string to store in extracted JSON meta",
    )
    args = ap.parse_args()

    raw_path = Path(args.raw)
    text = raw_path.read_text(encoding="utf-8", errors="replace")

    run_id, points, meta = parse_dimsweep_log(text)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rid = run_id or "unknown"
    stem = f"dimsweep_{args.mode}_seed{args.seed}_runid-{rid}_points"

    # Write CSV
    csv_path = outdir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["d", "method", "samplenum", "rmse", "mean_runtime_s"])
        for p in points:
            w.writerow([p.d, p.method, p.samplenum, f"{p.rmse:.16g}", f"{p.mean_runtime_s:.16g}"])

    # Write JSON
    json_path = outdir / f"{stem}.json"
    payload = {
        "meta": {
            **meta,
            "seed": args.seed,
            "mode": args.mode,
            "raw_file": str(raw_path).replace("\\", "/"),
        },
        "points": [asdict(p) for p in points],
    }
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # Update summary
    summary_path = Path(args.summary)
    summary = _load_json(summary_path)

    # Only add/replace DimSweepPoints if run_id matches or summary has same run_id.
    summary_run_id = None
    if isinstance(summary, dict):
        summary_run_id = summary.get("run_id")

    can_write = (summary_run_id is None) or (run_id is None) or (summary_run_id == run_id)
    if not can_write:
        raise SystemExit(
            f"Refusing to update {summary_path}: run_id mismatch (summary={summary_run_id}, log={run_id})."
        )

    # Structure: DimSweepPoints[method][d] = list of {samplenum, rmse, mean_runtime_s}
    dim_sweep_points: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for p in points:
        dim_sweep_points.setdefault(p.method, {}).setdefault(str(p.d), []).append(
            {
                "samplenum": p.samplenum,
                "rmse": p.rmse,
                "mean_runtime_s": p.mean_runtime_s,
            }
        )
    # Sort each curve by samplenum
    for method, by_d in dim_sweep_points.items():
        for d_str, curve in by_d.items():
            curve.sort(key=lambda r: int(r["samplenum"]))

    if isinstance(summary, dict):
        summary.setdefault("artifacts", {})
        summary["artifacts"].setdefault("extracted_terminal_data", {})
        summary["artifacts"]["extracted_terminal_data"]["dimsweep_points_csv"] = str(csv_path).replace(
            "\\", "/"
        )
        summary["artifacts"]["extracted_terminal_data"]["dimsweep_points_json"] = str(json_path).replace(
            "\\", "/"
        )
        summary["DimSweepPoints"] = {
            "source": "terminal_log",
            "meta": payload["meta"],
            "points": dim_sweep_points,
        }

    _atomic_write_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(f"Parsed points: {len(points)}")
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote JSON: {json_path}")
    print(f"Updated: {summary_path}")


if __name__ == "__main__":
    main()
