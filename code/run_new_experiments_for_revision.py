from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
import matplotlib.pyplot as plt

from revision_experiments.load_algorithms import (
    load_blr_amis_logtarget,
    load_mixgaussian_amis,
    set_algorithm_seed,
)
from revision_experiments.problems import (
    blr_integrand_predictive,
    blr_integrand_posterior_mean,
    make_blr_problem_pima,
    make_mixgaussian_problem,
)
from revision_experiments.stats_utils import l2_rmse, loglog_regression, rmse


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "Figures"
CACHE_DIR = ROOT / "revision_experiments" / "cache"
TABLE_DIR = ROOT / "revision_experiments" / "tables"


def _ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def _as_scalar(x: Any) -> float:
    """Convert algorithm return values to a Python float.

    Notebook code sometimes returns shape-(1,) arrays; NumPy 1.25+ warns on
    implicit array-to-scalar conversion.
    """
    arr = np.asarray(x)
    if arr.shape == ():
        return float(arr)
    return float(arr.reshape(-1)[0])


def _hash_config(obj: Any) -> str:
    s = _json_dumps(obj)
    # stable, short-ish hash
    import hashlib

    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _parse_csv_list(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


@dataclass(frozen=True)
class CurvePoint:
    samplenum: int
    mean_runtime_s: float
    rmse: float


@dataclass(frozen=True)
class CurveSummary:
    method: str
    points: list[CurvePoint]
    slope: float
    slope_se: float


def _run_replicates_scalar(
    *,
    run_once: Callable[[int], float],
    truth: float,
    J: int,
    base_seed: int,
) -> tuple[float, float, float]:
    estimates: list[float] = []
    runtimes: list[float] = []
    for j in range(J):
        seed = base_seed + 10007 * j
        t0 = perf_counter()
        est = float(run_once(seed))
        t1 = perf_counter()
        estimates.append(est)
        runtimes.append(t1 - t0)
    rt_sd = float(np.std(runtimes, ddof=1)) if J >= 2 else 0.0
    return rmse(np.array(estimates), np.array(truth)), float(np.mean(runtimes)), rt_sd


def _run_replicates_vector(
    *,
    run_once: Callable[[int], np.ndarray],
    truth: np.ndarray,
    J: int,
    base_seed: int,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    estimates: list[np.ndarray] = []
    runtimes: list[float] = []
    for j in range(J):
        seed = base_seed + 10007 * j
        t0 = perf_counter()
        est = np.asarray(run_once(seed)).reshape(-1)
        t1 = perf_counter()
        estimates.append(est)
        runtimes.append(t1 - t0)
    est_mat = np.stack(estimates, axis=0)
    err = l2_rmse(est_mat, truth.reshape(-1))
    sd = est_mat.std(axis=0, ddof=1) if J >= 2 else np.zeros(est_mat.shape[1], dtype=float)
    return err, est_mat.mean(axis=0), sd, float(np.mean(runtimes))


def run_mixgaussian_curve(
    *,
    d: int,
    method: str,
    samplenums: list[int],
    timesteps: int,
    J: int,
    base_seed: int,
    notebook_path: Path,
    qmc_scramble: bool,
) -> CurveSummary:
    prob = make_mixgaussian_problem(d)
    alg = load_mixgaussian_amis(notebook_path, seed=base_seed, qmc_scramble=qmc_scramble)
    alg.globals["d"] = d

    points: list[CurvePoint] = []

    print(f"[MixGaussian] d={d} method={method} T={timesteps} J={J}", flush=True)

    for samplenum in samplenums:
        print(f"  - samplenum={samplenum} ...", flush=True)
        def _run_once(seed: int) -> float:
            np.random.seed(seed)
            set_algorithm_seed(alg, seed)
            if method == "MC-MAMIS":
                return _as_scalar(
                    alg.get("AMIS_MC")(
                        h=prob.h,
                        integrand=prob.integrand,
                        initial_theta=prob.initial_theta,
                        target=prob.target_pdf,
                        samplenum=samplenum,
                        timesteps=timesteps,
                    )
                )
            if method == "RQMC-MAMIS":
                return _as_scalar(
                    alg.get("AMIS_QMC")(
                        h=prob.h,
                        integrand=prob.integrand,
                        initial_theta=prob.initial_theta,
                        target=prob.target_pdf,
                        samplenum=samplenum,
                        timesteps=timesteps,
                    )
                )
            raise ValueError(f"unknown method: {method}")

        err, rt_mean, _rt_sd = _run_replicates_scalar(
            run_once=_run_once,
            truth=float(prob.truth),
            J=J,
            base_seed=base_seed + samplenum,
        )
        print(f"    rmse={err:.6g} mean_rt={rt_mean:.4g}s", flush=True)
        points.append(CurvePoint(samplenum=samplenum, mean_runtime_s=rt_mean, rmse=err))

    reg = loglog_regression(
        x=np.array([p.mean_runtime_s for p in points]),
        y=np.array([p.rmse for p in points]),
    )

    return CurveSummary(method=method, points=points, slope=reg.slope, slope_se=reg.slope_se)


def plot_rmse_vs_runtime(curves: list[CurveSummary], title: str, out_path: Path) -> None:
    plt.figure(figsize=(7.0, 5.0))
    method_label = {"MC-MAMIS": "MAMIS-MC", "RQMC-MAMIS": "MAMIS-RQMC"}
    method_color = {"MC-MAMIS": "C0", "RQMC-MAMIS": "C1"}
    for curve in curves:
        x = np.array([p.mean_runtime_s for p in curve.points])
        y = np.array([p.rmse for p in curve.points])
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        color = method_color.get(curve.method, None)
        shown_name = method_label.get(curve.method, curve.method)
        plt.loglog(
            x,
            y,
            marker="o",
            linewidth=2,
            color=color,
            label=shown_name,
        )
    plt.xlabel("Mean wall-time (s)")
    plt.ylabel("RMSE")
    plt.title(title)
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_dimsweep(slopes: dict[str, list[tuple[int, float, float]]], out_path: Path) -> None:
    plt.figure(figsize=(7.0, 5.0))
    for method, triplets in slopes.items():
        d_list = np.array([t[0] for t in triplets])
        slope = np.array([t[1] for t in triplets])
        se = np.array([t[2] for t in triplets])
        plt.errorbar(d_list, slope, yerr=se, marker="o", linewidth=2, capsize=3, label=method)
    plt.xlabel("Dimension d")
    plt.ylabel("log(RMSE) vs log(runtime) slope")
    plt.title("Dim sweep: slope ± SE")
    plt.grid(True, ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _coerce_dimsweep_points(summary: dict[str, Any]) -> dict[str, dict[int, list[CurvePoint]]]:
    """Read DimSweepPoints from summary into typed CurvePoint lists.

    Expected schema (written by extraction helper or by this script):
    summary["DimSweepPoints"]["points"][method][str(d)] -> list of dicts with
    {samplenum, rmse, mean_runtime_s}.
    """
    raw = summary.get("DimSweepPoints", {})
    pts = raw.get("points", {}) if isinstance(raw, dict) else {}
    if not isinstance(pts, dict):
        return {}

    out: dict[str, dict[int, list[CurvePoint]]] = {}
    for method, by_d in pts.items():
        if not isinstance(method, str) or not isinstance(by_d, dict):
            continue
        for d_str, rows in by_d.items():
            try:
                d = int(d_str)
            except Exception:
                continue
            if not isinstance(rows, list):
                continue
            curve: list[CurvePoint] = []
            for r in rows:
                if not isinstance(r, dict):
                    continue
                try:
                    curve.append(
                        CurvePoint(
                            samplenum=int(r["samplenum"]),
                            mean_runtime_s=float(r["mean_runtime_s"]),
                            rmse=float(r["rmse"]),
                        )
                    )
                except Exception:
                    continue
            curve.sort(key=lambda p: int(p.samplenum))
            if curve:
                out.setdefault(method, {})[d] = curve
    return out


def _dimsweep_regression_from_points(method: str, points: list[CurvePoint]) -> tuple[float, float]:
    reg = loglog_regression(
        x=np.array([p.mean_runtime_s for p in points], dtype=float),
        y=np.array([p.rmse for p in points], dtype=float),
    )
    return float(reg.slope), float(reg.slope_se)


def _alpha_vs_nt_from_points(points: list[CurvePoint], drop_first: int = 0) -> tuple[float, float, int]:
    pts = sorted(points, key=lambda p: int(p.samplenum))
    if drop_first > 0:
        pts = pts[drop_first:]
    if len(pts) < 3:
        raise ValueError("need at least 3 points for log-log regression")
    reg = loglog_regression(
        x=np.array([p.samplenum for p in pts], dtype=float),
        y=np.array([p.rmse for p in pts], dtype=float),
    )
    return float(reg.slope), float(reg.slope_se), int(len(pts))


def _write_dimsweep_alpha_table(
    *,
    alpha_rows: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    lines = [
        "method,d,alpha_all,alpha_all_se,alpha_tail,alpha_tail_se,n_all,n_tail",
    ]
    for method, rows in alpha_rows.items():
        for r in sorted(rows, key=lambda x: int(x["d"])):
            lines.append(
                f"{method},{int(r['d'])},{float(r['alpha_all']):.10g},{float(r['alpha_all_se']):.10g},"
                f"{float(r['alpha_tail']):.10g},{float(r['alpha_tail_se']):.10g},{int(r['n_all'])},{int(r['n_tail'])}"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_pow2_list(spec: str) -> list[int]:
    """Parse a sample-size spec.

    Supported forms:
    - "128,256,512" (explicit integers)
    - "pow2:10-16" (inclusive exponent range)
    - "pow2:9,10,11" (explicit exponents)
    """
    s = str(spec).strip()
    if not s:
        raise ValueError("empty spec")

    if s.startswith("pow2:"):
        tail = s[len("pow2:") :].strip()
        if not tail:
            raise ValueError("pow2: spec is empty")
        if "-" in tail and "," not in tail:
            a, b = [t.strip() for t in tail.split("-", 1)]
            lo, hi = int(a), int(b)
            if lo > hi:
                lo, hi = hi, lo
            return [2**p for p in range(lo, hi + 1)]
        exps = [int(x.strip()) for x in tail.split(",") if x.strip()]
        return [2**p for p in exps]

    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _blr_truth_cache_path(cfg: dict[str, Any]) -> Path:
    return CACHE_DIR / f"blr_truth_{_hash_config(cfg)}.npz"


def compute_blr_truth(
    *,
    alg,
    prob,
    X_test: np.ndarray,
    timesteps: int,
    samplenum: int,
    seed: int,
    cache_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    cache_path = _blr_truth_cache_path(cache_cfg)
    if cache_path.exists():
        data = np.load(cache_path)
        return data["mean"], data["pred"]

    def _run_once(seed_local: int) -> tuple[np.ndarray, np.ndarray]:
        np.random.seed(seed_local)
        set_algorithm_seed(alg, seed_local)

        alg.globals["integrand"] = blr_integrand_posterior_mean
        mean_est = np.asarray(
            alg.get("AMIS_QMC")(
                h=prob.h,
                initial_theta=prob.initial_theta,
                logtarget=prob.logtarget,
                samplenum=samplenum,
                timesteps=timesteps,
            )
        ).reshape(-1)

        alg.globals["integrand"] = blr_integrand_predictive(X_test)
        pred_est = np.asarray(
            alg.get("AMIS_QMC")(
                h=prob.h,
                initial_theta=prob.initial_theta,
                logtarget=prob.logtarget,
                samplenum=samplenum,
                timesteps=timesteps,
            )
        ).reshape(-1)

        return mean_est, pred_est

    mean_truth, pred_truth = _run_once(seed)
    np.savez(cache_path, mean=mean_truth, pred=pred_truth)
    return mean_truth, pred_truth


def run_blr_and_plot(
    *,
    timesteps: int,
    samplenum: int,
    J: int,
    base_seed: int,
    notebook_path: Path,
    csv_path: Path,
    n_rows: int | None,
    truth_timesteps: int,
    truth_samplenum: int,
    qmc_scramble: bool,
) -> dict[str, Any]:
    print(
        f"[BLR] timesteps={timesteps} samplenum={samplenum} J={J} n_rows={n_rows} "
        f"truth(T={truth_timesteps}, N={truth_samplenum})",
        flush=True,
    )

    prob = make_blr_problem_pima(csv_path, n_rows=n_rows)
    alg = load_blr_amis_logtarget(notebook_path, seed=base_seed, qmc_scramble=qmc_scramble)
    alg.globals["d"] = prob.d

    # Pick a small, fixed test set (deterministic)
    n_test = min(20, prob.X.shape[0])
    X_test = prob.X[:n_test]

    truth_cfg = {
        "csv": str(csv_path),
        "n_rows": None if n_rows is None else int(n_rows),
        "n_test": int(n_test),
        "truth_timesteps": int(truth_timesteps),
        "truth_samplenum": int(truth_samplenum),
    }
    mean_truth, pred_truth = compute_blr_truth(
        alg=alg,
        prob=prob,
        X_test=X_test,
        timesteps=truth_timesteps,
        samplenum=truth_samplenum,
        seed=base_seed + 99991,
        cache_cfg=truth_cfg,
    )

    results: dict[str, Any] = {
        "truth_cfg": truth_cfg,
        "truth": {"posterior_mean": mean_truth.tolist(), "predictive": pred_truth.tolist()},
        "methods": {},
    }

    for method in ["MC-MAMIS", "RQMC-MAMIS"]:
        print(f"  - {method}: posterior_mean", flush=True)
        def _mean_once(seed: int) -> np.ndarray:
            np.random.seed(seed)
            set_algorithm_seed(alg, seed)
            alg.globals["integrand"] = blr_integrand_posterior_mean
            if method == "MC-MAMIS":
                return np.asarray(
                    alg.get("AMIS_MC")(
                        h=prob.h,
                        initial_theta=prob.initial_theta,
                        logtarget=prob.logtarget,
                        samplenum=samplenum,
                        timesteps=timesteps,
                    )
                ).reshape(-1)
            return np.asarray(
                alg.get("AMIS_QMC")(
                    h=prob.h,
                    initial_theta=prob.initial_theta,
                    logtarget=prob.logtarget,
                    samplenum=samplenum,
                    timesteps=timesteps,
                )
            ).reshape(-1)

        mean_err, mean_avg, mean_sd, mean_rt = _run_replicates_vector(
            run_once=_mean_once,
            truth=mean_truth,
            J=J,
            base_seed=base_seed + 1234,
        )

        print(f"    l2_rmse={float(mean_err):.6g} mean_rt={mean_rt:.4g}s", flush=True)

        print(f"  - {method}: predictive", flush=True)
        def _pred_once(seed: int) -> np.ndarray:
            np.random.seed(seed)
            set_algorithm_seed(alg, seed)
            alg.globals["integrand"] = blr_integrand_predictive(X_test)
            if method == "MC-MAMIS":
                return np.asarray(
                    alg.get("AMIS_MC")(
                        h=prob.h,
                        initial_theta=prob.initial_theta,
                        logtarget=prob.logtarget,
                        samplenum=samplenum,
                        timesteps=timesteps,
                    )
                ).reshape(-1)
            return np.asarray(
                alg.get("AMIS_QMC")(
                    h=prob.h,
                    initial_theta=prob.initial_theta,
                    logtarget=prob.logtarget,
                    samplenum=samplenum,
                    timesteps=timesteps,
                )
            ).reshape(-1)

        pred_err, pred_avg, pred_sd, pred_rt = _run_replicates_vector(
            run_once=_pred_once,
            truth=pred_truth,
            J=J,
            base_seed=base_seed + 5678,
        )

        print(f"    l2_rmse={float(pred_err):.6g} mean_rt={pred_rt:.4g}s", flush=True)

        results["methods"][method] = {
            "posterior_mean": {
                "l2_rmse": float(mean_err),
                "mean": mean_avg.tolist(),
                "sd": mean_sd.tolist(),
                "mean_runtime_s": float(mean_rt),
            },
            "predictive": {
                "l2_rmse": float(pred_err),
                "mean": pred_avg.tolist(),
                "sd": pred_sd.tolist(),
                "mean_runtime_s": float(pred_rt),
            },
        }

    plot_blr_results(results)

    return results


def plot_blr_results(results: dict[str, Any]) -> None:
    mean_truth = np.asarray(results["truth"]["posterior_mean"], dtype=float).reshape(-1)
    pred_truth = np.asarray(results["truth"]["predictive"], dtype=float).reshape(-1)
    n_test = int(results.get("truth_cfg", {}).get("n_test", pred_truth.size))

    # Use a shaded ±1sd band for readability when variability is tiny.
    band_alpha = 0.25
    marker_kws = {"marker": "o", "linestyle": "None", "markersize": 5, "mfc": "white", "mew": 1.4}

    def _autosym_ylim(*arrays: np.ndarray) -> tuple[float, float]:
        vals = np.concatenate([np.asarray(a, dtype=float).reshape(-1) for a in arrays])
        max_abs = float(np.max(np.abs(vals))) if vals.size else 1.0
        if max_abs <= 0:
            max_abs = 1.0
        pad = 1.15 * max_abs
        return -pad, pad

    def _write_truth_tables() -> None:
        # Posterior mean truth table
        pm_path = TABLE_DIR / "BLR_truth_posterior_mean.csv"
        pm_lines = ["coefficient_index,truth_posterior_mean"]
        pm_lines += [f"{i},{v:.16g}" for i, v in enumerate(mean_truth.tolist())]
        pm_path.write_text("\n".join(pm_lines) + "\n", encoding="utf-8")

        # Predictive truth table (first n_test points)
        pr_path = TABLE_DIR / "BLR_truth_predictive.csv"
        pr_lines = ["test_point_index,truth_predictive_p"]
        pr_lines += [f"{i},{v:.16g}" for i, v in enumerate(pred_truth[:n_test].tolist())]
        pr_path.write_text("\n".join(pr_lines) + "\n", encoding="utf-8")

    _write_truth_tables()

    # Residual-only: posterior mean (Method − Truth)
    idx = np.arange(mean_truth.size)
    fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.8))
    residuals = []
    residual_bands = []
    for method, color, legend_label in [
        ("MC-MAMIS", "C0", "MAMIS-MC"),
        ("RQMC-MAMIS", "C3", "MAMIS-RQMC"),
    ]:
        m = np.asarray(results["methods"][method]["posterior_mean"]["mean"], dtype=float).reshape(-1)
        sd = np.asarray(results["methods"][method]["posterior_mean"]["sd"], dtype=float).reshape(-1)
        r = m - mean_truth
        residuals.append(r)
        residual_bands.append(sd)
        ax.fill_between(idx, r - sd, r + sd, color=color, alpha=band_alpha, linewidth=0, zorder=2)
        ax.plot(idx, r, color=color, mec=color, label=legend_label, zorder=3, **marker_kws)
    ax.axhline(0.0, color="black", linewidth=1, zorder=1)
    ax.set_xlabel("Coefficient index")
    ax.set_ylabel("Posterior mean residual (Method − Truth)")
    ax.set_title("BLR posterior mean residual (Pima)")
    ax.grid(True, ls=":")
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = {label: handle for handle, label in zip(handles, labels)}
    ax.legend(
        [handle_by_label["MAMIS-RQMC"], handle_by_label["MAMIS-MC"]],
        ["MAMIS-RQMC", "MAMIS-MC"],
    )
    ax.set_ylim(_autosym_ylim(*residuals, *residual_bands))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "BLR_posterior_mean.png", dpi=200)
    plt.close(fig)

    # Residual-only: predictive probabilities (Method − Truth)
    jdx = np.arange(n_test)
    truth_line = pred_truth[:n_test]
    fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.8))
    residuals = []
    residual_bands = []
    for method, color, legend_label in [
        ("MC-MAMIS", "C0", "MAMIS-MC"),
        ("RQMC-MAMIS", "C3", "MAMIS-RQMC"),
    ]:
        m = np.asarray(results["methods"][method]["predictive"]["mean"], dtype=float).reshape(-1)[:n_test]
        sd = np.asarray(results["methods"][method]["predictive"]["sd"], dtype=float).reshape(-1)[:n_test]
        r = m - truth_line
        residuals.append(r)
        residual_bands.append(sd)
        ax.fill_between(jdx, r - sd, r + sd, color=color, alpha=band_alpha, linewidth=0, zorder=2)
        ax.plot(jdx, r, color=color, mec=color, label=legend_label, zorder=3, **marker_kws)
    ax.axhline(0.0, color="black", linewidth=1, zorder=1)
    ax.set_xlabel("Test point index")
    ax.set_ylabel("Predictive residual (Method − Truth)")
    ax.set_title("BLR predictive residual (Pima)")
    ax.set_xticks(np.arange(0, n_test, 3, dtype=int))
    ax.grid(True, ls=":")
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = {label: handle for handle, label in zip(handles, labels)}
    ax.legend(
        [handle_by_label["MAMIS-RQMC"], handle_by_label["MAMIS-MC"]],
        ["MAMIS-RQMC", "MAMIS-MC"],
    )
    ax.set_ylim(_autosym_ylim(*residuals, *residual_bands))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "BLR_predictive.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "paper"], default="quick")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--mix-d", type=int, default=20)
    parser.add_argument("--dims", type=str, default="5,10,20,50")
    parser.add_argument("--methods", type=str, default="MC-MAMIS,RQMC-MAMIS")
    parser.add_argument(
        "--stages",
        type=str,
        default="mix,dimsweep,blr",
        help="Comma-separated: mix,dimsweep,blr",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing results_summary.json if run_id matches")

    # Exact-control overrides (for matching main.tex settings)
    parser.add_argument("--mix-J", type=int, default=None)
    parser.add_argument("--mix-timesteps", type=int, default=None)
    parser.add_argument("--mix-samplenums", type=str, default=None)

    parser.add_argument("--blr-J", type=int, default=None)
    parser.add_argument("--blr-timesteps", type=int, default=None)
    parser.add_argument("--blr-samplenum", type=int, default=None)
    parser.add_argument("--blr-n-rows", type=int, default=None)
    parser.add_argument("--blr-truth-timesteps", type=int, default=None)
    parser.add_argument("--blr-truth-samplenum", type=int, default=None)
    parser.add_argument(
        "--qmc-scramble",
        choices=["true", "false"],
        default="true",
        help="Use scrambled Sobol (RQMC). Set false to test deterministic QMC-style rates.",
    )
    parser.add_argument(
        "--alpha-drop-first",
        type=int,
        default=2,
        help="For alpha~N regression in dim sweep, drop this many smallest-N points for tail fit",
    )
    args = parser.parse_args()

    # Ensure prints are flushed even if stdout is buffered by tooling.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    _ensure_dirs()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    dims = [int(x) for x in args.dims.split(",") if x.strip()]
    stages = set(_parse_csv_list(args.stages))
    qmc_scramble = str(args.qmc_scramble).lower() == "true"

    if args.mode == "quick":
        mix_J = 5
        mix_timesteps = 10
        mix_samplenums = [2**p for p in [7, 8, 9]]

        blr_J = 5
        blr_timesteps = 20
        blr_samplenum = 2**8
        blr_truth_timesteps = 30
        blr_truth_samplenum = 2**10
        blr_n_rows = None
    else:
        # Paper defaults chosen to match the manuscript's reported settings more closely.
        mix_J = 50
        mix_timesteps = 64
        mix_samplenums = [2**p for p in range(10, 16 + 1)]

        blr_J = 50
        blr_timesteps = 64
        blr_samplenum = 2**12
        # Truth can be expensive; expose it as overridable knobs.
        blr_truth_timesteps = 64
        blr_truth_samplenum = 2**14
        blr_n_rows = 30

    # Apply user overrides
    if args.mix_J is not None:
        mix_J = int(args.mix_J)
    if args.mix_timesteps is not None:
        mix_timesteps = int(args.mix_timesteps)
    if args.mix_samplenums is not None:
        mix_samplenums = _parse_pow2_list(args.mix_samplenums)

    if args.blr_J is not None:
        blr_J = int(args.blr_J)
    if args.blr_timesteps is not None:
        blr_timesteps = int(args.blr_timesteps)
    if args.blr_samplenum is not None:
        blr_samplenum = int(args.blr_samplenum)
    if args.blr_n_rows is not None:
        blr_n_rows = int(args.blr_n_rows)
    if args.blr_truth_timesteps is not None:
        blr_truth_timesteps = int(args.blr_truth_timesteps)
    if args.blr_truth_samplenum is not None:
        blr_truth_samplenum = int(args.blr_truth_samplenum)

    summary: dict[str, Any] = {
        "mode": args.mode,
        "seed": int(args.seed),
        "mix": {
            "samplenums": mix_samplenums,
            "timesteps": mix_timesteps,
            "J": mix_J,
            "d_fixed": int(args.mix_d),
        },
        "blr": {
            "J": blr_J,
            "timesteps": blr_timesteps,
            "samplenum": blr_samplenum,
            "n_rows": None if blr_n_rows is None else int(blr_n_rows),
            "truth_timesteps": blr_truth_timesteps,
            "truth_samplenum": blr_truth_samplenum,
        },
        "methods": methods,
        "dims": dims,
        "qmc": {
            "scramble": bool(qmc_scramble),
        },
    }

    run_id = _hash_config(summary)
    summary["run_id"] = run_id

    summary_path = ROOT / "results_summary.json"
    if args.resume and summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        if isinstance(existing, dict) and existing.get("run_id") == run_id:
            summary = existing
            print(f"[Resume] run_id={run_id}", flush=True)

    mix_nb = ROOT / "AMIS_forMixGaussian" / "AMIS_forMixGaussian.ipynb"
    blr_nb = ROOT / "AMIS_forBLR" / "AMIS_forBLR.ipynb"
    blr_csv = ROOT / "AMIS_forBLR" / "data" / "BayesLogisticRegression" / "logistic_pima.csv"

    def _checkpoint() -> None:
        summary_path.write_text(_json_dumps(summary), encoding="utf-8")

    # A) RMSE vs runtime (fixed dimension)
    if "mix" in stages:
        curves_by_method: dict[str, Any] = {
            c.get("method"): c for c in summary.get("RMSE_vs_Runtime", {}).get("curves", []) if isinstance(c, dict)
        }
        curves: list[CurveSummary] = []
        for method in methods:
            if method in curves_by_method:
                continue
            c = run_mixgaussian_curve(
                d=int(args.mix_d),
                method=method,
                samplenums=mix_samplenums,
                timesteps=mix_timesteps,
                J=mix_J,
                base_seed=args.seed + 1000,
                notebook_path=mix_nb,
                qmc_scramble=qmc_scramble,
            )
            curves_by_method[method] = {
                "method": c.method,
                "slope": c.slope,
                "slope_se": c.slope_se,
                "points": [asdict(p) for p in c.points],
            }
            summary["RMSE_vs_Runtime"] = {"curves": list(curves_by_method.values())}
            _checkpoint()

        # Plot from stored curves (ensures resume works)
        for method in methods:
            cd = curves_by_method.get(method)
            if not cd:
                continue
            pts = [CurvePoint(**p) for p in cd["points"]]
            curves.append(CurveSummary(method=cd["method"], points=pts, slope=cd["slope"], slope_se=cd["slope_se"]))

        plot_rmse_vs_runtime(
            curves,
            title=f"MixGaussian d={int(args.mix_d)}: RMSE vs runtime",
            out_path=FIG_DIR / "RMSE_vs_Runtime.png",
        )

    # B) Dim sweep: slope ± SE vs dimension
    if "dimsweep" in stages:
        dim_data: dict[str, list[dict[str, Any]]] = {
            m: list(summary.get("DimSweep", {}).get(m, [])) for m in methods
        }

        # Prefer re-plotting from stored point series when available.
        # This makes `--resume --stages dimsweep` fast and independent of terminal logs.
        dim_points = _coerce_dimsweep_points(summary)
        summary.setdefault("DimSweepPoints", {})
        if isinstance(summary["DimSweepPoints"], dict):
            summary["DimSweepPoints"].setdefault("source", "computed")
            summary["DimSweepPoints"].setdefault(
                "meta",
                {
                    "run_id": summary.get("run_id"),
                    "T": int(mix_timesteps),
                    "J": int(mix_J),
                    "seed": int(args.seed),
                    "mode": str(args.mode),
                },
            )
            summary["DimSweepPoints"].setdefault("points", {})

        have: set[tuple[str, int]] = set()
        for m in methods:
            for row in dim_data.get(m, []):
                if isinstance(row, dict) and "d" in row:
                    have.add((m, int(row["d"])))

        slopes: dict[str, list[tuple[int, float, float]]] = {m: [] for m in methods}
        for d in dims:
            for method in methods:
                if (method, int(d)) in have:
                    continue

                # If we already have stored points for this (method, d), compute slope from them.
                pts = dim_points.get(method, {}).get(int(d))
                if pts is not None and len(pts) >= 3:
                    slope, slope_se = _dimsweep_regression_from_points(method, pts)
                    dim_data.setdefault(method, []).append(
                        {"d": int(d), "slope": float(slope), "slope_se": float(slope_se)}
                    )
                    have.add((method, int(d)))
                    continue

                # Otherwise, compute fresh and persist both slope and points.
                c = run_mixgaussian_curve(
                    d=d,
                    method=method,
                    samplenums=mix_samplenums,
                    timesteps=mix_timesteps,
                    J=mix_J,
                    base_seed=args.seed + 2000 + 10 * d,
                    notebook_path=mix_nb,
                    qmc_scramble=qmc_scramble,
                )
                dim_data.setdefault(method, []).append(
                    {"d": int(d), "slope": float(c.slope), "slope_se": float(c.slope_se)}
                )

                if isinstance(summary.get("DimSweepPoints"), dict):
                    sp = summary["DimSweepPoints"].setdefault("points", {})
                    if isinstance(sp, dict):
                        sp.setdefault(method, {})
                        if isinstance(sp.get(method), dict):
                            sp[method][str(int(d))] = [asdict(p) for p in c.points]

                summary["DimSweep"] = dim_data
                _checkpoint()
                have.add((method, int(d)))

        for method in methods:
            rows = sorted(dim_data.get(method, []), key=lambda r: int(r["d"]))
            dim_data[method] = rows
            slopes[method] = [(int(r["d"]), float(r["slope"]), float(r["slope_se"])) for r in rows]

        summary["DimSweep"] = dim_data
        _checkpoint()
        plot_dimsweep(slopes, out_path=FIG_DIR / "DimSweep.png")

        # Also report alpha in RMSE = O(N_tilde^alpha), with N_tilde proportional to samplenum.
        dim_points_after = _coerce_dimsweep_points(summary)
        alpha_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
        for method in methods:
            for d in dims:
                pts = dim_points_after.get(method, {}).get(int(d))
                if pts is None or len(pts) < 3:
                    continue
                alpha_all, alpha_all_se, n_all = _alpha_vs_nt_from_points(pts, drop_first=0)
                try:
                    alpha_tail, alpha_tail_se, n_tail = _alpha_vs_nt_from_points(
                        pts, drop_first=max(0, int(args.alpha_drop_first))
                    )
                except ValueError:
                    alpha_tail, alpha_tail_se, n_tail = alpha_all, alpha_all_se, n_all
                alpha_rows[method].append(
                    {
                        "d": int(d),
                        "alpha_all": float(alpha_all),
                        "alpha_all_se": float(alpha_all_se),
                        "alpha_tail": float(alpha_tail),
                        "alpha_tail_se": float(alpha_tail_se),
                        "n_all": int(n_all),
                        "n_tail": int(n_tail),
                    }
                )

        alpha_payload = {
            "meta": {
                "drop_first": int(max(0, int(args.alpha_drop_first))),
                "x": "samplenum",
                "model": "log(RMSE) = alpha*log(samplenum) + c",
            },
            "rows": alpha_rows,
        }
        summary["DimSweepAlphaByNT"] = alpha_payload
        _checkpoint()
        _write_dimsweep_alpha_table(
            alpha_rows=alpha_rows,
            out_path=TABLE_DIR / "DimSweep_alpha_vs_Ntilde.csv",
        )

    # C) BLR new metrics and figures
    if "blr" in stages:
        if "BLR" not in summary:
            blr_results = run_blr_and_plot(
                timesteps=blr_timesteps,
                samplenum=blr_samplenum,
                J=blr_J,
                base_seed=args.seed + 3000,
                notebook_path=blr_nb,
                csv_path=blr_csv,
                n_rows=blr_n_rows,
                truth_timesteps=blr_truth_timesteps,
                truth_samplenum=blr_truth_samplenum,
                qmc_scramble=qmc_scramble,
            )
            summary["BLR"] = blr_results
            _checkpoint()
        else:
            # Allow regenerating figures after style changes without rerunning expensive sampling.
            print("[BLR] Re-plotting from stored summary", flush=True)
            plot_blr_results(summary["BLR"])
            _checkpoint()

    _checkpoint()

    print("Wrote:", flush=True)
    if "mix" in stages:
        print(f"- {FIG_DIR / 'RMSE_vs_Runtime.png'}", flush=True)
    if "dimsweep" in stages:
        print(f"- {FIG_DIR / 'DimSweep.png'}", flush=True)
        print(f"- {TABLE_DIR / 'DimSweep_alpha_vs_Ntilde.csv'}", flush=True)
    if "blr" in stages:
        print(f"- {FIG_DIR / 'BLR_posterior_mean.png'}", flush=True)
        print(f"- {FIG_DIR / 'BLR_predictive.png'}", flush=True)
    print(f"- {ROOT / 'results_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
