from __future__ import annotations

import types
from dataclasses import dataclass
import linecache
from pathlib import Path
from typing import Any

import numpy as np

from .nb_extract import find_code_cell, trim_cell_to_definitions


@dataclass(frozen=True)
class LoadedAlgorithm:
    globals: dict[str, Any]

    def get(self, name: str):
        return self.globals[name]


def _exec_with_filename(code: str, g: dict[str, Any], filename: str) -> None:
    """Exec `code` but keep a stable filename for tracebacks."""
    compiled = compile(code, filename, "exec")
    # Help Python render source lines in tracebacks for this virtual filename.
    linecache.cache[filename] = (
        len(code),
        None,
        [line + "\n" for line in code.splitlines()],
        filename,
    )
    exec(compiled, g, g)


def set_algorithm_seed(alg: LoadedAlgorithm, seed: int) -> None:
    """Reseed the QMC patch (and any other seeded components) for a replicate."""
    scramble_default = bool(alg.globals.get("_qmc_scramble_default", True))
    _patch_qmc_seed(alg.globals, seed=seed, qmc_scramble=scramble_default)


def _patch_qmc_seed(globals_dict: dict[str, Any], seed: int, qmc_scramble: bool = True) -> None:
    """Make SciPy QMC usage reproducible without changing notebook code."""
    qmc = globals_dict.get("qmc")
    if qmc is None:
        return

    # Keep patch state in the extracted notebook globals so we can reseed
    # without wrapping SciPy functions repeatedly (which would cause recursion).
    state: dict[str, Any] = globals_dict.setdefault("_qmc_patch_state", {})
    state["rng"] = np.random.default_rng(int(seed))

    if hasattr(qmc, "MultivariateNormalQMC"):
        if not state.get("mvn_patched", False):
            state["orig_mvn"] = qmc.MultivariateNormalQMC

            def mvn_seeded(*args, **kwargs):
                if kwargs.get("seed", None) is None:
                    rng = state["rng"]
                    kwargs["seed"] = int(rng.integers(0, 2**32 - 1, dtype=np.uint32))
                return state["orig_mvn"](*args, **kwargs)

            mvn_seeded.__copilot_patched__ = True  # type: ignore[attr-defined]
            qmc.MultivariateNormalQMC = mvn_seeded
            state["mvn_patched"] = True

    if hasattr(qmc, "Sobol"):
        if not state.get("sobol_patched", False):
            state["orig_sobol"] = qmc.Sobol

            def sobol_seeded(*args, **kwargs):
                # Default is configurable so we can compare deterministic QMC vs RQMC.
                if "scramble" not in kwargs:
                    kwargs["scramble"] = bool(state.get("qmc_scramble", True))
                if kwargs.get("seed", None) is None:
                    rng = state["rng"]
                    kwargs["seed"] = int(rng.integers(0, 2**32 - 1, dtype=np.uint32))
                return state["orig_sobol"](*args, **kwargs)

            sobol_seeded.__copilot_patched__ = True  # type: ignore[attr-defined]
            qmc.Sobol = sobol_seeded
            state["sobol_patched"] = True

    state["qmc_scramble"] = bool(qmc_scramble)


def load_mixgaussian_amis(notebook_path: str | Path, seed: int, qmc_scramble: bool = True) -> LoadedAlgorithm:
    """Load AMIS_MC/AMIS_QMC definitions from the MixGaussian notebook.

    Exposes functions: AMIS_MC, AMIS_QMC and their dependencies.
    """
    cell = find_code_cell(
        notebook_path,
        required_substrings=[
            "def proposal_QMCsamples",
            "def theta_optimizer_QMC",
            "def AMIS_QMC(h, integrand",
            "def AMIS_MC(h, integrand",
            "np.eye(d)",
        ],
        prefer_last=True,
    )

    code = trim_cell_to_definitions(cell.source, stop_after_seen_def="def AMIS_MC")
    # The MixGaussian notebook hard-codes a 2D ridge term as a length-4 vector.
    # For dim sweep we need the mathematically equivalent general form.
    # (This is a non-invasive experiment-time patch; we do NOT modify the notebook.)
    import re

    code = re.sub(
        r"np\.array\(\[\s*1e-4\s*,\s*0\s*,\s*0\s*,\s*1e-4\s*\]\)",
        "1e-4*np.eye(d).reshape(d**2,)",
        code,
    )

    g: dict[str, Any] = {"__name__": "_mixgaussian_amis"}
    _exec_with_filename(code, g, filename="<mixgaussian_amis_cell>")
    g["_qmc_scramble_default"] = bool(qmc_scramble)
    _patch_qmc_seed(g, seed=seed, qmc_scramble=bool(qmc_scramble))
    return LoadedAlgorithm(globals=g)


def load_toymodel_amis(notebook_path: str | Path, seed: int, qmc_scramble: bool = True) -> LoadedAlgorithm:
    """Load AMIS_MC/AMIS_QMC definitions for the paper's toy model setup.

    The extracted notebook cell defines proposal/weighting utilities and both
    AMIS entrypoints with proposal covariance fixed at
    Sigma = (d-1) I + 11^T.
    """

    cell = find_code_cell(
        notebook_path,
        required_substrings=[
            "def proposal_QMCsamples(theta, n_samples):",
            "def theta_optimizer_QMC(h, initial_theta, target, samplenum, timesteps):",
            "def AMIS_QMC(h, integrand, initial_theta, target, samplenum, timesteps):",
            "def AMIS_MC(h, integrand, initial_theta, target, samplenum, timesteps):",
            "target_thetas= [np.ones(d),np.zeros(d),-np.ones(d)]",
        ],
        prefer_last=True,
    )

    code = trim_cell_to_definitions(
        cell.source,
        stop_after_seen_def="def AMIS_MC(h, integrand, initial_theta, target, samplenum, timesteps):",
    )

    g: dict[str, Any] = {"__name__": "_toymodel_amis"}
    _exec_with_filename(code, g, filename="<toymodel_amis_cell>")

    g["_qmc_scramble_default"] = bool(qmc_scramble)
    _patch_qmc_seed(g, seed=seed, qmc_scramble=bool(qmc_scramble))
    return LoadedAlgorithm(globals=g)


def load_blr_amis_logtarget(notebook_path: str | Path, seed: int, qmc_scramble: bool = True) -> LoadedAlgorithm:
    """Load the logtarget-stable AMIS definitions from the BLR notebook.

    Exposes: AMIS_MC(h, initial_theta, logtarget, ...), AMIS_QMC(...)
    and dependencies (proposal generation, weights, etc).

    We intentionally stop before the notebook's logistic/data code.
    """

    cell = find_code_cell(
        notebook_path,
        required_substrings=[
            "def logstandard_weights",
            "def theta_optimizer_QMC(h, initial_theta, logtarget",
            "def AMIS_QMC(h, initial_theta, logtarget",
            "def AMIS_MC(h, initial_theta, logtarget",
        ],
        prefer_last=True,
    )

    code = trim_cell_to_definitions(cell.source, stop_before_substring="def logistic_function")

    g: dict[str, Any] = {"__name__": "_blr_amis"}
    _exec_with_filename(code, g, filename="<blr_amis_cell>")
    g["_qmc_scramble_default"] = bool(qmc_scramble)
    _patch_qmc_seed(g, seed=seed, qmc_scramble=bool(qmc_scramble))
    return LoadedAlgorithm(globals=g)
