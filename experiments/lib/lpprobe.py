"""Shared helpers for driving `optccl solve` as a feasibility oracle.

The LP is asked "can you hit rate R?" rather than "what rate can you hit?",
because the rate `optccl` picks for itself comes from a cut bound that does not
model copy fan-out or reduce fan-in. That bound is correct for a pass-through
switch and conservative for a capable one, so every switch variant of a
topology is handed the same target and a sweep that never passes `-r` cannot
show a capability lowering latency even where the LP can reach it.

Driving `-r` from `cutmodel` instead compares each variant against its own
achievable rate.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
from shutil import which

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
GEN_TOPO = os.path.join(REPO_ROOT, "tools", "gen", "gen_topo.py")


def load_gen_topo():
    """Import gen_topo.py so topologies stay a single source of truth."""
    spec = importlib.util.spec_from_file_location("gen_topo", GEN_TOPO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def optccl_cmd():
    return ["optccl"] if which("optccl") else [sys.executable, "-m", "optccl.cli"]


def data_size_GB(config=None, default=100.0):
    """D: the bytes each GPU contributes, in GB."""
    try:
        from optccl.config import load_config
        return load_config(config).total_data_size / 1e6
    except Exception:
        return default


def time_steps_for(family, variant, n, override=None, default_T=4):
    """Depth the time-expanded LP needs before the cut bound is reachable.

    Only the switchless ring needs more than the default: data has to walk
    `ceil(n/2)` hops to reach the far side. With a switch present every GPU is
    two hops away, and the ring links are used for *near* peers, where a
    broadcast tree spends one hop per receiver -- so the bound is reachable at
    the default depth even at n=16, and raising T there only inflates the LP.
    """
    if override is not None:
        return override
    if family == "ring" and variant == "nosw":
        return max(default_T, math.ceil(n / 2))
    return default_T


def feasible(base_cmd, spec, collective, R, T, tmp, timeout=None):
    """(ok, detail). ok is True/False, or None when the solve itself failed."""
    try:
        p = subprocess.run(
            base_cmd + ["solve", collective, spec, "1", "-r", f"{R:.8f}",
                        "-T", str(T), "-o", tmp, "-q"],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout}s"
    if p.returncode == 0:
        return True, ""
    err = (p.stderr or p.stdout).strip()
    if "below the collective's achievable rate" in err:
        return False, ""
    return None, (err.splitlines()[-1] if err else "solve failed")


def bisect_rate(base_cmd, spec, collective, T, lo, hi, tmp, rtol=2e-3,
                timeout=None):
    """Smallest feasible R in [lo, hi]. Returns hi if nothing in range is."""
    for _ in range(40):
        if hi - lo <= rtol * hi:
            break
        mid = 0.5 * (lo + hi)
        ok, _ = feasible(base_cmd, spec, collective, mid, T, tmp, timeout)
        if ok is None:
            break
        if ok:
            hi = mid
        else:
            lo = mid
    return hi


def lp_latency(base_cmd, spec, collective, T, predicted, D, tmp, tol=0.01,
               timeout=None):
    """What the LP achieves, and how that relates to `predicted`.

    Two solves settle the common case: if `(1-tol)*predicted` is infeasible and
    `(1+tol)*predicted` is feasible, the bound is exact and no bisection is
    needed. Anything else is bisected.

    Returns (latency_s, verdict) with verdict in
    {"tight", "slack", "violated", "error"}.
    """
    R = predicted / D
    lo_ok, err = feasible(base_cmd, spec, collective, R * (1 - tol), T, tmp, timeout)
    if lo_ok is None:
        return None, "error:" + err
    hi_ok, err = feasible(base_cmd, spec, collective, R * (1 + tol), T, tmp, timeout)
    if hi_ok is None:
        return None, "error:" + err
    if not lo_ok and hi_ok:
        return predicted, "tight"
    verdict = "violated" if lo_ok else "slack"
    lo, hi = ((R * 0.2, R * (1 - tol)) if lo_ok else (R * (1 + tol), R * 5.0))
    return bisect_rate(base_cmd, spec, collective, T, lo, hi, tmp,
                       timeout=timeout) * D, verdict


# --- multi-collective workloads -------------------------------------------

# `optccl multi` reports infeasibility from the restricted master rather than
# from the single-collective rate check, so it needs its own marker.
_MULTI_INFEASIBLE = ("multi RMP infeasible", "below the collective's achievable rate")


def multi_feasible(base_cmd, workload, R, out, mode="joint", timeout=None):
    """(ok, detail) for one `optccl multi solve` at rate R."""
    try:
        p = subprocess.run(
            base_cmd + ["multi", "solve", workload, "--mode", mode,
                        "-R", f"{R:.8f}", "-o", out, "-q"],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout}s"
    if p.returncode == 0:
        return True, ""
    err = (p.stderr or p.stdout).strip()
    if any(marker in err for marker in _MULTI_INFEASIBLE):
        return False, ""
    return None, (err.splitlines()[-1] if err else "multi solve failed")


def multi_latency(base_cmd, workload, predicted, out, mode="joint", tol=0.01,
                  timeout=None):
    """What `optccl multi` achieves, against the cut model's prediction.

    `multi`'s R is already a schedule length for the workload's largest demand,
    so it is compared to the predicted latency directly rather than divided by
    D as the single-collective rate is. Same three verdicts as `lp_latency`.
    """
    lo_ok, err = multi_feasible(base_cmd, workload, predicted * (1 - tol), out,
                                mode, timeout)
    if lo_ok is None:
        return None, "error:" + err
    hi_ok, err = multi_feasible(base_cmd, workload, predicted * (1 + tol), out,
                                mode, timeout)
    if hi_ok is None:
        return None, "error:" + err
    if not lo_ok and hi_ok:
        return predicted, "tight"

    # Walk the bracket out geometrically until it actually straddles the
    # answer. A fixed multiple is not safe: where no cut model covers the
    # family the seed is only a guess, and if the truth lies outside the
    # bracket the bisection below converges silently onto its own endpoint.
    if lo_ok:                       # seed is slower than achievable: search down
        hi = predicted * (1 - tol)
        lo = hi / 2
        for _ in range(30):
            ok, _ = multi_feasible(base_cmd, workload, lo, out, mode, timeout)
            if ok is None or not ok:
                break
            hi, lo = lo, lo / 2
    else:                           # seed is faster than achievable: search up
        lo = predicted * (1 + tol)
        hi = lo * 2
        for _ in range(30):
            ok, _ = multi_feasible(base_cmd, workload, hi, out, mode, timeout)
            if ok is None or ok:
                break
            lo, hi = hi, hi * 2

    for _ in range(40):
        if hi - lo <= 2e-3 * hi:
            break
        mid = 0.5 * (lo + hi)
        ok, _ = multi_feasible(base_cmd, workload, mid, out, mode, timeout)
        if ok is None:
            break
        if ok:
            hi = mid
        else:
            lo = mid
    return hi, ("violated" if lo_ok else "slack")
