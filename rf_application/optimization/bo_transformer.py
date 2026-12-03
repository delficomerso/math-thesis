"""Multi-objective Bayesian optimization of a stacked transformer (IHP SG13G2).

Same loop as bo_inductor.py, applied to the stacked transformer: primary winding on
TopMetal2 (crossings on TopMetal1, TopVia2), secondary winding on Metal5 (crossings on
Metal4, Via4), both with the same d_out, width and spacing, stacked over the same
footprint. No ground shield. Each winding has one gap port between its two terminals
(Pd on TopMetal2, Sd on Metal5), so the 2x2 impedance matrix of the two ports is
already the differential matrix Zd and no reference conductor is needed.

    objectives (maximize):  G_max(f_t)  maximum available gain (power transfer efficiency)
                            L1(f_t)     apparent inductance of the primary at f_t (nH)
    constraints:            f_r >= F_SR_MIN   self-resonance (lowest of the two windings)
                            k(f_t) >= K_MIN   coupling coefficient
    design variables:       d_out, width, spacing (continuous), N1, N2 (turns, discrete)

Methodology, step by step (same as bo_inductor.py).

    1. Problem      two objectives f(x) = (G_max(f_t), L1(f_t)) to maximize and two black-box
                    constraints, f_r >= F_SR_MIN and k(f_t) >= K_MIN, all observed in the
                    same simulation.
    2. Surrogate    one independent GP per output (G_max, L1, f_r, k), hyperparameters by
                    marginal likelihood, homoscedastic noise.
    3. Acquisition  qLogNEHVI with both constraints as smooth feasibility weights,
                    fixed reference point.
    4. Optimization multi-start gradient optimization of the acquisition, with the pairs
                    (N1, N2) enumerated.
    5. Policy       sequential, q = 1.
    6. Init / stop  Sobol initial design, stop by budget (evaluations or hours).
    7. Output       Pareto front of the observed feasible points.

Each evaluation: build the geometry -> mesh with gsim -> run Palace (cloud or local)
-> S-parameters (2x2) -> Zd (2x2) -> (G_max, L1, k, f_r).

The full Zd(f) of every evaluation is saved in sim_XXX/zd.npz and the metrics in
evals.csv are recomputed from it every time the script starts. Changing F_T or K_MIN
(for instance after the initial sweep) therefore needs no new simulation.

Usage:
    python bo_transformer.py --init-only    # only the initial design (the sweep), then stop
    python plot_results.py transformer      # sweep table to choose F_T and K_MIN
    python bo_transformer.py                # full run: continues after the initial design
    python bo_transformer.py --mesh-only    # build and mesh the first point, no simulation
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

RUNNER = "local"            # "local" (sim.run_local) or "cloud" (sim.run, paid)
PALACE_EXECUTABLE = None    # path to the Palace binary for RUNNER = "local";
                            # None: PALACE_EXECUTABLE env var, ./bin/palace or palace on PATH
RESULTS_DIR = Path("results_transformer")

# Design space: d_out, width, spacing in um (shared by both windings); N1, N2 in N_VALUES.
# Same box as the inductor. Lower bounds of width and spacing from the IHP DRC.
BOUNDS = {"d_out": (40.0, 200.0), "width": (3.0, 15.0), "spacing": (2.1, 10.0)}
N_VALUES = (1, 2, 3)
PAIRS = list(itertools.product(N_VALUES, N_VALUES))   # (N1, N2), 9 pairs
D_IN_MIN = 20.0             # inner diameter of both windings: d_out - 2 max(N1, N2)(w + s) >= D_IN_MIN

# Drawability: validity rule of the original implementation of the stacked transformer
# geometry, which the gdsfactory component does not include. Each winding is checked as a
# symmetric inductor with its own number of turns and its own via landing e:
#     c1: h/2 + e <= d2 tan(pi/sides),  d2 = d_out/2 - (N-1)(s + w)
#     c2: h/2     <= d1 tan(pi/sides),  d1 = d_out/2 - (N-1) s - N w
# with h = w + s + (sqrt(2) - 1)(2 s + w). e is 3.86 um for TopVia2 (primary) and 1.0 um
# for Via4 (secondary). The original rule also asks q/2 <= (d_out/2) tan(pi/sides) with
# q = 2 w + s (room for the terminals), which c2 already implies. All conditions are
# linear in (d_out, w, s) for a fixed (N1, N2).

SIDES = 8
GRID = 0.01                 # geometric parameters are rounded to this grid (um), see snap()

# Vias of each winding (name in ihp.cells.VIA_RULES, drawing layer)
VIA_PRIMARY = ("TopVia2", "TopVia2drawing")
VIA_SECONDARY = ("Via4", "Via4drawing")

# Frequencies. F_T and K_MIN are chosen after the initial sweep (the table is printed by
# `python plot_results.py transformer`); the metrics are recomputed from the saved Zd
# when they change.

F_T = 28e9                  # working frequency: G_max, L1 and k are evaluated here (Hz)
F_SR_MIN = 2 * F_T          # constraint: self-resonance f_r >= 2 f_t (Hz)
K_MIN = 0.5                 # constraint: coupling k(f_t) >= K_MIN
FMIN, FMAX, NUM_POINTS = 1e9, 100e9, 100

PORT_INSET = 1.0            # gap port sheets placed this far inside the terminal leads (um)
REFINED_MESH_SIZE = 3.0

MESH_TIMEOUT = 15 * 60      # from start of the evaluation until the mesh is written (s)
EVAL_TIMEOUT = 120 * 60     # whole evaluation (mesh + cloud queue + Palace) (s)

# Optimization budget
N_INIT = 18                 # initial Sobol points: two per (N1, N2) pair
MAX_EVALS = 80              # total evaluations (initial + BO)
MAX_HOURS = 12.0            # stop after this wall-clock time
# Fixed reference point for the hypervolume, in physical units (G_max, L1 in nH):
# G_max = 0.5 is an insertion loss of 3 dB.
REF_POINT = (0.5, 0.1)
SEED = 0

CHECK_GEOMETRY = True       # reject self-intersecting layouts before meshing

METRICS = ["Gmax_ft", "L1_ft_nH", "k_ft", "f_r_GHz", "f_r1_GHz", "f_r2_GHz", "f_r_censored",
           "L2_ft_nH", "Q1_ft", "Q2_ft", "IL_ft_dB"]
COLUMNS = ["iter", "phase", "d_out", "width", "spacing", "N1", "N2", *METRICS,
           "status", "seconds", "sim_dir"]

torch.set_default_dtype(torch.double)


# ---------------------------------------------------------------------------
# Geometry and simulation
# ---------------------------------------------------------------------------

def ihp_via(name, layer):
    # Single via cell with the IHP rules (size, spacing, enclosure), in the format
    # gdsfactory reads to build the via arrays at the crossings.
    import gdsfactory as gf
    import ihp

    rule = ihp.cells.VIA_RULES[name]
    size, pitch = rule["size"], rule["size"] + rule["spacing"]
    via = gf.Component()
    h = size / 2
    via.add_polygon([(-h, -h), (h, -h), (h, h), (-h, h)], layer=layer)
    for key, val in dict(xsize=size, ysize=size, enclosure=rule["enclosure"],
                         column_pitch=pitch, row_pitch=pitch).items():
        via.info[key] = val
    return via


def build_transformer(d_out, width, spacing, N1, N2):
    # Stacked transformer of the PR drawn on IHP, with one gap port per winding.
    # No ground shield: the gap ports do not need a reference conductor.
    import gdsfactory as gf
    import ihp
    from gdsfactory.components.analog import stacked_transformer

    ihp.PDK.activate()
    tr = stacked_transformer(
        d_out=d_out, N1=int(N1), N2=int(N2), sides=SIDES, width=width, spacing=spacing,
        layer_winding_primary="TopMetal2drawing", layer_crossing_primary="TopMetal1drawing",
        via_primary=ihp_via(*VIA_PRIMARY),
        layer_winding_secondary="Metal5drawing", layer_crossing_secondary="Metal4drawing",
        via_secondary=ihp_via(*VIA_SECONDARY), add_pgs=False)
    c = gf.Component()
    c.add_ref(tr)
    c.add_ports(tr.ports)
    add_gap_port(c, "Pd", "P+", "P-", "TopMetal2drawing")
    add_gap_port(c, "Sd", "S+", "S-", "Metal5drawing")
    return c


def add_gap_port(c, name, plus, minus, layer, inset=PORT_INSET):
    # One lumped port between the two terminals of a winding (gsim geometry="gap"), as in
    # bo_inductor.add_gap_port: a vertical sheet through the metal thickness, across the
    # gap between the two leads (orientation 0, width = gap), moved `inset` um into the
    # leads. The primary terminals face down (270 deg) and the secondary ones up (90 deg),
    # so "into the leads" is +y for Pd and -y for Sd.
    p1, p2 = c.ports[plus], c.ports[minus]
    c1, c2 = np.array(p1.center, float), np.array(p2.center, float)
    if not np.isclose(c1[1], c2[1]) or p1.orientation != p2.orientation:
        raise ValueError("the gap port needs the two terminals side by side")
    gap = abs(c2[0] - c1[0]) - (p1.width + p2.width) / 2
    if gap <= 0:
        raise ValueError("the terminals overlap")
    th = np.deg2rad(p1.orientation)
    inward = -np.array([np.cos(th), np.sin(th)])   # the terminals face outwards
    center = (c1 + c2) / 2 + inset * inward
    c.add_port(name=name, center=tuple(center), width=float(gap), orientation=0,
               layer=layer, port_type="electrical")


_VALID_CACHE = {}


def valid_geometry(d_out, width, spacing, N1, N2):
    # Safety net: build the layout and check that no polygon intersects itself
    # (a folded turn makes gmsh hang). Takes well under a second.
    from shapely.geometry import Polygon

    key = snap((d_out, width, spacing, N1, N2))
    if key not in _VALID_CACHE:
        try:
            comp = build_transformer(*key)
            _VALID_CACHE[key] = all(
                Polygon(np.asarray(p)).is_valid
                for plist in comp.get_polygons_points(by="name").values() for p in plist)
        except Exception:
            _VALID_CACHE[key] = False
    return _VALID_CACHE[key]


def make_sim(d_out, width, spacing, N1, N2, out_dir):
    # gsim setup of one design, up to (not including) the mesh. Same stack, sweep and
    # airbox as the inductor; the two gap ports are both excited, so Palace returns
    # the full 2x2 S matrix.
    from gsim.palace import DrivenSim

    sim = DrivenSim()
    sim.set_output_dir(str(out_dir))
    sim.set_geometry(build_transformer(d_out, width, spacing, N1, N2))
    sim.set_stack(substrate_thickness=180.0, include_substrate=True)
    sim.add_port("Pd", layer="topmetal2", geometry="gap", excited=True)
    sim.add_port("Sd", layer="metal5", geometry="gap", excited=True)
    sim.set_driven(fmin=FMIN, fmax=FMAX, num_points=NUM_POINTS)
    sim.set_airbox(margin_x=50, margin_y=50, z_above=50, z_below=5)
    return sim


def simulate(d_out, width, spacing, N1, N2, sim_dir, runner):
    # Returns (freq_hz, zd) with zd the 2x2 differential impedance matrix, shape (nf, 2, 2).
    sim = make_sim(d_out, width, spacing, N1, N2, sim_dir)
    if runner == "local":
        sim.set_solver(solver_type="Default")  # exists in every Palace build, MUMPS does not
    sim.mesh(preset="default", refined_mesh_size=REFINED_MESH_SIZE, verbose=False)
    sim.write_config()
    (Path(sim_dir) / "MESHED").touch()  # tells the parent process the mesh finished
    if runner == "cloud":
        sp = sim.run()
    else:
        sp = sim.run_local(palace_executable=PALACE_EXECUTABLE, verbose=False)
    return sparams_to_zd(sp)


def sparams_to_zd(sp, z0=50.0):
    # 2x2 S of the two gap ports (order Pd, Sd) -> Zd = z0 (I + S)(I - S)^-1.
    # Each gap port measures its winding terminal to terminal, so this Z is already the
    # differential matrix Zd (with four ports it would be Zd = T^T Z T).
    f = np.asarray(sp.freq) * 1e9  # sp.freq is in GHz
    names = ["Pd", "Sd"]
    missing = [n for n in names if n not in sp.port_names]
    if missing:
        raise RuntimeError(f"expected ports Pd and Sd, got {list(sp.port_names)}")
    S = np.stack([np.stack([sp[(a, b)].complex for b in names], axis=-1) for a in names], axis=-2)
    eye = np.eye(2)
    Z = z0 * (eye + S) @ np.linalg.inv(eye - S)
    return f, Z


def first_resonance(freq, x):
    # First + to - crossing of x = Im{Z_ii}(f), linearly interpolated.
    # Returns (f_r in Hz, censored); censored when f_r is outside the sweep.
    if x[0] <= 0:
        return float(freq[0]), True      # capacitive already at the first frequency
    cross = np.where((x[:-1] > 0) & (x[1:] <= 0))[0]
    if not len(cross):
        return float(freq[-1]), True     # above the sweep: only a lower bound
    k = cross[0]
    return float(freq[k] + (freq[k + 1] - freq[k]) * x[k] / (x[k] - x[k + 1])), False


def transformer_curves(freq, zd):
    # Metrics of the transformer as functions of frequency, from Zd (thesis, Sec. 1):
    #   L_i = Im{Zd_ii} / w,  Q_i = Im{Zd_ii} / Re{Zd_ii}
    #   k = |Im{Zd_12}| / sqrt(Im{Zd_11} Im{Zd_22})
    #   G_max = K - sqrt(K^2 - 1),  K = (2 Re{Zd_11} Re{Zd_22} - Re{Zd_12^2}) / |Zd_12|^2
    # Zd_12 is the mean of Zd_12 and Zd_21 (equal for a reciprocal network up to noise).
    w = 2 * np.pi * freq
    z11, z22 = zd[:, 0, 0], zd[:, 1, 1]
    z12 = 0.5 * (zd[:, 0, 1] + zd[:, 1, 0])
    K = (2 * z11.real * z22.real - (z12 ** 2).real) / np.abs(z12) ** 2
    gmax = K - np.sqrt(np.maximum(K ** 2 - 1, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(
            L1=z11.imag / w * 1e9, L2=z22.imag / w * 1e9,
            Q1=z11.imag / z11.real, Q2=z22.imag / z22.real,
            k=np.abs(z12.imag) / np.sqrt(np.abs(z11.imag * z22.imag)),
            Gmax=gmax, IL=-10 * np.log10(np.clip(gmax, 1e-12, None)))


def extract_metrics(freq, zd, f_t=None):
    # [Step 1] From the simulation to the problem, at the working frequency f_t:
    #   G_max(f_t), L1(f_t)          objectives
    #   f_r = min(f_r1, f_r2)        constraint f_r >= F_SR_MIN; f_r1 is the self-resonance
    #                                of the primary with the secondary open (first root of
    #                                Im{Zd_11}), f_r2 the same for the secondary. With
    #                                N1 != N2 the secondary may resonate first, and above
    #                                either resonance k and G_max lose their meaning.
    #   k(f_t)                       constraint k >= K_MIN
    #   L2, Q1, Q2, insertion loss   saved in evals.csv, not used by the optimization
    f_t = F_T if f_t is None else f_t
    cv = transformer_curves(freq, zd)
    at = {name: float(np.interp(f_t, freq, y)) for name, y in cv.items()}
    f_r1, c1 = first_resonance(freq, zd[:, 0, 0].imag)
    f_r2, c2 = first_resonance(freq, zd[:, 1, 1].imag)
    f_r, censored = (f_r1, c1) if f_r1 <= f_r2 else (f_r2, c2)
    return dict(Gmax_ft=at["Gmax"], L1_ft_nH=at["L1"], k_ft=at["k"], f_r_GHz=f_r / 1e9,
                f_r1_GHz=f_r1 / 1e9, f_r2_GHz=f_r2 / 1e9, f_r_censored=censored,
                L2_ft_nH=at["L2"], Q1_ft=at["Q1"], Q2_ft=at["Q2"], IL_ft_dB=at["IL"])


def load_zd(sim_dir):
    data = np.load(Path(sim_dir) / "zd.npz")
    return data["freq"], data["zd"]


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------

def load_evals(path):
    # Read evals.csv as a list of dicts (values as strings), empty if it does not exist.
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def append_eval(path, row):
    # Append one evaluation to evals.csv (header first if the file is new).
    new = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def refresh_metrics(path):
    # Recompute the metric columns of every successful evaluation from its saved Zd,
    # with the current F_T, and rewrite evals.csv. Lets F_T change without simulating
    # again (e.g. after the sweep). Returns the updated rows.
    rows = load_evals(path)
    for r in rows:
        if r["status"] == "ok" and (Path(r["sim_dir"]) / "zd.npz").exists():
            r.update(extract_metrics(*load_zd(r["sim_dir"])))
    if rows:
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    return load_evals(path)


def log(msg):
    # Print a timestamped message and also append it to RESULTS_DIR/run.log.
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (RESULTS_DIR / "run.log").open("a") as fh:
        fh.write(line + "\n")


def geometric_constraints(N1, N2):
    # Every linear geometric constraint of a pair, as a . (d_out, w, s) >= rhs: inner
    # diameter of the winding with more turns, d_out - 2 max(N1, N2)(w + s) >= D_IN_MIN,
    # and the four drawability conditions.
    Nm = max(N1, N2)
    return [((1.0, -2.0 * Nm, -2.0 * Nm), D_IN_MIN)] + drawable_constraints(N1, N2)


def feasible_geometry(d_out, width, spacing, N1, N2):
    # Fast admissibility check without drawing: all the linear geometric constraints.
    return all(a[0] * d_out + a[1] * width + a[2] * spacing >= rhs
               for a, rhs in geometric_constraints(N1, N2))


def via_extent(name):
    # Via landing length e at the crossings, as gdsfactory computes it from the via
    # cell: 2 (via size + enclosure) + via spacing.
    import ihp
    rule = ihp.cells.VIA_RULES[name]
    return 2 * (rule["size"] + rule["enclosure"]) + rule["spacing"]


_VIA_EXTENT = {}            # cached via_extent() per via name


def winding_constraints(N, e):
    # c1 and c2 of one winding with N turns and via landing e, as linear inequalities
    # a . (d_out, w, s) >= rhs. Uses h/2 = hw w + hs s.
    t = math.tan(math.pi / SIDES)
    hw, hs = math.sqrt(2) / 2, (2 * math.sqrt(2) - 1) / 2
    c1 = ((t / 2, -(N - 1) * t - hw, -(N - 1) * t - hs), e)
    c2 = ((t / 2, -N * t - hw, -(N - 1) * t - hs), 0.0)
    return [c1, c2]


def drawable_constraints(N1, N2):
    # The four drawability inequalities of the transformer: c1, c2 of the primary
    # (N1 turns, TopVia2 landing) and c1, c2 of the secondary (N2 turns, Via4 landing).
    for name, _ in (VIA_PRIMARY, VIA_SECONDARY):
        if name not in _VIA_EXTENT:
            _VIA_EXTENT[name] = via_extent(name)
    return (winding_constraints(N1, _VIA_EXTENT[VIA_PRIMARY[0]])
            + winding_constraints(N2, _VIA_EXTENT[VIA_SECONDARY[0]]))


def snap(x):
    # Round d_out, w and s to GRID and the turns to integers (avoids 1 nm slivers
    # between ports and metal that gmsh turns into degenerate tetrahedra).
    d_out, width, spacing, N1, N2 = x
    return (round(float(d_out) / GRID) * GRID, round(float(width) / GRID) * GRID,
            round(float(spacing) / GRID) * GRID, int(N1), int(N2))


def _simulate_child(args, sim_dir, runner):
    # Body of the child process: simulate and save Zd to sim_dir/zd.npz, or write the
    # traceback to sim_dir/error.txt and exit with code 1.
    try:
        freq, zd = simulate(*args, sim_dir, runner)
        np.savez(Path(sim_dir) / "zd.npz", freq=freq, zd=zd)
    except Exception:
        (Path(sim_dir) / "error.txt").write_text(traceback.format_exc())
        raise SystemExit(1)


def simulate_with_timeout(d_out, width, spacing, N1, N2, sim_dir, runner):
    # Run simulate() in a child process checked every 5 s, killed after MESH_TIMEOUT
    # without a mesh or after EVAL_TIMEOUT in total (see bo_inductor.py).
    import multiprocessing as mp

    proc = mp.get_context("fork").Process(
        target=_simulate_child, args=((d_out, width, spacing, N1, N2), str(sim_dir), runner))
    proc.start()
    t0 = time.time()
    while proc.is_alive():
        elapsed = time.time() - t0
        meshed = (Path(sim_dir) / "MESHED").exists()
        if (not meshed and elapsed > MESH_TIMEOUT) or elapsed > EVAL_TIMEOUT:
            proc.kill()
            proc.join()
            stage = "mesh" if not meshed else "simulation"
            raise TimeoutError(f"{stage} timeout after {elapsed / 60:.0f} min")
        time.sleep(5)
    proc.join()
    if proc.exitcode != 0 or not (Path(sim_dir) / "zd.npz").exists():
        err = Path(sim_dir) / "error.txt"
        last = err.read_text().strip().splitlines()[-1] if err.exists() else f"exit code {proc.exitcode}"
        raise RuntimeError(last)
    return load_zd(sim_dir)


def evaluate(it, phase, x, runner):
    # One full evaluation of x = (d_out, w, s, N1, N2): snap, check the layout, simulate
    # with time limits, compute the metrics, append the row to evals.csv and log it.
    # A failure is recorded with status "failed: ..." and does not stop the run.
    d_out, width, spacing, N1, N2 = snap(x)
    sim_dir = RESULTS_DIR / f"sim_{it:03d}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    row = dict(iter=it, phase=phase, d_out=d_out, width=width, spacing=spacing,
               N1=N1, N2=N2, sim_dir=str(sim_dir))
    try:
        if not valid_geometry(d_out, width, spacing, N1, N2):
            raise ValueError("invalid geometry (self-intersecting polygon), not simulated")
        freq, zd = simulate_with_timeout(d_out, width, spacing, N1, N2, sim_dir, runner)
        row.update(extract_metrics(freq, zd), status="ok")
    except Exception as exc:  # a failed simulation must not stop the run
        if not (sim_dir / "error.txt").exists():
            (sim_dir / "error.txt").write_text(traceback.format_exc())
        row.update({m: "" for m in METRICS}, status=f"failed: {exc!r}"[:200])
    row["seconds"] = round(time.time() - t0, 1)
    append_eval(RESULTS_DIR / "evals.csv", row)
    log(f"eval {it:3d} [{phase}] d_out={d_out:.1f} w={width:.2f} s={spacing:.2f} N1={N1} N2={N2} -> "
        f"{row['status']}"
        + (f"  Gmax={row['Gmax_ft']:.3f} L1={row['L1_ft_nH']:.3f} nH k={row['k_ft']:.3f} "
           f"f_r={row['f_r_GHz']:.1f} GHz" if row["status"] == "ok" else "")
        + f"  ({row['seconds']:.0f} s)")
    return row


# ---------------------------------------------------------------------------
# Bayesian optimization
# ---------------------------------------------------------------------------

def limit(x, j, N1, N2):
    # Extreme value of variable j of x = (d_out, w, s) allowed by the linear geometric
    # constraints of the pair, with the other two fixed: the smallest d_out (j = 0, every
    # constraint has a positive coefficient on d_out) or the largest w or s (j = 1, 2,
    # negative coefficients).
    vals = [(rhs - sum(a[i] * x[i] for i in range(3) if i != j)) / a[j]
            for a, rhs in geometric_constraints(N1, N2)]
    return max(vals) if j == 0 else min(vals)


def initial_design(n, seed):
    # [Step 6] Initial design: Sobol points (u0, u1, u2) in [0, 1]^3, with (N1, N2) cycling
    # over the 9 pairs so every pair has data from the start. With N_INIT = 18 every pair
    # gets two points. This is also the sweep.
    # Instead of scaling to the box and rejecting the infeasible points, each point is
    # mapped into the feasible region of its pair, one variable after the other:
    #   d_out uniform between the smallest feasible d_out of the pair (at minimum w, s)
    #         and the upper bound,
    #   w     uniform between its lower bound and the largest w feasible for that d_out,
    #   s     uniform between its lower bound and the largest s feasible for d_out and w.
    # Rejection would leave the small transformers (the ones that resonate highest)
    # underrepresented, since for most w, s the pairs with more turns need a large d_out.
    from torch.quasirandom import SobolEngine

    (d_lo, d_hi), (w_lo, w_hi), (s_lo, s_hi) = BOUNDS.values()
    margin = 2 * GRID                        # stays feasible after snap()
    sobol = SobolEngine(3, scramble=True, seed=seed)
    points, k = [], 0
    while len(points) < n:
        u = sobol.draw(1).numpy()[0]
        N1, N2 = PAIRS[k % len(PAIRS)]
        d_min = max(d_lo, limit((0.0, w_lo, s_lo), 0, N1, N2) + margin)
        if d_min > d_hi:
            continue                         # no feasible geometry for this pair
        d_out = d_min + u[0] * (d_hi - d_min)
        w_max = min(w_hi, limit((d_out, 0.0, s_lo), 1, N1, N2) - margin)
        width = w_lo + u[1] * (w_max - w_lo)
        s_max = min(s_hi, limit((d_out, width, 0.0), 2, N1, N2) - margin)
        spacing = s_lo + u[2] * (s_max - s_lo)
        x = (d_out, width, spacing)
        if feasible_geometry(*snap((*x, N1, N2))) and (not CHECK_GEOMETRY or valid_geometry(*x, N1, N2)):
            points.append((*x, N1, N2))
            k += 1
    return points


def training_data(rows):
    # Inputs X = (d_out, w, s, N1, N2) and outputs Y = (G_max, L1, f_r, k) of the
    # successful evaluations. Designs that resonate below f_t give meaningless values at
    # f_t (negative L1, k above 1); they are infeasible anyway (f_r < F_SR_MIN), so for
    # the GPs L1 is floored at 0 and G_max and k are clipped to [0, 1]. evals.csv keeps
    # the raw values.
    ok = [r for r in rows if r["status"] == "ok"]
    X = torch.tensor([[float(r["d_out"]), float(r["width"]), float(r["spacing"]),
                       float(r["N1"]), float(r["N2"])] for r in ok])
    Y = torch.tensor([[min(max(float(r["Gmax_ft"]), 0.0), 1.0), max(float(r["L1_ft_nH"]), 0.0),
                       float(r["f_r_GHz"]), min(max(float(r["k_ft"]), 0.0), 1.0)] for r in ok])
    return X, Y


def input_bounds():
    # Box bounds of the 5 inputs (row 0 lower, row 1 upper).
    return torch.tensor([[*[b[0] for b in BOUNDS.values()], min(N_VALUES), min(N_VALUES)],
                         [*[b[1] for b in BOUNDS.values()], max(N_VALUES), max(N_VALUES)]])


def fit_model(X, Y):
    # [Step 2] One independent GP per output (G_max, L1, f_r, k), as in bo_inductor.py:
    # RBF-ARD kernel, constant mean, inferred homoscedastic noise, inputs scaled to
    # [0, 1]^5, outputs standardized, hyperparameters by maximum marginal likelihood.
    # N1 and N2 are two more (continuous) inputs.
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from gpytorch.mlls import SumMarginalLogLikelihood

    bounds = input_bounds()
    models = [SingleTaskGP(X, Y[:, i:i + 1], input_transform=Normalize(5, bounds=bounds),
                           outcome_transform=Standardize(1)) for i in range(Y.shape[1])]
    model = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    return model


def make_acquisition(model, X):
    # [Step 3] qLogNEHVI on (G_max, L1) above REF_POINT, with two constraints, each a
    # smooth feasibility weight on every Monte Carlo sample (feasible when <= 0):
    #   f_r >= F_SR_MIN  ->  F_SR_MIN - f_r <= 0    (output 2, in GHz)
    #   k >= K_MIN       ->  K_MIN - k <= 0         (output 3)
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective

    return qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=list(REF_POINT),
        X_baseline=X,
        objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
        constraints=[lambda Z: F_SR_MIN / 1e9 - Z[..., 2], lambda Z: K_MIN - Z[..., 3]],
        prune_baseline=True,
    )


def linear_constraints(N1, N2):
    # The linear geometric constraints of a pair in the format of optimize_acqf:
    # (indices of the variables, coefficients, rhs), meaning sum coef * x[idx] >= rhs.
    idx = torch.tensor([0, 1, 2])
    return [(idx, torch.tensor(a, dtype=torch.double), float(rhs))
            for a, rhs in geometric_constraints(N1, N2)]


def next_candidate(rows):
    # One BO step: fit the GPs, build the acquisition and maximize it once per (N1, N2)
    # pair with the pair fixed and the linear geometric constraints [Step 4], q = 1
    # [Step 5]. Returns the best candidate [d_out, w, s, N1, N2] and its log-acquisition.
    from botorch.optim import optimize_acqf

    X, Y = training_data(rows)
    model = fit_model(X, Y)
    acqf = make_acquisition(model, X)
    bounds = input_bounds()

    best = None
    for N1, N2 in PAIRS:
        if bounds[1, 0] - 2 * max(N1, N2) * (bounds[0, 1] + bounds[0, 2]) < D_IN_MIN:
            continue  # no feasible geometry for this pair
        try:
            cand, val = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=10, raw_samples=256,
                                      fixed_features={3: float(N1), 4: float(N2)},
                                      inequality_constraints=linear_constraints(N1, N2))
        except Exception as exc:
            log(f"acquisition optimization failed for N1={N1} N2={N2}: {exc!r}")
            continue
        if best is None or val.item() > best[1]:
            best = (cand[0].tolist(), val.item())
    if best is None:
        raise RuntimeError("acquisition optimization failed for every (N1, N2)")
    return best


def is_duplicate(x, rows, tol=1e-3):
    # True if x was already evaluated: same (N1, N2) and every continuous variable within
    # tol (0.1 %) of the width of its range.
    span = np.array([b[1] - b[0] for b in BOUNDS.values()])
    for r in rows:
        y = np.array([float(r["d_out"]), float(r["width"]), float(r["spacing"])])
        if (int(r["N1"]), int(r["N2"])) == (int(x[3]), int(x[4])) and \
                np.all(np.abs((np.array(x[:3]) - y) / span) < tol):
            return True
    return False


def random_feasible_point(seed):
    # Uniform random design inside BOUNDS with a random pair, repeated until it is
    # feasible and drawable. Replaces an invalid or repeated BO candidate.
    rng = np.random.default_rng(seed)
    while True:
        x = [rng.uniform(*b) for b in BOUNDS.values()]
        N1, N2 = PAIRS[int(rng.integers(len(PAIRS)))]
        if feasible_geometry(*x, N1, N2) and (not CHECK_GEOMETRY or valid_geometry(*x, N1, N2)):
            return [*x, N1, N2]


def is_feasible(r):
    # Both black-box constraints satisfied (row of evals.csv with status ok).
    return float(r["f_r_GHz"]) >= F_SR_MIN / 1e9 and float(r["k_ft"]) >= K_MIN


def pareto_summary(rows):
    # [Step 7] Pareto front of the observed points that satisfy both constraints
    # (non-dominated in G_max(f_t) and L1(f_t)).
    ok = [r for r in rows if r["status"] == "ok" and is_feasible(r)]
    pts = [(float(r["Gmax_ft"]), float(r["L1_ft_nH"]), r) for r in ok]
    front = [p for p in pts if not any(q[0] >= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in pts)]
    log(f"feasible evaluations: {len(ok)}, Pareto front ({len(front)} points):")
    for g, l, r in sorted(front, key=lambda t: t[1]):
        log(f"   Gmax={g:5.3f} (IL={float(r['IL_ft_dB']):4.2f} dB)  L1={l:6.3f} nH  "
            f"k={float(r['k_ft']):5.3f}  f_r={float(r['f_r_GHz']):6.1f} GHz   "
            f"d_out={float(r['d_out']):.1f} w={float(r['width']):.2f} s={float(r['spacing']):.2f} "
            f"N1={r['N1']} N2={r['N2']}  ({r['sim_dir']})")


def main():
    # Command line options override the settings: --runner, --max-evals, --max-hours,
    # --init-only for the sweep (initial design only) and --mesh-only.
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default=RUNNER, choices=["cloud", "local"])
    parser.add_argument("--max-evals", type=int, default=MAX_EVALS)
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--init-only", action="store_true",
                        help="evaluate only the initial design (the sweep), then stop")
    parser.add_argument("--mesh-only", action="store_true",
                        help="build and mesh the first initial point, then exit")
    args = parser.parse_args()

    if args.mesh_only:
        # Quick local check of geometry, ports, stack and mesh (no Palace run).
        x = snap(initial_design(N_INIT, SEED)[0])
        sim = make_sim(*x, "mesh_check_transformer")
        print(sim.validate_config())
        sim.mesh(preset="default", refined_mesh_size=REFINED_MESH_SIZE)
        sim.write_config()
        print(f"mesh and config written to mesh_check_transformer/ for d_out={x[0]:.1f} "
              f"w={x[1]:.2f} s={x[2]:.2f} N1={x[3]} N2={x[4]}")
        return

    # Load what is already in evals.csv (metrics recomputed with the current F_T), so a
    # stopped run continues where it left off.
    RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.time()
    rows = refresh_metrics(RESULTS_DIR / "evals.csv")
    log(f"start: runner={args.runner}, f_t={F_T / 1e9:g} GHz, k_min={K_MIN}, "
        f"{len(rows)} evaluations already in evals.csv")

    # [Step 6] Initial design. A point counts as done only if it was evaluated successfully,
    # so a point that failed (e.g. a network error during the cloud run) is evaluated again
    # when the script is restarted, with a new evaluation number.
    done = {snap((r["d_out"], r["width"], r["spacing"], r["N1"], r["N2"]))
            for r in rows if r["status"] == "ok"}
    for x in initial_design(N_INIT, SEED):
        if snap(x) not in done:
            rows.append(evaluate(len(rows), "init", x, args.runner))
    if args.init_only:
        log("initial design done (--init-only)")
        return

    # Main loop: fit model -> maximize acquisition -> evaluate -> repeat.
    # [Step 6] Stopping rule: budget only (MAX_EVALS evaluations or MAX_HOURS hours).
    while len(rows) < args.max_evals:
        if time.time() - t_start > args.max_hours * 3600:
            log("time limit reached")
            break
        # The GPs need a few successful evaluations to be fitted.
        if sum(r["status"] == "ok" for r in rows) < 3:
            log("fewer than 3 successful evaluations, cannot fit the GPs; stopping")
            break
        try:
            x, val = next_candidate(rows)
        except Exception:
            log("BO step failed:\n" + traceback.format_exc())
            break
        x[3], x[4] = int(round(x[3])), int(round(x[4]))  # turns come back as floats
        if CHECK_GEOMETRY and not valid_geometry(*x):
            # Safety net: the acquisition already enforces the linear constraints, so
            # this should not happen. If it does, explore with a valid random point.
            log(f"candidate d_out={x[0]:.1f} w={x[1]:.2f} s={x[2]:.2f} N1={x[3]} N2={x[4]} has an "
                "invalid geometry, using a random valid point instead")
            x = random_feasible_point(len(rows))
        elif is_duplicate(x, rows):
            # The acquisition is flat (e.g. no feasible point yet): explore instead
            # of repeating a simulation.
            x = random_feasible_point(len(rows))
            log("candidate already evaluated, using a random feasible point instead")
        else:
            log(f"candidate log-acq={val:.3f}")
        rows.append(evaluate(len(rows), "bo", x, args.runner))
        rows = load_evals(RESULTS_DIR / "evals.csv")  # floats as strings, same as on restart

    # [Step 7] Print the observed Pareto front and the total time.
    pareto_summary(load_evals(RESULTS_DIR / "evals.csv"))
    log(f"done after {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()