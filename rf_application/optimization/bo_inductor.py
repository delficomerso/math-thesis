"""Multi-objective Bayesian optimization of a symmetric inductor (IHP SG13G2).

The inductor is simulated without a ground shield, with one gap port between 
its two terminals (the port measures terminal to terminal, so its impedance
is the differential impedance Zdif and it needs no reference conductor).

    objectives (maximize):  Q(f_t)  quality factor at the working frequency
                            L(f_t)  apparent differential inductance at f_t (nH)
    constraint:             f_r >= F_SR_MIN  (self-resonance)
    design variables:       d_out, width, spacing (continuous), N (number of turns, discrete)

Methodology, step by step.

    1. Problem      two objectives f(x) = (Q(f_t), L(f_t)) to maximize and one black-box
                    constraint c(x) = f_r >= F_SR_MIN, all observed in the same simulation.
    2. Surrogate    one independent GP per output (Q(f_t), L(f_t), f_r), hyperparameters by
                    marginal likelihood, homoscedastic noise that absorbs the discretization error.
    3. Acquisition  qLogNEHVI (Daulton 2021): noisy expected hypervolume improvement,
                    Monte Carlo with fixed base samples (SAA), constraint as a smooth
                    feasibility weight, fixed reference point.
    4. Optimization multi-start gradient optimization of the acquisition, with N enumerated.
    5. Policy       sequential, q = 1 (no batches yet), so qLogNEHVI reduces to NEHVI.
    6. Init / stop  Sobol initial design, stop by budget (evaluations or hours).
    7. Output       Pareto front of the observed feasible points.

Each evaluation: build the geometry -> mesh with gsim -> run Palace (cloud or local) 
-> S-parameters -> Zdif -> (Q(f_t), L(f_t), f_r).

Discrete N is handled by enumeration: the GP sees N as one more input, and the
acquisition function is optimized over the continuous variables once for every value
of N with N fixed. The best of those candidates is evaluated.

Every evaluation is appended to RESULTS_DIR/evals.csv, so the run can be stopped and
restarted at any time and it continues from what is already there.

Usage:
    python bo_inductor.py                   # runs with the settings below
    python bo_inductor.py --mesh-only       # build and mesh the first point, no simulation
"""

from __future__ import annotations

import argparse
import csv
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
RESULTS_DIR = Path("results_inductor")

# Design space: d_out, width, spacing in um; N in N_VALUES
# Lower bounds of width and spacing from the IHP DRC (TECH.inductor_min_width / _spacing).
BOUNDS = {"d_out": (40.0, 200.0), "width": (3.0, 15.0), "spacing": (2.1, 10.0)}
N_VALUES = (1, 2, 3)
D_IN_MIN = 20.0             # minimum inner diameter: d_out - 2 N (w + s) >= D_IN_MIN

# Drawability of the symmetric inductor. The crossing between turns has width
#     h = w + s + (sqrt(2) - 1) (2 s + w)
# and must fit in the straight top side of the turns it connects, whose half length is
# (apothem) * tan(pi / sides):
#     c1: h/2 + e <= d2 tan(pi/sides),  d2 = d_out/2 - (N-1)(s + w)   (outer crossing + vias)
#     c2: h/2     <= d1 tan(pi/sides),  d1 = d_out/2 - (N-1) s - N w  (innermost turn)
# with e the via landing length. When c2 fails the inner turn folds over itself. Both
# are linear in (d_out, w, s) for fixed N, so they go straight into the acquisition
# optimizer. 

SIDES = 8

# Geometric parameters are rounded to this grid (um) before drawing. Without it,
# values like w = 10.1102877 leave 1 nm offsets between the port and the metal edge,
# which gmsh turns into degenerate tetrahedra (quality ~0, edges of 1 nm).
GRID = 0.01

# Frequencies
F_T = 28e9                  # working frequency: Q and L are evaluated here (Hz)
F_SR_MIN = 2 * F_T          # constraint: self-resonance f_r >= 2 f_t (Hz)
FMIN, FMAX, NUM_POINTS = 1e9, 100e9, 100

# Port: one gap port between the two terminal leads (see add_gap_port).
PORT_INSET = 1.0            # gap port sheet placed this far inside the terminal leads (um)

# Mesh
REFINED_MESH_SIZE = 3.0

# Time limits per evaluation (s). Some geometries make gmsh hang (no error, it
# never finishes), and a cloud job could also get stuck. Each evaluation runs in
# a child process that is killed when a limit is exceeded; the evaluation is
# recorded as failed and the loop continues.
MESH_TIMEOUT = 10 * 60      # from start of the evaluation until the mesh is written
EVAL_TIMEOUT = 90 * 60      # whole evaluation (mesh + cloud queue + Palace)

# Optimization budget
N_INIT = 10                 # initial Sobol points, 2 (d + 1) with d = 4
MAX_EVALS = 60              # total evaluations (initial + BO)
MAX_HOURS = 10.0            # stop after this wall-clock time
# [Step 3] Fixed reference point r for the hypervolume, in physical units: the worst
# acceptable value of each objective, (Q(f_t), L(f_t) in nH). Designs below it in
# either objective add no hypervolume.
REF_POINT = (5.0, 0.1)
SEED = 0

CHECK_GEOMETRY = True       # reject self-intersecting layouts before meshing

COLUMNS = ["iter", "phase", "d_out", "width", "spacing", "N",
           "Q_ft", "L_ft_nH", "f_r_GHz", "f_r_censored", "Q_peak", "status", "seconds", "sim_dir"]

torch.set_default_dtype(torch.double)


# ---------------------------------------------------------------------------
# Geometry and simulation
# ---------------------------------------------------------------------------

def build_inductor(d_out, width, spacing, N):
    # Symmetric inductor drawn on IHP: winding on TopMetal2, crossings 
    # on TopMetal1, connected with TopVia2 (real IHP via rules).
    # No ground shield: the gap port does not need a reference conductor.
    import gdsfactory as gf
    import ihp
    from gdsfactory.components.analog import symmetric_inductor

    ihp.PDK.activate()
    rule = ihp.cells.VIA_RULES["TopVia2"]
    size, pitch = rule["size"], rule["size"] + rule["spacing"]
    via = gf.Component()
    h = size / 2
    via.add_polygon([(-h, -h), (h, -h), (h, h), (-h, h)], layer="TopVia2drawing")
    for key, val in dict(xsize=size, ysize=size, enclosure=rule["enclosure"],
                         column_pitch=pitch, row_pitch=pitch).items():
        via.info[key] = val

    ind = symmetric_inductor(
        d_out=d_out, N=int(N), sides=SIDES, width=width, spacing=spacing, via=via,
        layer_winding="TopMetal2drawing", layer_underpass="TopMetal1drawing", add_pgs=False)
    c = gf.Component()
    c.add_ref(ind)
    c.add_ports(ind.ports)
    add_gap_port(c)
    return c


def add_gap_port(c, name="Pdiff", inset=PORT_INSET):
    # One lumped port between the two TopMetal2 terminals (gsim geometry="gap").
    # gsim draws a vertical sheet through the TopMetal2 thickness whose extent along
    # the port orientation is the port width: orientation 0 (along x), width = gap
    # between the two leads. The sheet is moved `inset` um into the leads so both of
    # its edges lie on the lead side faces. The port measures terminal to terminal,
    # so its impedance is already the differential impedance Zdif.
    p1, p2 = c.ports["P1"], c.ports["P2"]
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
               layer="TopMetal2drawing", port_type="electrical")


_VALID_CACHE = {}


def valid_geometry(d_out, width, spacing, N):
    # The PR's symmetric_inductor does not check that the innermost turn has room
    # for the crossing: when it is too small, the inner turn polygon folds over
    # itself (self-intersection). OpenCASCADE then reports a self-interfering shape
    # and gmsh never finishes. Building the layout and checking every polygon takes
    # well under a second, so invalid designs are rejected before meshing.
    from shapely.geometry import Polygon

    key = snap((d_out, width, spacing, N))
    if key not in _VALID_CACHE:
        try:
            comp = build_inductor(*key)
            _VALID_CACHE[key] = all(
                Polygon(np.asarray(p)).is_valid
                for plist in comp.get_polygons_points(by="name").values() for p in plist)
        except Exception:
            _VALID_CACHE[key] = False
    return _VALID_CACHE[key]


def feasible_geometry(d_out, width, spacing, N):
    # Fast admissibility check, without drawing the layout:
    #   d_in = d_out - 2 N (w + s) >= D_IN_MIN  and the drawability conditions c1, c2.
    # Used to filter the Sobol initial points and the random replacement points.
    if d_out - 2 * N * (width + spacing) < D_IN_MIN:
        return False
    return all(a[0] * d_out + a[1] * width + a[2] * spacing >= rhs
               for a, rhs in drawable_constraints(N))


def via_extent():
    # Length e of the via landing at the crossings (term e in c1), as gdsfactory
    # computes it from the via cell when via_extent is None:
    #   e = 2 (via size + enclosure) + via spacing  (3.86 um for TopVia2).
    import ihp
    rule = ihp.cells.VIA_RULES["TopVia2"]
    return 2 * (rule["size"] + rule["enclosure"]) + rule["spacing"]


_VIA_EXTENT = None          # cached value of via_extent()


def drawable_constraints(N):
    # The drawability conditions c1 and c2 (see Settings) for a fixed N, written as
    # linear inequalities a . (d_out, w, s) >= rhs, the format optimize_acqf expects.
    # Uses h/2 = hw w + hs s, with hw = sqrt(2)/2 and hs = (2 sqrt(2) - 1)/2.
    # via_extent() is computed once and cached in _VIA_EXTENT.
    global _VIA_EXTENT
    if _VIA_EXTENT is None:
        _VIA_EXTENT = via_extent()
    t = math.tan(math.pi / SIDES)
    hw, hs = math.sqrt(2) / 2, (2 * math.sqrt(2) - 1) / 2      # h/2 = hw w + hs s
    c1 = ((t / 2, -(N - 1) * t - hw, -(N - 1) * t - hs), _VIA_EXTENT)
    c2 = ((t / 2, -N * t - hw, -(N - 1) * t - hs), 0.0)
    return [c1, c2]


def snap(x):
    # Round d_out, w and s to the GRID (0.01 um) and N to an integer. Without it,
    # values like w = 10.1102877 leave 1 nm offsets between the port and the metal,
    # and gmsh produces degenerate tetrahedra.
    d_out, width, spacing, N = x
    return (round(float(d_out) / GRID) * GRID, round(float(width) / GRID) * GRID,
            round(float(spacing) / GRID) * GRID, int(N))


def simulate(d_out, width, spacing, N, sim_dir, runner):
    # Returns (freq_hz, zdif) with zdif the differential impedance (complex array).
    from gsim.palace import DrivenSim

    comp = build_inductor(d_out, width, spacing, N)
    sim = DrivenSim()
    sim.set_output_dir(str(sim_dir))
    sim.set_geometry(comp)
    sim.set_stack(substrate_thickness=180.0, include_substrate=True)
    sim.add_port("Pdiff", layer="topmetal2", geometry="gap", excited=True)
    if runner == "local":
        sim.set_solver(solver_type="Default")  # exists in every Palace build, MUMPS does not
    sim.set_driven(fmin=FMIN, fmax=FMAX, num_points=NUM_POINTS)
    sim.set_airbox(margin_x=50, margin_y=50, z_above=50, z_below=5)
    sim.mesh(preset="default", refined_mesh_size=REFINED_MESH_SIZE, verbose=False)
    sim.write_config()
    (Path(sim_dir) / "MESHED").touch()  # tells the parent process the mesh finished
    if runner == "cloud":
        sp = sim.run()
    else:
        sp = sim.run_local(palace_executable=PALACE_EXECUTABLE, verbose=False)
    return sparams_to_zdif(sp)


def sparams_to_zdif(sp):
    # One gap port between the terminals: Z = Z0 (1 + S11) / (1 - S11) is already Zdif.
    # (With two ports, one per terminal, it would be Zdif = Z11 - Z12 - Z21 + Z22.)
    f = np.asarray(sp.freq) * 1e9  # sp.freq is in GHz
    names = list(sp.port_names)
    if len(names) != 1:
        raise RuntimeError(f"expected one gap port, got {names}")
    s11 = sp[(names[0], names[0])].complex
    return f, 50.0 * (1 + s11) / (1 - s11)


def extract_metrics(freq, zdif):
    # [Step 1] From the simulation to the problem: the two objectives and the constraint.
    #   f_r     self-resonance, first + to - crossing of Im{Zdif} (constraint f_r >= F_SR_MIN)
    #   Q(f_t)  Im{Zdif} / Re{Zdif} at the working frequency (objective 1)
    #   L(f_t)  Im{Zdif} / (2 pi f_t), apparent inductance at f_t, nH (objective 2)
    #   Q_peak  max of Q below f_r, saved in evals.csv but not used by the optimization
    x, r = zdif.imag, zdif.real
    q_ft = float(np.interp(F_T, freq, x / r))
    l_ft = float(np.interp(F_T, freq, x / (2 * np.pi * freq))) * 1e9  # nH
    if x[0] <= 0:
        # Capacitive already at the first frequency: resonance below the sweep.
        return q_ft, l_ft, float(freq[0]) / 1e9, True, 0.0
    cross = np.where((x[:-1] > 0) & (x[1:] <= 0))[0]
    if len(cross):
        k = cross[0]
        f_r = freq[k] + (freq[k + 1] - freq[k]) * x[k] / (x[k] - x[k + 1])
        censored = False
    else:
        f_r, censored = freq[-1], True  # above the sweep: only a lower bound
    below = (freq < f_r) & (x > 0)
    q_peak = float((x[below] / r[below]).max()) if below.any() else 0.0
    return q_ft, l_ft, float(f_r) / 1e9, censored, q_peak


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------

def load_evals(path):
    # Read evals.csv as a list of dicts, one per evaluation (values as strings).
    # Returns an empty list if the file does not exist yet. This is what lets a
    # stopped run continue from the evaluations already done.
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def append_eval(path, row):
    # Append one evaluation to evals.csv, writing the header (COLUMNS) first if
    # the file is new. It is called right after every simulation, so nothing is
    # lost if the script stops.
    new = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def log(msg):
    # Print a timestamped message and also append it to RESULTS_DIR/run.log.
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (RESULTS_DIR / "run.log").open("a") as fh:
        fh.write(line + "\n")


def _simulate_child(args, sim_dir, runner):
    # Body of the child process: build, mesh and run Palace (simulate). On success
    # it saves frequency and Zdif to sim_dir/zdif.npz; on failure it writes the full
    # traceback to sim_dir/error.txt and exits with code 1.
    try:
        freq, zdif = simulate(*args, sim_dir, runner)
        np.savez(Path(sim_dir) / "zdif.npz", freq=freq, zdif=zdif)
    except Exception:
        (Path(sim_dir) / "error.txt").write_text(traceback.format_exc())
        raise SystemExit(1)


def simulate_with_timeout(d_out, width, spacing, N, sim_dir, runner):
    # Run simulate() in a child process and check on it every 5 s, so a hung gmsh
    # (it can hang with no error) or a stuck cloud job can be killed:
    #   - killed if the mesh is not done after MESH_TIMEOUT,
    #   - killed if the whole evaluation exceeds EVAL_TIMEOUT.
    # The child creates sim_dir/MESHED when the mesh is written, which tells the
    # parent which stage it is in. Returns (freq, zdif) read from zdif.npz, or
    # raises with the last line of the child's error.
    import multiprocessing as mp

    proc = mp.get_context("fork").Process(
        target=_simulate_child, args=((d_out, width, spacing, N), str(sim_dir), runner))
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
    if proc.exitcode != 0 or not (Path(sim_dir) / "zdif.npz").exists():
        err = Path(sim_dir) / "error.txt"
        last = err.read_text().strip().splitlines()[-1] if err.exists() else f"exit code {proc.exitcode}"
        raise RuntimeError(last)
    data = np.load(Path(sim_dir) / "zdif.npz")
    return data["freq"], data["zdif"]


def evaluate(it, phase, x, runner):
    # One full evaluation of the design x = (d_out, w, s, N):
    #   1. round x to the grid (snap) and create the folder sim_XXX,
    #   2. check that the drawn layout does not self-intersect (valid_geometry),
    #   3. simulate with time limits (simulate_with_timeout),
    #   4. compute Q(f_t), L(f_t), f_r and Q_peak (extract_metrics),
    #   5. append the row to evals.csv and write a line to run.log.
    # If anything fails the run is not stopped: the row is saved with empty metrics
    # and status "failed: ...", and the traceback stays in sim_XXX/error.txt.
    d_out, width, spacing, N = snap(x)
    sim_dir = RESULTS_DIR / f"sim_{it:03d}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    row = dict(iter=it, phase=phase, d_out=d_out, width=width, spacing=spacing, N=int(N),
               sim_dir=str(sim_dir))
    try:
        if not valid_geometry(d_out, width, spacing, N):
            raise ValueError("invalid geometry (self-intersecting polygon), not simulated")
        freq, zdif = simulate_with_timeout(d_out, width, spacing, N, sim_dir, runner)
        q_ft, l_ft, f_r, censored, q_peak = extract_metrics(freq, zdif)
        row.update(Q_ft=q_ft, L_ft_nH=l_ft, f_r_GHz=f_r, f_r_censored=censored,
                   Q_peak=q_peak, status="ok")
    except Exception as exc:  # a failed simulation must not stop the run
        if not (sim_dir / "error.txt").exists():
            (sim_dir / "error.txt").write_text(traceback.format_exc())
        row.update(Q_ft="", L_ft_nH="", f_r_GHz="", f_r_censored="", Q_peak="",
                   status=f"failed: {exc!r}"[:200])
    row["seconds"] = round(time.time() - t0, 1)
    append_eval(RESULTS_DIR / "evals.csv", row)
    log(f"eval {it:3d} [{phase}] d_out={d_out:.1f} w={width:.2f} s={spacing:.2f} N={int(N)} -> "
        f"{row['status']}" + (f"  Q={row['Q_ft']:.2f} L={row['L_ft_nH']:.3f} nH "
                               f"f_r={row['f_r_GHz']:.1f} GHz" if row["status"] == "ok" else "")
        + f"  ({row['seconds']:.0f} s)")
    return row


# ---------------------------------------------------------------------------
# Bayesian optimization
# ---------------------------------------------------------------------------

def initial_design(n, seed):
    # [Step 6] Initial design: space-filling points before any model exists.
    # Sobol over the continuous variables, N cycling over N_VALUES, keeping only
    # geometrically feasible points.
    from torch.quasirandom import SobolEngine

    lo = np.array([b[0] for b in BOUNDS.values()])
    hi = np.array([b[1] for b in BOUNDS.values()])
    sobol = SobolEngine(3, scramble=True, seed=seed)
    points, k = [], 0
    while len(points) < n:
        u = sobol.draw(1).numpy()[0]
        x = lo + u * (hi - lo)
        N = N_VALUES[k % len(N_VALUES)]
        if feasible_geometry(*x, N) and (not CHECK_GEOMETRY or valid_geometry(*x, N)):
            points.append((*x, N))
            k += 1
    return points


def next_candidate(rows):
    # One BO step: fit the GPs to the successful evaluations in rows, build the
    # acquisition function and maximize it. Returns (x, value): the next design
    # x = [d_out, w, s, N] and its log-acquisition value.
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import SumMarginalLogLikelihood

    # Training data: only successful evaluations. X holds the inputs (d_out, w, s, N).
    ok = [r for r in rows if r["status"] == "ok"]
    X =torch.tensor([[float(r["d_out"]), float(r["width"]), float(r["spacing"]), float(r["N"])]
                      for r in ok])

    # Designs that resonate below f_t have Im{Zdif(f_t)} < 0, so Q(f_t) and L(f_t) come
    # out negative and large in magnitude near the resonance. They are infeasible anyway
    # (f_r < F_SR_MIN); for the objective GPs they are floored at 0 so these outliers do
    # not distort the model. evals.csv keeps the raw values.
    Y = torch.tensor([[max(float(r["Q_ft"]), 0.0), max(float(r["L_ft_nH"]), 0.0),
                       float(r["f_r_GHz"])] for r in ok])

    # Box bounds of the 4 inputs (row 0 lower, row 1 upper), used to scale the inputs
    # to [0, 1]^4 and as the search box of the acquisition optimizer.
    bounds = torch.tensor([[*[b[0] for b in BOUNDS.values()], min(N_VALUES)],
                           [*[b[1] for b in BOUNDS.values()], max(N_VALUES)]], dtype=torch.double)

    # [Step 2] Surrogate model. One independent GP per output (Q(f_t), L(f_t), f_r), with
    # no correlation between outputs (ModelListGP). SingleTaskGP defaults in BoTorch 0.18:
    # RBF kernel with one length scale per input (ARD) and a log-normal prior scaled
    # with sqrt(d), constant mean, and a homoscedastic Gaussian noise that is inferred
    # (it absorbs the discretization error of the FEM solution). Inputs are scaled to
    # [0, 1]^4 and outputs standardized. N enters as one more (continuous) input, so
    # the GP shares information between different numbers of turns.
    models = [SingleTaskGP(X, Y[:, i:i + 1], input_transform=Normalize(4, bounds=bounds), outcome_transform=Standardize(1)) for i in range(3)]
    model = ModelListGP(*models)

    # Hyperparameters (length scales, signal and noise variance) by maximizing the
    # marginal log likelihood of each GP.
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))

    # [Step 3] Acquisition function: qLogNEHVI.
    #  - Noisy: the current Pareto front is not taken as exact. The acquisition
    #    integrates over the posterior of f at the already evaluated points
    #    (X_baseline); prune_baseline drops points that are almost surely dominated.
    #  - Monte Carlo with fixed base samples (SAA), so the acquisition is a
    #    deterministic, differentiable function of the candidate.
    #  - Log: computes log(HVI) with a smooth approximation, so the gradient does
    #    not vanish when the expected improvement is close to zero.
    #  - Constraint: each MC sample's improvement is weighted by a sigmoid of
    #    F_SR_MIN - f_r (feasible when <= 0), i.e. in expectation the hypervolume
    #    improvement times the probability of feasibility.
    #  - Objectives: outputs 0 and 1 (Q(f_t), L(f_t)). Output 2 (f_r) is only a constraint.
    #  - Reference point fixed in physical units (REF_POINT). The objectives are not
    #    normalized: rescaling an objective (and the reference point with it) multiplies
    #    every hypervolume improvement by the same constant and does not change the
    #    maximizer. The GPs work with standardized outputs internally.
    acqf = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=list(REF_POINT),
        X_baseline=X,
        objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
        constraints=[lambda Z: F_SR_MIN / 1e9 - Z[..., 2]],   # feasible when <= 0
        prune_baseline=True,
    )

    # [Step 4] Optimization of the acquisition and discrete variable N.
    # N is handled by enumeration: for each N the acquisition is maximized over the
    # continuous variables (d_out, w, s) with N fixed, under the linear geometric
    # constraints d_in = d_out - 2N (w + s) >= D_IN_MIN and the drawability conditions
    # c1, c2 (see drawable_constraints). Each maximization is multi-start gradient
    # ascent with linear constraints (SLSQP): 256 random raw samples, the best 10 are refined.

    # [Step 5] q = 1: one candidate per iteration (sequential policy, no batches).
    # The candidate with the largest acquisition value over all N is returned.
    best = None
    for N in N_VALUES:
        idx = torch.tensor([0, 1, 2])
        cons = [(idx, torch.tensor([1.0, -2.0 * N, -2.0 * N]), D_IN_MIN)]
        cons += [(idx, torch.tensor(a, dtype=torch.double), float(rhs))
                 for a, rhs in drawable_constraints(N)]
        if bounds[1, 0] - 2 * N * (bounds[0, 1] + bounds[0, 2]) < D_IN_MIN:
            continue  # no feasible geometry for this N
        try:
            cand, val = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=10, raw_samples=256,
                                      fixed_features={3: float(N)}, inequality_constraints=cons)
        except Exception as exc:
            log(f"acquisition optimization failed for N={N}: {exc!r}")
            continue
        if best is None or val.item() > best[1]:
            best = (cand[0].tolist(), val.item())
    if best is None:
        raise RuntimeError("acquisition optimization failed for every N")
    return best


def is_duplicate(x, rows, tol=1e-3):
    # True if x was already evaluated: same N and every continuous variable within
    # tol (0.1 %) of the width of its range. Simulating it again would waste an
    # evaluation and add no information.
    span = np.array([b[1] - b[0] for b in BOUNDS.values()])
    for r in rows:
        y = np.array([float(r["d_out"]), float(r["width"]), float(r["spacing"])])
        if int(r["N"]) == int(x[3]) and np.all(np.abs((np.array(x[:3]) - y) / span) < tol):
            return True
    return False


def random_feasible_point(seed):
    # Uniform random design inside BOUNDS, with N drawn from N_VALUES, repeated until
    # it is feasible and drawable. Replaces a BO candidate that is invalid or already
    # evaluated. The seed is the iteration number, so a restarted run draws the same point.
    rng = np.random.default_rng(seed)
    while True:
        x = [rng.uniform(*b) for b in BOUNDS.values()]
        N = int(rng.choice(N_VALUES))
        if feasible_geometry(*x, N) and (not CHECK_GEOMETRY or valid_geometry(*x, N)):
            return [*x, N]


def pareto_summary(rows):
    # [Step 7] Output: Pareto front of the observed points that satisfy f_r >= F_SR_MIN
    # (non-dominated in both Q(f_t) and L(f_t)). It is the front of the data, not of
    # the model.
    ok = [r for r in rows if r["status"] == "ok" and float(r["f_r_GHz"]) >= F_SR_MIN / 1e9]
    pts = [(float(r["Q_ft"]), float(r["L_ft_nH"]), r) for r in ok]
    # A point is on the front if no other point is at least as good in both objectives
    # and different in at least one.
    front =[p for p in pts if not any(q[0] >= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in pts)]
    log(f"feasible evaluations: {len(ok)}, Pareto front ({len(front)} points):")
    for q, l, r in sorted(front, key=lambda t: t[1]):
        log(f"   Q={q:6.2f}  L={l:6.3f} nH  f_r={float(r['f_r_GHz']):6.1f} GHz   "
            f"d_out={float(r['d_out']):.1f} w={float(r['width']):.2f} "
            f"s={float(r['spacing']):.2f} N={r['N']}  ({r['sim_dir']})")


def main():
    # Command line options override the settings: --runner, --max-evals, --max-hours,
    # and --mesh-only for a quick mesh check without simulating.
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default=RUNNER, choices=["cloud", "local"])
    parser.add_argument("--max-evals", type=int, default=MAX_EVALS)
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--mesh-only", action="store_true",
                        help="build and mesh the first initial point, then exit")
    args = parser.parse_args()

    if args.mesh_only:
        # Quick local check of geometry, ports, stack and mesh (no Palace run).
        from gsim.palace import DrivenSim

        d_out, width, spacing, N = snap(initial_design(N_INIT, SEED)[0])
        out = Path("mesh_check_inductor")
        comp = build_inductor(d_out, width, spacing, N)
        sim = DrivenSim()
        sim.set_output_dir(str(out))
        sim.set_geometry(comp)
        sim.set_stack(substrate_thickness=180.0, include_substrate=True)
        sim.add_port("Pdiff", layer="topmetal2", geometry="gap", excited=True)
        sim.set_driven(fmin=FMIN, fmax=FMAX, num_points=NUM_POINTS)
        sim.set_airbox(margin_x=50, margin_y=50, z_above=50, z_below=5)
        print(sim.validate_config())
        sim.mesh(preset="default", refined_mesh_size=REFINED_MESH_SIZE)
        sim.write_config()
        print(f"mesh and config written to {out}/ for d_out={d_out:.1f} w={width:.2f} "
              f"s={spacing:.2f} N={N}")
        return

    # Load what is already in evals.csv, so a stopped run continues where it left off.
    RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.time()
    rows = load_evals(RESULTS_DIR / "evals.csv")
    log(f"start: runner={args.runner}, {len(rows)} evaluations already in evals.csv")

    # [Step 6] Initial design. A point counts as done only if it was evaluated successfully,
    # so a point that failed (e.g. a network error during the cloud run) is evaluated again
    # when the script is restarted, with a new evaluation number.
    done = {snap((r["d_out"], r["width"], r["spacing"], r["N"]))
            for r in rows if r["status"] == "ok"}
    for x in initial_design(N_INIT, SEED):
        if snap(x) not in done:
            rows.append(evaluate(len(rows), "init", x, args.runner))

    # Main loop: fit model -> maximize acquisition -> evaluate -> repeat.
    # [Step 6] Stopping rule: budget only (MAX_EVALS evaluations or MAX_HOURS hours).
    while len(rows) < args.max_evals:
        if time.time() - t_start > args.max_hours * 3600:
            log("time limit reached")
            break
        # The GPs need a few successful evaluations to be fitted.
        n_ok = sum(r["status"] == "ok" for r in rows)
        if n_ok < 3:
            log("fewer than 3 successful evaluations, cannot fit the GPs; stopping")
            break
        try:
            x, val = next_candidate(rows)
        except Exception:
            log("BO step failed:\n" + traceback.format_exc())
            break
        x[3] = int(round(x[3]))  # N comes back as a float from the optimizer
        if CHECK_GEOMETRY and not valid_geometry(*x):
            # Safety net: the acquisition already enforces d_in >= D_IN_MIN and the
            # drawability conditions c1, c2, so this should not happen. If the drawn
            # layout is still invalid, explore with a valid random point instead.
            log(f"candidate d_out={x[0]:.1f} w={x[1]:.2f} s={x[2]:.2f} N={x[3]} has an invalid "
                "geometry, using a random valid point instead")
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