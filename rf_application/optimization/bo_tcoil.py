"""Multi-objective Bayesian optimization of a bridged T-coil (IHP SG13G2).

Same loop as bo_inductor.py and bo_transformer.py, applied to the symmetric two-turn
center-tapped T-coil: winding on TopMetal2, one underpass on
TopMetal1 (TopVia2 at both ends), center tap brought out between the two feed leads.
A Metal1 frame around the coil is the return conductor of the three interlayer ports
(Metal1 -> TopMetal2), so Palace returns the 3x3 S matrix of the nodes
(P1, P2, P3) = (input, termination, center tap), all referred to ground.

The T-coil is closed as in the target circuit: P1 driven from a source with resistance
R_T, P2 terminated in R_T (the S-parameter reference) and P3 loaded with the capacitance
C_L. An ideal bridge capacitor C_B is also placed between P1 and P2,
in post-processing like C_L (Razavi's bridged T-coil: two coupled inductors and a bridge
capacitor). The interwinding capacitance of the coil already acts as part of C_B, so the
added C_B is the one that maximizes RL for each geometry, searched over CB_GRID. For a
symmetric coil (L1 = L2) C_B does not change the transfer to C_L, only the matching, so
this choice costs almost no bandwidth. From that closed circuit:

    objectives (maximize):  BW      -3 dB bandwidth of the voltage delivered to C_L (GHz)
                            RL      return loss at P1, worst value up to F_SPEC (dB)
    constraints:            geometric only (DRC and room for the crossover, linear in x);
                            the area is bounded through the range of the diameter
    design variables:       diameter, width, space (continuous); two turns, fixed.
                            C_B is not a variable of the optimization: it is chosen for
                            each geometry after the simulation (see close_circuit)

Methodology, step by step (same as bo_inductor.py).

    1. Problem      two objectives f(x) = (BW, RL) to maximize, both observed in the same
                    simulation. No black-box constraint.
    2. Surrogate    one independent GP per output (BW, RL), hyperparameters by marginal
                    likelihood, homoscedastic noise.
    3. Acquisition  qLogNEHVI, fixed reference point.
    4. Optimization multi-start gradient optimization of the acquisition under the linear
                    geometric constraint.
    5. Policy       sequential, q = 1.
    6. Init / stop  Sobol initial design, stop by budget (evaluations or hours).
    7. Output       Pareto front of the observed points.

Each evaluation: build the geometry -> mesh with gsim -> run Palace (cloud or local)
-> S-parameters (3x3) -> Y (3x3) -> close the circuit -> (BW, RL).

The full Y(f) of every evaluation is saved in sim_XXX/y.npz and the metrics in evals.csv
are recomputed from it every time the script starts. Changing C_L, R_T, F_SPEC
or CB_GRID (for instance after the initial design) therefore needs no new simulation.

Usage:
    python bo_tcoil.py --init-only     # only the initial design, then stop
    python plot_results.py tcoil       # figures of the run so far
    python bo_tcoil.py                 # full run: continues after the initial design
    python bo_tcoil.py --mesh-only     # build and mesh the first point, no simulation
"""

from __future__ import annotations

import argparse
import csv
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

# Circuit around the T-coil
R_T = 50.0                  # source and termination resistance, also the S reference (ohm)
C_L = 100e-15               # load capacitance at the center tap (F)
F_SPEC = 60e9               # the return loss is the worst value in [FMIN, F_SPEC] (Hz)
CB_GRID = np.linspace(0.0, 40e-15, 161)   # C_B values searched for each geometry (F)

RESULTS_DIR = Path("results_tcoil")

# Design space in um. Two turns, fixed by the layout.
#   width: lower bound from the TopMetal2 minimum width (2.0 um, above the 1.9 um that a
#          TopVia2 with its enclosure needs); upper bound 5 um, because TopMetal2 lines wider
#          than 5 um need a spacing of 5 um, a rule that is not linear in (w, s).
#   space: lower bound from the TopMetal2 minimum spacing (2.0 um).
#   diameter: upper bound sets the area limit, diameter^2 <= 80^2 um^2.
BOUNDS = {"diameter": (40.0, 80.0), "width": (2.0, 5.0), "space": (2.0, 6.0)}

# Room for the crossover:
#     diameter >= 2 (1.5 p + 1.5 w + p) + w = 9 w + 5 s,   p = w + s,
# linear in (diameter, w, s): it goes straight into the acquisition optimizer.
CROSSOVER = ((1.0, -9.0, -5.0), 0.0)    # a . (diameter, w, s) >= rhs

LEAD_LENGTH = 15.0          # length of the three feed leads (um)
FRAME_MARGIN = 20.0         # gap between the coil and the Metal1 frame (um)
FRAME_WALL = 10.0           # width of the Metal1 frame walls (um)
GRID = 0.01                 # geometric parameters are rounded to this grid (um), see snap()

FMIN, FMAX, NUM_POINTS = 1e9, 150e9, 150
ADAPTIVE_TOL = 0.02
REFINED_MESH_SIZE = 3.0

MESH_TIMEOUT = 15 * 60      # from start of the evaluation until the mesh is written (s)
EVAL_TIMEOUT = 120 * 60     # whole evaluation (mesh + cloud queue + Palace) (s)

# Optimization budget
N_INIT = 8                  # initial Sobol points, 2 (d + 1) with d = 3
MAX_EVALS = 50              # total evaluations (initial + BO)
MAX_HOURS = 12.0            # stop after this wall-clock time
# Fixed reference point for the hypervolume, in physical units (BW in GHz, RL in dB): the
# worst acceptable value of each objective. BW_BARE is the bandwidth of C_L on the
# terminated line without T-coil, 1 / (2 pi (R_T / 2) C_L), so designs that do not improve
# on the bare load add no hypervolume. 6 dB of return loss is a loose floor below the
# 10 dB target; adjust it after the initial design if needed.
BW_BARE_GHZ = 1 / (2 * np.pi * (R_T / 2) * C_L) / 1e9
REF_POINT = (BW_BARE_GHZ, 6.0)
SEED = 0

CHECK_GEOMETRY = True       # reject self-intersecting layouts before meshing

PORTS = ("P1", "P2", "P3")
METRICS = ["BW_GHz", "BW_censored", "RL_dB", "C_B_fF", "L1_pH", "L2_pH", "k", "area_um2"]
COLUMNS = ["iter", "phase", "diameter", "width", "space", *METRICS, "status", "seconds", "sim_dir"]

torch.set_default_dtype(torch.double)


# ---------------------------------------------------------------------------
# Geometry and simulation
# ---------------------------------------------------------------------------

def tcoil(diameter, width, space, lead_length=LEAD_LENGTH):
    # Symmetric two-turn center-tapped T-coil (square, 45-degree
    # crossover). L1: P1 -> left half of the outer turn -> TopMetal2 bridge -> right half
    # of the inner turn -> tap. L2: P2 -> right half of the outer turn -> TopMetal1
    # underpass (TopVia2 at both ends) -> left half of the inner turn -> tap. Ports P1,
    # P2, P3 at the end of the three leads, all facing south on TopMetal2.
    import gdsfactory as gf

    w, s = width, space
    p = w + s                   # turn pitch
    a0 = diameter / 2 - w / 2   # outer turn centerline half-size
    a1 = a0 - p                 # inner turn centerline half-size
    x0 = w + s                  # x of the P1/P2 leads (tap lead at x = 0)
    c = 1.5 * p                 # half-length of the crossover region
    y_end = -a0 - lead_length

    comp = gf.Component()

    def wire(points, layer):
        comp.add_ref(gf.path.extrude(gf.Path(points), layer=layer, width=w))

    wire([(-x0, y_end), (-x0, -a0), (-a0, -a0), (-a0, a0), (-c, a0), (-p / 2, a0),
          (p / 2, a1), (c, a1), (a1, a1), (a1, -a1), (0, -a1)], "TopMetal2drawing")
    wire([(x0, y_end), (x0, -a0), (a0, -a0), (a0, a0), (c, a0)], "TopMetal2drawing")
    wire([(c, a0), (p / 2, a0), (-p / 2, a1), (-c, a1)], "TopMetal1drawing")
    wire([(-c, a1), (-a1, a1), (-a1, -a1), (0, -a1)], "TopMetal2drawing")
    wire([(0, -a1), (0, y_end)], "TopMetal2drawing")

    via = gf.get_component("via_stack", bottom_layer="TopMetal1", top_layer="TopMetal2", size=(w, w))
    for xy in ((c, a0), (-c, a1)):
        ref = comp.add_ref(via)
        ref.move(ref.center, xy)

    half = diameter / 2 + s
    for layer in ("INDdrawing", "NoMetFillerdrawing"):
        comp.add_polygon([(-half, -half), (-half, half), (half, half), (half, -half)], layer=layer)
    for name, x in (("P1", -x0), ("P2", x0), ("P3", 0.0)):
        comp.add_port(name=name, center=(x, y_end), width=w, orientation=270,
                      layer="TopMetal2drawing")
    comp.flatten()
    return comp


def add_ground_frame(coil, margin=FRAME_MARGIN, wall=FRAME_WALL):
    # Metal1 frame around the coil, the return conductor of the interlayer ports. Its
    # bottom wall runs under the three lead ends, so each port spans Metal1 -> TopMetal2.
    # A frame and not a solid plane, so the magnetic field of the coil is not shorted.
    import gdsfactory as gf

    c = gf.Component()
    ref = c.add_ref(coil)
    c.add_ports(ref.ports)
    bb = coil.dbbox()
    yb = min(p.center[1] for p in coil.ports)
    xl, xr, yt = bb.left - margin, bb.right + margin, bb.top + margin
    over = 0.5                  # overlap so gmsh fuses the pieces
    for x1, y1, x2, y2 in ((xl, yb, xl + wall + over, yt), (xr - wall - over, yb, xr, yt),
                           (xl, yt - wall - over, xr, yt), (xl, yb, xr, yb + wall + over)):
        c.add_polygon([(x1, y1), (x1, y2), (x2, y2), (x2, y1)], layer="Metal1drawing")
    c.flatten()
    return c


def build_tcoil(diameter, width, space):
    # T-coil with its Metal1 frame, ready for gsim.
    import ihp

    ihp.PDK.activate()
    return add_ground_frame(tcoil(diameter, width, space))


_VALID_CACHE = {}


def valid_geometry(diameter, width, space):
    # Safety net: build the coil and check that no polygon intersects itself (a folded
    # turn makes gmsh hang). Takes well under a second. The Metal1 frame is left out: it is
    # a ring, and its polygon with the hole comes back as one self-touching outline.
    import ihp
    from shapely.geometry import Polygon

    key = snap((diameter, width, space))
    if key not in _VALID_CACHE:
        try:
            ihp.PDK.activate()
            comp = tcoil(*key)
            _VALID_CACHE[key] = all(
                Polygon(np.asarray(p)).is_valid
                for plist in comp.get_polygons_points(by="name").values() for p in plist)
        except Exception:
            _VALID_CACHE[key] = False
    return _VALID_CACHE[key]


def make_sim(diameter, width, space, out_dir):
    # gsim setup of one design, up to (not including) the mesh: three interlayer ports
    # Metal1 -> TopMetal2, all excited, so Palace returns the full 3x3 S matrix.
    from gsim.palace import DrivenSim

    sim = DrivenSim()
    sim.set_output_dir(str(out_dir))
    sim.set_geometry(build_tcoil(diameter, width, space))
    sim.set_stack(substrate_thickness=180.0, include_substrate=True)
    for name in PORTS:
        sim.add_port(name, from_layer="metal1", to_layer="topmetal2", geometry="interlayer",
                     excited=True)
    sim.set_driven(fmin=FMIN, fmax=FMAX, num_points=NUM_POINTS, adaptive_tol=ADAPTIVE_TOL)
    sim.set_airbox(margin_x=50, margin_y=50, z_above=50, z_below=5)
    return sim


def simulate(diameter, width, space, sim_dir, runner):
    # Returns (freq_hz, Y) with Y the 3x3 nodal admittance matrix ordered (P1, P2, P3).
    sim = make_sim(diameter, width, space, sim_dir)
    if runner == "local":
        sim.set_solver(solver_type="Default")  # exists in every Palace build, MUMPS does not
    sim.mesh(preset="default", refined_mesh_size=REFINED_MESH_SIZE, verbose=False)
    sim.write_config()
    (Path(sim_dir) / "MESHED").touch()  # tells the parent process the mesh finished
    if runner == "cloud":
        sp = sim.run()
    else:
        sp = sim.run_local(palace_executable=PALACE_EXECUTABLE, verbose=False)
    return sparams_to_y(sp)


def sparams_to_y(sp):
    # 3x3 S of the interlayer ports -> Y ordered (P1, P2, P3).
    missing = [p for p in PORTS if p not in sp.port_names]
    if missing:
        raise RuntimeError(f"expected ports {PORTS}, got {list(sp.port_names)}")
    order = [list(sp.port_names).index(p) for p in PORTS]
    Y = sp.to_skrf().y[:, order][:, :, order]
    return np.asarray(sp.freq) * 1e9, Y   # sp.freq is in GHz


def y_to_s(Y, z0=R_T):
    # Admittance to scattering matrix, same reference z0 on every port.
    eye = np.eye(Y.shape[-1])
    return np.linalg.solve(eye + z0 * Y, eye - z0 * Y)


def terminated_response(S, freq, c_load=C_L, z0=R_T):
    # P1 driven from a z0 source, P2 terminated in z0 (already in the S reference), P3
    # closed with the reflection of C_L. Returns the input reflection at P1 and the voltage
    # transfer H = V3 / (V_src / 2) to the load.
    w = 2 * np.pi * np.asarray(freq)
    zl = 1 / (1j * w * c_load)
    g = (zl - z0) / (zl + z0)
    s11 = S[:, 0, 0] + S[:, 0, 2] * g * S[:, 2, 0] / (1 - S[:, 2, 2] * g)
    h = S[:, 2, 0] / (1 - S[:, 2, 2] * g) * (1 + g)
    return s11, h


def add_bridge(freq, Y, c_b):
    # Ideal capacitor c_b between P1 and P2 stamped into the 3-node admittance matrix.
    yb = 1j * 2 * np.pi * np.asarray(freq) * c_b
    Yb = Y.copy()
    Yb[:, 0, 0] += yb
    Yb[:, 1, 1] += yb
    Yb[:, 0, 1] -= yb
    Yb[:, 1, 0] -= yb
    return Yb


def return_loss(freq, s11):
    # -20 log10 max |S11| over [FMIN, F_SPEC] (dB).
    return float(-20 * np.log10(np.abs(s11[np.asarray(freq) <= F_SPEC]).max()))


def close_circuit(freq, Y):
    # S11 at P1 and H into C_L of the closed circuit, and the added C_B (F): the C_B of
    # CB_GRID with the largest return loss.
    best = None
    for c_b in CB_GRID:
        s11, h = terminated_response(y_to_s(add_bridge(freq, Y, c_b)), freq)
        rl = return_loss(freq, s11)
        if best is None or rl > best[0]:
            best = (rl, s11, h, float(c_b))
    return best[1:]


def bandwidth(freq, h, drop_db=3.0):
    # -3 dB frequency of |H| normalized to its value at the first frequency, linearly
    # interpolated. Returns (f in Hz, censored); censored when |H| never drops by drop_db
    # in the sweep (only a lower bound).
    mag = 20 * np.log10(np.abs(h) / np.abs(h[0]))
    below = np.nonzero(mag < -drop_db)[0]
    if not len(below):
        return float(freq[-1]), True
    i = below[0]
    return float(np.interp(-drop_db, [mag[i], mag[i - 1]], [freq[i], freq[i - 1]])), False


def low_freq_lmk(freq, Y, fmax=20e9):
    # L1, L2 and k from the tap-grounded 2x2 impedance:
    # inverting the (P1, P2) block of Y gives Z'11 = jw L1, Z'22 = jw L2, Z'12 = -jw M.
    # Saved in evals.csv, not used by the optimization.
    w = 2 * np.pi * np.asarray(freq)
    zp = np.linalg.inv(Y[:, :2, :2])
    sel = np.asarray(freq) <= fmax
    l1 = np.median(zp[sel, 0, 0].imag / w[sel])
    l2 = np.median(zp[sel, 1, 1].imag / w[sel])
    m = -np.median(zp[sel, 0, 1].imag / w[sel])
    return l1, l2, m / np.sqrt(l1 * l2)


def tcoil_curves(freq, Y):
    # |S11| at P1 and |H| into C_L, in dB, as functions of frequency.
    s11, h, _ = close_circuit(freq, Y)
    return dict(S11_dB=20 * np.log10(np.abs(s11)), H_dB=20 * np.log10(np.abs(h) / np.abs(h[0])))


def extract_metrics(freq, Y, diameter=None):
    # [Step 1] From the simulation to the problem:
    #   BW    -3 dB bandwidth of the transfer to C_L (objective 1), with a flag when it is
    #         above the sweep
    #   RL    -20 log10 max |S11| over [FMIN, F_SPEC] (objective 2)
    #   C_B   added bridge capacitance
    #   L1, L2, k, area   saved in evals.csv, not used by the optimization
    # L1, L2 and k are those of the coil alone, before adding C_B.
    s11, h, c_b = close_circuit(freq, Y)
    bw, censored = bandwidth(freq, h)
    l1, l2, k = low_freq_lmk(freq, Y)
    return dict(BW_GHz=bw / 1e9, BW_censored=censored, RL_dB=return_loss(freq, s11),
                C_B_fF=c_b * 1e15, L1_pH=l1 * 1e12,
                L2_pH=l2 * 1e12, k=k, area_um2="" if diameter is None else float(diameter) ** 2)


def load_y(sim_dir):
    data = np.load(Path(sim_dir) / "y.npz")
    return data["freq"], data["y"]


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
    # Recompute the metric columns of every successful evaluation from its saved Y, with
    # the current C_L, R_T and F_SPEC, and rewrite evals.csv. Returns the updated rows.
    rows = load_evals(path)
    for r in rows:
        if r["status"] == "ok" and (Path(r["sim_dir"]) / "y.npz").exists():
            r.update(extract_metrics(*load_y(r["sim_dir"]), diameter=r["diameter"]))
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


def feasible_geometry(diameter, width, space):
    # Fast admissibility check without drawing: the box and the crossover room.
    (a0, a1, a2), rhs = CROSSOVER
    in_box = all(lo <= v <= hi for v, (lo, hi) in zip((diameter, width, space), BOUNDS.values()))
    return in_box and a0 * diameter + a1 * width + a2 * space >= rhs


def snap(x):
    # Round diameter, w and s to GRID (avoids 1 nm slivers between ports and metal that
    # gmsh turns into degenerate tetrahedra).
    return tuple(round(float(v) / GRID) * GRID for v in x[:3])


def _simulate_child(args, sim_dir, runner):
    # Body of the child process: simulate and save Y to sim_dir/y.npz, or write the
    # traceback to sim_dir/error.txt and exit with code 1.
    try:
        freq, Y = simulate(*args, sim_dir, runner)
        np.savez(Path(sim_dir) / "y.npz", freq=freq, y=Y)
    except Exception:
        (Path(sim_dir) / "error.txt").write_text(traceback.format_exc())
        raise SystemExit(1)


def simulate_with_timeout(diameter, width, space, sim_dir, runner):
    # Run simulate() in a child process checked every 5 s, killed after MESH_TIMEOUT
    # without a mesh or after EVAL_TIMEOUT in total (see bo_inductor.py).
    import multiprocessing as mp

    proc = mp.get_context("fork").Process(
        target=_simulate_child, args=((diameter, width, space), str(sim_dir), runner))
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
    if proc.exitcode != 0 or not (Path(sim_dir) / "y.npz").exists():
        err = Path(sim_dir) / "error.txt"
        last = err.read_text().strip().splitlines()[-1] if err.exists() else f"exit code {proc.exitcode}"
        raise RuntimeError(last)
    return load_y(sim_dir)


def evaluate(it, phase, x, runner):
    # One full evaluation of x = (diameter, w, s): snap, check the layout, simulate with
    # time limits, compute the metrics, append the row to evals.csv and log it.
    # A failure is recorded with status "failed: ..." and does not stop the run.
    diameter, width, space = snap(x)
    sim_dir = RESULTS_DIR / f"sim_{it:03d}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    row = dict(iter=it, phase=phase, diameter=diameter, width=width, space=space,
               sim_dir=str(sim_dir))
    try:
        if not valid_geometry(diameter, width, space):
            raise ValueError("invalid geometry (self-intersecting polygon), not simulated")
        freq, Y = simulate_with_timeout(diameter, width, space, sim_dir, runner)
        row.update(extract_metrics(freq, Y, diameter=diameter), status="ok")
    except Exception as exc:  # a failed simulation must not stop the run
        if not (sim_dir / "error.txt").exists():
            (sim_dir / "error.txt").write_text(traceback.format_exc())
        row.update({m: "" for m in METRICS}, status=f"failed: {exc!r}"[:200])
    row["seconds"] = round(time.time() - t0, 1)
    append_eval(RESULTS_DIR / "evals.csv", row)
    log(f"eval {it:3d} [{phase}] diameter={diameter:.1f} w={width:.2f} s={space:.2f} -> "
        f"{row['status']}"
        + (f"  BW={row['BW_GHz']:.1f} GHz{'+' if row['BW_censored'] else ''} "
           f"RL={row['RL_dB']:.1f} dB C_B={row['C_B_fF']:.1f} fF k={row['k']:.3f}"
           if row["status"] == "ok" else "")
        + f"  ({row['seconds']:.0f} s)")
    return row


# ---------------------------------------------------------------------------
# Bayesian optimization
# ---------------------------------------------------------------------------

def initial_design(n, seed):
    # [Step 6] Initial design: Sobol points (u0, u1, u2) in [0, 1]^3. w and s are scaled to
    # their ranges, and the diameter is drawn between the smallest value that leaves room for
    # the crossover, 9 w + 5 s, and its upper bound. Every point is feasible by construction.
    from torch.quasirandom import SobolEngine

    (d_lo, d_hi), (w_lo, w_hi), (s_lo, s_hi) = BOUNDS.values()
    (_, a1, a2), rhs = CROSSOVER
    margin = 2 * GRID                        # stays feasible after snap()
    sobol = SobolEngine(3, scramble=True, seed=seed)
    points = []
    while len(points) < n:
        u = sobol.draw(1).numpy()[0]
        width = w_lo + u[1] * (w_hi - w_lo)
        space = s_lo + u[2] * (s_hi - s_lo)
        d_min = max(d_lo, rhs - a1 * width - a2 * space + margin)
        if d_min > d_hi:
            continue
        x = (d_min + u[0] * (d_hi - d_min), width, space)
        if feasible_geometry(*snap(x)) and (not CHECK_GEOMETRY or valid_geometry(*x)):
            points.append(x)
    return points


def training_data(rows):
    # Inputs X = (diameter, w, s) and outputs Y = (BW, RL) of the successful evaluations.
    # A censored BW is the upper end of the sweep, a lower bound; it enters the GP as is.
    ok = [r for r in rows if r["status"] == "ok"]
    X = torch.tensor([[float(r["diameter"]), float(r["width"]), float(r["space"])] for r in ok])
    Y = torch.tensor([[float(r["BW_GHz"]), float(r["RL_dB"])] for r in ok])
    return X, Y


def input_bounds():
    # Box bounds of the 3 inputs (row 0 lower, row 1 upper).
    return torch.tensor([[b[0] for b in BOUNDS.values()], [b[1] for b in BOUNDS.values()]])


def fit_model(X, Y):
    # [Step 2] One independent GP per output (BW, RL), as in bo_inductor.py: RBF-ARD
    # kernel, constant mean, inferred homoscedastic noise, inputs scaled to [0, 1]^3,
    # outputs standardized, hyperparameters by maximum marginal likelihood.
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from gpytorch.mlls import SumMarginalLogLikelihood

    bounds = input_bounds()
    models = [SingleTaskGP(X, Y[:, i:i + 1], input_transform=Normalize(3, bounds=bounds),
                           outcome_transform=Standardize(1)) for i in range(Y.shape[1])]
    model = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    return model


def make_acquisition(model, X):
    # [Step 3] qLogNEHVI on (BW, RL) above REF_POINT. No black-box constraint.
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement

    return qLogNoisyExpectedHypervolumeImprovement(
        model=model, ref_point=list(REF_POINT), X_baseline=X, prune_baseline=True)


def linear_constraints():
    # The crossover room in the format of optimize_acqf: (indices, coefficients, rhs),
    # meaning sum coef * x[idx] >= rhs.
    a, rhs = CROSSOVER
    return [(torch.tensor([0, 1, 2]), torch.tensor(a, dtype=torch.double), float(rhs))]


def next_candidate(rows):
    # One BO step: fit the GPs, build the acquisition and maximize it over (diameter, w, s)
    # under the linear geometric constraint [Step 4], q = 1 [Step 5]. Returns the
    # candidate [diameter, w, s] and its log-acquisition.
    from botorch.optim import optimize_acqf

    X, Y = training_data(rows)
    model = fit_model(X, Y)
    acqf = make_acquisition(model, X)
    cand, val = optimize_acqf(acqf, bounds=input_bounds(), q=1, num_restarts=10, raw_samples=256,
                              inequality_constraints=linear_constraints())
    return cand[0].tolist(), val.item()


def is_duplicate(x, rows, tol=1e-3):
    # True if x was already evaluated: every variable within tol (0.1 %) of the width
    # of its range.
    span = np.array([b[1] - b[0] for b in BOUNDS.values()])
    for r in rows:
        y = np.array([float(r["diameter"]), float(r["width"]), float(r["space"])])
        if np.all(np.abs((np.array(x[:3]) - y) / span) < tol):
            return True
    return False


def random_feasible_point(seed):
    # Uniform random design inside BOUNDS, repeated until it is feasible and drawable.
    # Replaces an invalid or repeated BO candidate.
    rng = np.random.default_rng(seed)
    while True:
        x = [rng.uniform(*b) for b in BOUNDS.values()]
        if feasible_geometry(*x) and (not CHECK_GEOMETRY or valid_geometry(*x)):
            return x


def pareto_summary(rows):
    # [Step 7] Pareto front of the observed points (non-dominated in BW and RL).
    ok = [r for r in rows if r["status"] == "ok"]
    pts = [(float(r["BW_GHz"]), float(r["RL_dB"]), r) for r in ok]
    front = [p for p in pts if not any(q[0] >= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in pts)]
    log(f"successful evaluations: {len(ok)}, Pareto front ({len(front)} points):")
    for bw, rl, r in sorted(front, key=lambda t: t[0]):
        log(f"   BW={bw:6.1f} GHz  RL={rl:5.1f} dB  C_B={float(r['C_B_fF']):4.1f} fF  k={float(r['k']):5.3f}  "
            f"L1={float(r['L1_pH']):6.1f} pH   diameter={float(r['diameter']):.1f} "
            f"w={float(r['width']):.2f} s={float(r['space']):.2f}  ({r['sim_dir']})")


def main():
    # Command line options override the settings: --runner, --max-evals, --max-hours,
    # --init-only (initial design only) and --mesh-only.
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default=RUNNER, choices=["cloud", "local"])
    parser.add_argument("--max-evals", type=int, default=MAX_EVALS)
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--init-only", action="store_true",
                        help="evaluate only the initial design, then stop")
    parser.add_argument("--mesh-only", action="store_true",
                        help="build and mesh the first initial point, then exit")
    args = parser.parse_args()

    if args.mesh_only:
        # Quick local check of geometry, ports, stack and mesh (no Palace run).
        x = snap(initial_design(N_INIT, SEED)[0])
        sim = make_sim(*x, "mesh_check_tcoil")
        print(sim.validate_config())
        sim.mesh(preset="default", refined_mesh_size=REFINED_MESH_SIZE)
        sim.write_config()
        print(f"mesh and config written to mesh_check_tcoil/ for diameter={x[0]:.1f} "
              f"w={x[1]:.2f} s={x[2]:.2f}")
        return

    # Load what is already in evals.csv (metrics recomputed with the current settings), so
    # a stopped run continues where it left off.
    RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.time()
    rows = refresh_metrics(RESULTS_DIR / "evals.csv")
    log(f"start: runner={args.runner}, C_L={C_L * 1e15:g} fF, F_SPEC={F_SPEC / 1e9:g} GHz, "
        f"C_B searched up to {CB_GRID[-1] * 1e15:g} fF, "
        f"{len(rows)} evaluations already in evals.csv")

    # [Step 6] Initial design. A point counts as done only if it was evaluated successfully.
    done = {snap((r["diameter"], r["width"], r["space"])) for r in rows if r["status"] == "ok"}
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
        if sum(r["status"] == "ok" for r in rows) < 3:
            log("fewer than 3 successful evaluations, cannot fit the GPs; stopping")
            break
        try:
            x, val = next_candidate(rows)
        except Exception:
            log("BO step failed:\n" + traceback.format_exc())
            break
        if CHECK_GEOMETRY and not valid_geometry(*x):
            log(f"candidate diameter={x[0]:.1f} w={x[1]:.2f} s={x[2]:.2f} has an invalid "
                "geometry, using a random valid point instead")
            x = random_feasible_point(len(rows))
        elif is_duplicate(x, rows):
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
