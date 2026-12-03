"""Plots of a bo_inductor.py, bo_transformer.py or bo_tcoil.py run, read from
RESULTS_DIR/evals.csv and the impedances (admittances for the T-coil) saved in each
sim_XXX folder.

Can be run at any time, also while the optimization is still running.

    python plot_results.py                  # inductor: writes RESULTS_DIR/*.pdf, shows the figures
    python plot_results.py transformer      # transformer: also prints the sweep table
    python plot_results.py tcoil            # T-coil
    python plot_results.py inductor --results results_inductor     # any other run folder

Figures, without titles:
    0. (transformer only) sweep: self-resonance of every design and k vs G_max at the
       candidate working frequencies, to choose F_T and K_MIN after the initial design
    1. objective space: second objective vs first, feasible / infeasible points and Pareto front
    2. hypervolume of the feasible observed front vs evaluation
    3. curves vs frequency of the Pareto designs: Q(f), L(f) for the inductor;
       G_max(f), L1(f), k(f) for the transformer; |S11|(f), |H|(f) for the T-coil

Everything that depends on the component is in COMPONENTS: the optimization module (its
settings and metric functions are imported, so the figures always match the run), the two
objective columns, the constraints and the curves of figure 3.
"""

import argparse
import csv
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SAVE = True                          # save each figure as a PDF in RESULTS_DIR
MAX_CURVES = 5                       # Pareto designs drawn in the curves figure
F_T_CANDIDATES = (10e9, 20e9, 28e9)  # transformer sweep: working frequencies compared (Hz)
K_CANDIDATES = (0.6, 0.7, 0.8)       # transformer sweep: values of K_MIN compared


TEXT = {
    "infeasible": "Infeasible",
    "feasible": "Feasible",
    "front": "Pareto front",
    "evaluation": "Evaluation",
    "end_init": "end of the initial design",
    "hv": "Hypervolume",
    "freq": "Frequency (GHz)",
    "bw": r"Bandwidth $\mathrm{BW}$ (GHz)",
    "rl": r"Return loss $\mathrm{RL}$ (dB)",
    "s11": r"$|S_{11}|$ at P1 (dB)",
    "with": "with",
}


def t(key):
    return TEXT[key]


# ---------------------------------------------------------------------------
# Component descriptions
# ---------------------------------------------------------------------------

def inductor_metrics(bo, r):
    # Metrics of one evaluation, recomputed from sim_XXX/zdif.npz with the current F_T.
    data = np.load(Path(r["sim_dir"]) / "zdif.npz")
    q_ft, l_ft, f_r, censored, q_peak = bo.extract_metrics(data["freq"], data["zdif"])
    return dict(Q_ft=q_ft, L_ft_nH=l_ft, f_r_GHz=f_r, f_r_censored=censored, Q_peak=q_peak)


def inductor_curves(bo, r):
    # Q(f) and L(f) of one design, from its saved Zdif.
    data = np.load(Path(r["sim_dir"]) / "zdif.npz")
    f, z = data["freq"], data["zdif"]
    return f, [z.imag / z.real, z.imag / (2 * np.pi * f) * 1e9]


def transformer_metrics(bt, r):
    # Metrics of one evaluation, recomputed from sim_XXX/zd.npz with the current F_T.
    return bt.extract_metrics(*bt.load_zd(r["sim_dir"]))


def transformer_curves(bt, r):
    # G_max(f), L1(f) and k(f) of one design, from its saved Zd.
    f, zd = bt.load_zd(r["sim_dir"])
    cv = bt.transformer_curves(f, zd)
    return f, [cv["Gmax"], cv["L1"], cv["k"]]


def tcoil_metrics(btc, r):
    # Metrics of one evaluation, recomputed from sim_XXX/y.npz with the current C_L, F_SPEC.
    return btc.extract_metrics(*btc.load_y(r["sim_dir"]), diameter=r["diameter"])


def tcoil_curves(btc, r):
    # |S11|(f) at P1 and |H|(f) into C_L of one design, in dB, from its saved Y.
    f, y = btc.load_y(r["sim_dir"])
    cv = btc.tcoil_curves(f, y)
    return f, [cv["S11_dB"], cv["H_dB"]]


def at_f_t(m):
    # Suffix of the objective axes for the inductor and the transformer.
    return rf", $f_d = {m.F_T / 1e9:g}$ GHz"


def below_f_r(m, r):
    # Designs whose values at f_t mean something: self-resonance at or above F_SR_MIN.
    return r["f_r_GHz"] >= m.F_SR_MIN / 1e9


COMPONENTS = {
    "inductor": dict(
        module="bo_inductor",
        npz="zdif.npz",
        metrics=inductor_metrics,
        # objectives in the order of REF_POINT: (y axis of figure 1, x axis of figure 1)
        y=("Q_ft", r"$Q(\omega_d)$"),
        x=("L_ft_nH", r"$L(\omega_d)$ (nH)"),
        hv_unit=r"$Q \cdot$ nH",
        # constraints: (label, marker, test that is True when the design VIOLATES it)
        constraints=[(lambda m: t("infeasible") + rf" ($f_r < {m.F_SR_MIN / 1e9:g}$ GHz)", "x",
                      lambda m, r: r["f_r_GHz"] < m.F_SR_MIN / 1e9)],
        curves=inductor_curves,
        curve_axes=[r"$Q(f)$", r"$L(f)$ (nH)"],
        curve_label=lambda r: (rf"$d_{{out}}$={r['d_out']:.0f}, $w$={r['width']:.1f}, "
                               rf"$s$={r['spacing']:.1f}, $N$={r['N']}"),
        k_line=None,
        suffix="",
        sweep=False,
        float_cols=("d_out", "width", "spacing"),
        axis_note=at_f_t,
        shown=below_f_r,
        vline=lambda m: m.F_T / 1e9,
        curve_mask=lambda f, r: f < r["f_r_GHz"] * 1e9,
        # L(f) blows up approaching f_r: show up to 3 times the largest L(f_t) of the front
        curve_ylim=lambda front: {1: (0, 3 * max(r["L_ft_nH"] for r in front))},
    ),
    "transformer": dict(
        module="bo_transformer",
        npz="zd.npz",
        metrics=transformer_metrics,
        y=("Gmax_ft", r"$G_{\max}(\omega_d)$"),
        x=("L1_ft_nH", r"$L_1(\omega_d)$ (nH)"),
        hv_unit="nH",
        constraints=[(lambda m: t("infeasible") + rf" ($f_r < {m.F_SR_MIN / 1e9:g}$ GHz)", "x",
                      lambda m, r: r["f_r_GHz"] < m.F_SR_MIN / 1e9),
                     (lambda m: t("infeasible") + rf" ($k < {m.K_MIN:g}$)", "^",
                      lambda m, r: r["k_ft"] < m.K_MIN)],
        curves=transformer_curves,
        curve_axes=[r"$G_{\max}(f)$", r"$L_1(f)$ (nH)", r"$k(f)$"],
        curve_label=lambda r: (rf"$d_{{out}}$={r['d_out']:.0f}, $w$={r['width']:.1f}, "
                               rf"$s$={r['spacing']:.1f}, $N_1$={r['N1']}, $N_2$={r['N2']}"),
        k_line=2,                     # index of the k(f) panel, gets the K_MIN line
        suffix="_transformer",
        sweep=True,
        float_cols=("d_out", "width", "spacing"),
        axis_note=at_f_t,
        shown=below_f_r,
        vline=lambda m: m.F_T / 1e9,
        curve_mask=lambda f, r: f < r["f_r_GHz"] * 1e9,
        curve_ylim=lambda front: {1: (0, 3 * max(r["L1_ft_nH"] for r in front))},
    ),
    "tcoil": dict(
        module="bo_tcoil",
        npz="y.npz",
        metrics=tcoil_metrics,
        y=("BW_GHz", None),
        x=("RL_dB", None),
        hv_unit=r"GHz $\cdot$ dB",
        constraints=[],               # only geometric constraints, every evaluation is feasible
        curves=tcoil_curves,
        curve_axes=[None, r"$|H|$ (dB)"],
        curve_label=lambda r: rf"$d_{{out}}$={r['diameter']:.0f}, $w$={r['width']:.1f}, $s$={r['space']:.1f}"
                              + (rf", $C_B$={r['C_B_fF']:.1f} fF" if r["C_B_fF"] > 0 else ""),
        k_line=None,
        suffix="_tcoil",
        sweep=False,
        float_cols=("diameter", "width", "space"),
        axis_note=lambda m: "",
        shown=lambda m, r: True,
        vline=lambda m: m.F_SPEC / 1e9,   # the return loss is read up to F_SPEC
        curve_mask=lambda f, r: np.ones(len(f), dtype=bool),
        curve_ylim=lambda front: {1: (-15, 3)},
        curve_hlines={1: -3.0},           # the bandwidth is read where |H| drops 3 dB
    ),
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def load(component, results=None):
    # Read evals.csv of the component, keep the successful evaluations with saved
    # impedances, recompute their metrics with the current settings (so they match even
    # if F_T changed after the run wrote them), convert the columns to numbers and mark
    # which constraints each design violates.
    # results: folder of the run. If None, the RESULTS_DIR of the optimization script.
    # The figures are saved in that same folder.
    spec = COMPONENTS[component]
    mod = importlib.import_module(spec["module"])
    if results is not None:
        mod.RESULTS_DIR = Path(results)
    path = mod.RESULTS_DIR / "evals.csv"
    if not path.exists():
        print(f"{path} not found")
        return mod, []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        # sim_dir is relative to where the run was launched (e.g. results_v3/sim_003); take
        # only the sim_XXX name, so the folder can be renamed or moved.
        r["sim_dir"] = str(mod.RESULTS_DIR / Path(r["sim_dir"]).name)
    rows = [r for r in rows if r["status"] == "ok" and (Path(r["sim_dir"]) / spec["npz"]).exists()]
    for r in rows:
        r.update(spec["metrics"](mod, r))
        for k in ("iter", "N", "N1", "N2"):
            if k in r:
                r[k] = int(r[k])
        for k in spec["float_cols"]:
            r[k] = float(r[k])
        r["violated"] = [i for i, (_, _, bad) in enumerate(spec["constraints"]) if bad(mod, r)]
        r["feasible"] = not r["violated"]
    return mod, rows


def pareto_mask(Y):
    # True for the non-dominated rows of Y (both columns maximized). Row i is dominated
    # if some other row is at least as good in both columns and strictly better in one.
    mask = np.ones(len(Y), dtype=bool)
    for i, y in enumerate(Y):
        dominated = np.all(Y >= y, axis=1) & np.any(Y > y, axis=1)
        mask[i] = not dominated.any()
    return mask


def hypervolume_2d(Y, ref):
    # Area dominated by the points Y (maximization) and bounded below by ref. Only points
    # better than ref in both objectives count; along their front, sorted by decreasing
    # first objective, the second one increases, and each point adds a rectangle of
    # width (first - ref) and height its step in the second objective.
    Y = Y[np.all(Y > ref, axis=1)]
    if len(Y) == 0:
        return 0.0
    Y = Y[pareto_mask(Y)]
    Y = Y[np.argsort(-Y[:, 0])]
    hv, prev = 0.0, ref[1]
    for a, b in Y:
        hv += (a - ref[0]) * (b - prev)
        prev = b
    return hv


def save(fig, mod, name):
    # Save the figure as RESULTS_DIR/<name>.pdf (if SAVE), cropped to its content.
    if SAVE:
        fig.savefig(mod.RESULTS_DIR / f"{name}.pdf", bbox_inches="tight")


# ---------------------------------------------------------------------------
# Transformer sweep (figure 0)
# ---------------------------------------------------------------------------

def sweep_metrics(bt, rows):
    # Metrics of every design at each candidate working frequency, recomputed from Zd.
    # Returns {f_t: list of metric dicts (same order as rows)}.
    return {f_t: [bt.extract_metrics(*bt.load_zd(r["sim_dir"]), f_t=f_t) for r in rows]
            for f_t in F_T_CANDIDATES}


def sweep_table(rows, sweep):
    # For each candidate f_t: how many designs keep f_r >= 2 f_t, the range of k, G_max
    # and L1 among them, and how many also pass each candidate K_MIN.
    print(f"\nSweep: {len(rows)} designs. For each candidate f_d, designs with f_r >= 2 f_d:")
    head = f"{'f_d GHz':>8}{'f_r>=2f_d':>11}{'k min-max':>14}{'Gmax min-max':>15}{'L1 nH min-max':>16}"
    head += "".join(f"{'k>=' + format(k, 'g'):>8}" for k in K_CANDIDATES)
    print(head)
    for f_t, mets in sweep.items():
        ok = [m for m in mets if m["f_r_GHz"] >= 2 * f_t / 1e9]
        line = f"{f_t / 1e9:8.0f}{len(ok):11d}"
        if ok:
            k = [m["k_ft"] for m in ok]
            g = [m["Gmax_ft"] for m in ok]
            l1 = [m["L1_ft_nH"] for m in ok]
            line += f"{min(k):7.3f}-{max(k):5.3f}{min(g):8.3f}-{max(g):5.3f}{min(l1):9.3f}-{max(l1):5.3f}"
            line += "".join(f"{sum(v >= km for v in k):8d}" for km in K_CANDIDATES)
        print(line)
    print()


def plot_sweep(bt, rows, sweep):
    # 0. Sweep. (a) Self-resonance f_r = min(f_r1, f_r2) of every design vs d_out, one
    # marker per (N1, N2) pair; a design is usable at a candidate f_t if it lies above the
    # dashed line 2 f_t. (b) k(f_t) vs G_max(f_t) of the designs usable at each candidate
    # f_t: shows which K_MIN keeps enough designs and what G_max to expect.
    markers = dict(zip(bt.PAIRS, "o s ^ D v P X * h".split()))
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in rows:
        color = f"C{max(r['N1'], r['N2']) - 1}"
        axa.scatter(r["d_out"], r["f_r_GHz"], marker=markers[(r["N1"], r["N2"])],
                    facecolor="none" if r["f_r_censored"] else color, edgecolor=color, s=40)
    for j, f_t in enumerate(F_T_CANDIDATES):
        axa.axhline(2 * f_t / 1e9, color=f"C{j + 4}", ls="--", lw=1, label=rf"$2f_d$, $f_d$={f_t / 1e9:g} GHz")
    for pair, mk in markers.items():
        axa.scatter([], [], marker=mk, color="0.4", label=rf"$(N_1,N_2)=({pair[0]},{pair[1]})$")
    axa.set_xlabel(r"$d_{out}$ ($\mu$m)")
    axa.set_ylabel(r"$f_r=\min(f_{r,1}, f_{r,2})$ (GHz)")
    axa.legend(fontsize=6, ncol=2)
    for j, (f_t, mets) in enumerate(sweep.items()):
        ok = [m for m in mets if m["f_r_GHz"] >= 2 * f_t / 1e9]
        axb.scatter([m["Gmax_ft"] for m in ok], [m["k_ft"] for m in ok], color=f"C{j + 4}",
                    label=rf"$f_d$={f_t / 1e9:g} GHz ({len(ok)} {t('with')} $f_r\geq 2f_d$)")
    for km in K_CANDIDATES:
        axb.axhline(km, color="0.6", ls=":", lw=0.8)
    axb.set_xlabel(r"$G_{\max}(\omega_d)$")
    axb.set_ylabel(r"$k(\omega_d)$")
    axb.legend(fontsize=8)
    fig.tight_layout()
    save(fig, bt, "transformer_sweep")


# ---------------------------------------------------------------------------
# Figures 1-3
# ---------------------------------------------------------------------------

def main(component="inductor", results=None):
    spec = COMPONENTS[component]
    mod, rows = load(component, results)
    if not rows:
        print("no successful evaluations yet")
        return
    if spec["sweep"]:
        sweep = sweep_metrics(mod, rows)
        sweep_table(rows, sweep)
        plot_sweep(mod, rows, sweep)

    ycol, ylab = spec["y"]
    xcol, xlab = spec["x"]
    if component == "tcoil":
        ylab, xlab = t("bw"), t("rl")
    note = spec["axis_note"](mod)
    sfx = spec["suffix"]
    feas = [r for r in rows if r["feasible"]]
    Yf = np.array([[r[ycol], r[xcol]] for r in feas]).reshape(-1, 2)
    front = [r for r, m in zip(feas, pareto_mask(Yf)) if m] if len(feas) else []

    # 1. Objective space: every design in the (x, y) plane. Infeasible designs in grey,
    # with the marker of the first constraint they violate; feasible ones colored by
    # evaluation number (shows where the BO moves over time); the Pareto front as a red
    # staircase with circled points.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, (label, marker, _) in enumerate(spec["constraints"]):
        bad = [r for r in rows if r["violated"] and r["violated"][0] == i]
        style = dict(color="0.6") if marker == "x" else dict(facecolor="none", edgecolor="0.5")
        ax.scatter([r[xcol] for r in bad], [r[ycol] for r in bad], marker=marker,
                   label=label(mod), **style)
    sc = ax.scatter([r[xcol] for r in feas], [r[ycol] for r in feas],
                    c=[r["iter"] for r in feas], cmap="viridis", label=t("feasible"))
    if front:
        fr = sorted(front, key=lambda r: r[xcol])
        ax.step([r[xcol] for r in fr], [r[ycol] for r in fr], where="pre", color="C3", lw=1.2)
        ax.scatter([r[xcol] for r in fr], [r[ycol] for r in fr], s=80,
                   facecolor="none", edgecolor="C3", lw=1.5, label=t("front"))
    if feas:
        fig.colorbar(sc, ax=ax, label=t("evaluation"))
    # Axis limits from the designs selected by spec["shown"] (inductor, transformer: f_r >= 2 f_t).
    # Designs that resonate below or close to f_t have meaningless values there (negative or
    # huge): they fall outside the axes and are reported in a printed message.
    shown = [r for r in rows if spec["shown"](mod, r)] or [r for r in rows if r[xcol] > 0]
    n_out = 0
    if shown:
        xv, yv = np.array([r[xcol] for r in shown]), np.array([r[ycol] for r in shown])
        xpad, ypad = 0.08 * (np.ptp(xv) + 1e-3), 0.08 * (np.ptp(yv) + 1e-3)
        xlim = (max(xv.min() - xpad, 0), xv.max() + xpad)
        ylim = (max(yv.min() - ypad, 0), yv.max() + ypad)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        n_out = sum(not (xlim[0] <= r[xcol] <= xlim[1] and ylim[0] <= r[ycol] <= ylim[1]) for r in rows)
    ax.set_xlabel(xlab + note)
    ax.set_ylabel(ylab + note)
    ax.legend(fontsize=8)
    if n_out:
        print(f"{n_out} designs outside the axes of the objective space (f_r close to or below f_d)")
    save(fig, mod, "objective_space" + sfx)

    # 2. Hypervolume vs evaluation (feasible observed points only): after each evaluation k,
    # the hypervolume of the front of the first k designs, with the same REF_POINT as the
    # optimization. It never decreases; a plateau means the front stopped improving. The
    # dashed line marks the end of the initial design.
    rows_sorted = sorted(rows, key=lambda r: r["iter"])
    its, hvs = [], []
    for k in range(1, len(rows_sorted) + 1):
        sub = [r for r in rows_sorted[:k] if r["feasible"]]
        Y = np.array([[r[ycol], r[xcol]] for r in sub]).reshape(-1, 2)
        its.append(rows_sorted[k - 1]["iter"])
        hvs.append(hypervolume_2d(Y, np.array(mod.REF_POINT)))
    n_init = sum(r["phase"] == "init" for r in rows_sorted)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(its, hvs, "o-", ms=3)
    if any(r["phase"] == "bo" for r in rows_sorted):  # only once BO has started
        ax.axvline(n_init - 0.5, color="0.5", ls="--", lw=0.8)
        ax.text(n_init - 0.3, ax.get_ylim()[1] * 0.95, t("end_init"), fontsize=8, va="top")
    ax.set_xlabel(t("evaluation"))
    ax.set_ylabel(f"{t('hv')} ({spec['hv_unit']})")
    save(fig, mod, ("hypervolume_iterations" if not sfx else "hypervolume") + sfx)

    # 3. Curves vs frequency of the Pareto designs, from the saved impedances, drawn where
    # spec["curve_mask"] allows (inductor, transformer: below each design's f_r). The dashed
    # line is spec["vline"]: f_t for the inductor and the transformer, F_SPEC for the T-coil.
    if front:
        n = len(spec["curve_axes"])
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        picked = sorted(front, key=lambda r: r[xcol])
        if len(picked) > MAX_CURVES:  # evenly spaced along the front, ends included
            picked = [picked[i] for i in np.linspace(0, len(picked) - 1, MAX_CURVES).round().astype(int)]
        for r in picked:
            f, curves = spec["curves"](mod, r)
            below = spec["curve_mask"](f, r)
            for i, (ax, y) in enumerate(zip(axes, curves)):
                ax.plot(f[below] / 1e9, y[below], label=spec["curve_label"](r) if i == 0 else None)
        for ax, ylabel in zip(axes, spec["curve_axes"]):
            ax.axvline(spec["vline"](mod), color="0.5", ls="--", lw=0.8)
            ax.set_xlabel(t("freq"))
            ax.set_ylabel(ylabel if ylabel is not None else t("s11"))
        if spec["k_line"] is not None:
            axes[spec["k_line"]].axhline(mod.K_MIN, color="0.5", ls=":", lw=0.8)
        for i, level in spec.get("curve_hlines", {}).items():
            axes[i].axhline(level, color="0.5", ls=":", lw=0.8)
        axes[0].legend(fontsize=7)
        for i, lim in spec["curve_ylim"](front).items():
            axes[i].set_ylim(*lim)
        fig.tight_layout()
        save(fig, mod, "pareto_curves" + sfx)

    print(f"{component}{note.replace('$', '')}: {len(rows)} successful evaluations, "
          f"{len(feas)} feasible, {len(front)} on the front")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("component", nargs="?", default="inductor", choices=list(COMPONENTS))
    parser.add_argument("--results", default=None,
                        help="folder of the run (default: RESULTS_DIR of the optimization script)")
    args = parser.parse_args()
    main(args.component, args.results)