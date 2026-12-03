"""Design rule check (DRC) of the IHP SG13G2 PDK on gdsfactory components.

Runs the KLayout DRC deck of IHP-Open-PDK (run_drc.py) on a component and returns the
number of violations of each rule. The rules on the 5 nm drawing grid (names ending in
"_Offgrid") are reported apart, since they only ask for the vertices to be rounded to the
grid and do not change the geometry. snap_gds rounds every vertex of a GDS to that grid.

Requires the KLayout program (0.30.5 or newer) and a checkout of IHP-Open-PDK inside
opti_bayesiana (see RUN_DRC).
"""

import subprocess
import sys
from collections import Counter
from pathlib import Path

import klayout.db as kdb
import klayout.rdb as rdb

# This file is in opti_bayesiana/rf_application/optimization/validation, so parents[3] is
# opti_bayesiana, which contains IHP-Open-PDK.
RUN_DRC = (Path(__file__).resolve().parents[3]
           / "IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/tech/drc/run_drc.py")
GRID_UM = 0.005             # drawing grid of SG13G2 (rule 3.1)


def is_grid_rule(rule):
    return rule.endswith("_Offgrid")


def read_violations(lyrdb):
    # Number of violations of each rule in a KLayout report database (rules without
    # violations are left out).
    db = rdb.ReportDatabase("")
    db.load(str(lyrdb))
    counts = Counter()

    def walk(category):
        subs = list(category.each_sub_category())
        if subs:
            for sub in subs:
                walk(sub)
        elif category.num_items() > 0:
            counts[category.name()] += category.num_items()

    for category in db.each_category():
        walk(category)
    return counts


def run_drc_gds(gds, run_dir):
    # Runs the IHP DRC on a GDS file (without the density rules, which only make sense on a
    # full chip) and returns the violations per rule. The result is cached in run_dir.
    run_dir = Path(run_dir)
    reports = sorted(run_dir.glob("*_full.lyrdb")) or sorted(run_dir.glob("*.lyrdb"))
    if not reports:
        cmd = [sys.executable, str(RUN_DRC), f"--path={gds}", f"--run_dir={run_dir}", "--no_density"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        reports = sorted(run_dir.glob("*_full.lyrdb")) or sorted(run_dir.glob("*.lyrdb"))
        if not reports:
            raise RuntimeError(f"DRC produced no report for {gds}\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    return read_violations(reports[0])


def snap_gds(gds_in, gds_out, grid_um=GRID_UM):
    # Copy of a GDS with every vertex rounded to the drawing grid. The top cell is
    # flattened and each layer is snapped as a whole.
    layout = kdb.Layout()
    layout.read(str(gds_in))
    top = layout.top_cell()
    top.flatten(True)
    g = round(grid_um / layout.dbu)
    for li in layout.layer_indexes():
        shapes = top.shapes(li)
        if shapes.is_empty():
            continue
        region = kdb.Region(shapes).snapped(g, g)
        shapes.clear()
        shapes.insert(region)
    layout.write(str(gds_out))


def check_component(component, name, out_dir):
    # DRC of a component as drawn and after rounding its vertices to the grid.
    # Returns (violations as drawn, violations after snapping), each a Counter per rule.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gds = out_dir / f"{name}.gds"
    gds_snapped = out_dir / f"{name}_snapped.gds"
    if not gds.exists():
        component.write_gds(gds)
    if not gds_snapped.exists():
        snap_gds(gds, gds_snapped)
    return (run_drc_gds(gds, out_dir / name),
            run_drc_gds(gds_snapped, out_dir / f"{name}_snapped"))


def passes_drc(component, name, out_dir):
    # True if the component has no violations other than the grid rules, which are fixed
    # by snapping. Meant for checking a candidate before simulating it.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gds = out_dir / f"{name}.gds"
    component.write_gds(gds)
    drawn = run_drc_gds(gds, out_dir / name)
    return not any(not is_grid_rule(rule) for rule in drawn)
