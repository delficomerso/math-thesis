# Gaussian Processes and Bayesian Optimization (thesis code)

**Author** Delfina Belén Comerso Salzer

Notebooks and code of my undergraduate thesis in Mathematics at the University of Buenos Aires (UBA), on Gaussian processes and Bayesian optimization. The folders are the following.

- `gaussian_processes` covers the prior and its mean and covariance functions, conditioning on exact and noisy observations, hyperparameter selection and averaging, and the continuity and global maximum of the sample paths.
- `bayesian_optimization` covers decision theory for optimization, the utility functions (simple, global and cumulative reward, information gain) and the policies built from them, such as expected improvement, knowledge gradient and the batch and constrained versions.
- `multiobjective_optimization` covers Pareto optimality and the hypervolume, joint Gaussian processes for several outputs, and the expected hypervolume improvement with exact and noisy observations.
- `applications` applies the previous three to test functions. Himmelblau and Rosenbrock for Gaussian process regression and single-objective optimization, and Branin–Currin for the multi-objective case.
- `rf_application` is the real application, the multi-objective optimization of three passive components on IHP SG13G2.

## Environment

Everything runs in the single environment `.venv` (Python 3.12), built from `requirements.txt`. The notebooks use the kernel of that environment. To build it from scratch, run these two commands from `opti_bayesiana`.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The versions that matter for `rf_application` are gsim 0.7.0 and gdsfactory 9.49.0.

## rf_application

Multi-objective Bayesian optimization of a symmetric inductor, a stacked transformer and a bridged T-coil on IHP SG13G2, with gdsfactory for the layout, gsim and Palace for the electromagnetic simulation, and BoTorch for the optimization.

```
rf_application/
├── geometry/
│   ├── rf_geometries.ipynb         the three components and their meshes
│   ├── gap_port_test.ipynb         gap port tests (inductor and transformer, cases A, B, C)
│   └── gap_test/                   saved results of those tests
└── optimization/
    ├── bo_inductor.py / .ipynb     optimization of the symmetric inductor
    ├── bo_transformer.py / .ipynb  optimization of the stacked transformer
    ├── bo_tcoil.py / .ipynb        optimization of the bridged T-coil
    ├── plot_results.py             figures and tables of a run
    ├── results_inductor/           saved runs (evals.csv and per-evaluation data)
    ├── results_transformer/
    ├── results_tcoil/
    ├── mesh_check_*/               meshes written by --mesh-only
    └── validation/
        ├── drc.py, drc_front.ipynb              DRC check of the Pareto fronts
        ├── numerical_error_study.ipynb          noise and mesh effect on the inductor
        └── results_drc/, results_error_study/   saved results of the two notebooks
```

### DRC check

`validation/drc.py` runs the DRC of the IHP PDK, so it needs a checkout of `IHP-Open-PDK` inside `opti_bayesiana`. To get it, run this command from `opti_bayesiana`.

```
git clone https://github.com/IHP-GmbH/IHP-Open-PDK.git
```

`drc.py` looks for the script `IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/tech/drc/run_drc.py` relative to its own location, so the folder has to be named `IHP-Open-PDK` and sit next to `rf_application`. The saved reports in `validation/results_drc` can be read without it.

### Running Palace

Every simulation is a Palace run. The default runner is local, which uses the Palace binary of your machine. Give its path with the `PALACE_EXECUTABLE` environment variable (or the `PALACE_EXECUTABLE` setting at the top of each `bo_*.py`). If neither is set, `./bin/palace` and then `palace` on the PATH are tried.

The thesis results were obtained with Palace v0.16.1-106-g61b1506e built without MUMPS. Local runs set the solver to `Default`, which exists in every Palace build. In the thesis the inductor and the transformer were run with `Default` and the T-coil with MUMPS. The local `Default` solver for the T-coil has not been checked against the saved results.

For reproducibility, the local runner is recommended, because it cannot be guaranteed that the cloud runner (`--runner cloud`) will always work.

### Saved results and reproducibility

The saved results are those of the thesis. They were obtained in October 2026 with the GDSFactory+ cloud solver as it was at that time. At that time the cloud runs were compared with local runs, which take much longer, and both gave the same results.

Because of this, the notebooks read the saved results by default.

- `gap_port_test.ipynb` reads the results in `geometry/gap_test`, which holds `port-S.csv` and `port_information.json` of each of the six cases. If a case folder does not have complete results, the notebook runs it locally.
- `numerical_error_study.ipynb` reads `validation/results_error_study/*.csv`. It only simulates if those files are missing.
- `drc_front.ipynb` reads the fronts in `results_inductor`, `results_transformer` and `results_tcoil` and writes the layouts and DRC reports in `validation/results_drc`. Files already there are reused.
- `bo_*.ipynb` explain each method and read the saved runs. They do not run Palace. The optional `RUN_MESH` switch only writes one mesh and is off by default.

To start an optimization from scratch, run it locally. The run stops at `MAX_EVALS` or `MAX_HOURS`, whichever comes first, and the limits can be changed with `--max-evals` and `--max-hours`. A stopped run continues from `evals.csv`.

### Usage

Run these commands from `rf_application/optimization/`, with the environment active.

```
python bo_inductor.py --mesh-only      # build and mesh the first point, no simulation
python bo_inductor.py                  # full run
python bo_transformer.py --init-only   # only the initial design
python bo_tcoil.py --max-hours 24      # change a limit
python plot_results.py tcoil           # figures of a run
```

Each script continues from the `evals.csv` of its `results_<component>` folder. To start from scratch without touching the saved thesis results, move or rename that folder first.

Copyright © 2026 Delfina Belén Comerso Salzer. All rights reserved.
