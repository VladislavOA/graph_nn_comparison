# When Is Simple Graph Convolution Enough?

Reproducibility repository for a comparison of Simple Graph Convolution (SGC), Graph
Convolutional Networks (GCN), and feature-only MLPs. The final analysis and results
interpretation are in [`report.md`](report.md); the project proposal is
[`proposal.pdf`](proposal.pdf).

## Reproducible run

Validated with Python 3.12.4, PyTorch 2.6.0, PyTorch Geometric 2.8.1, and CPU execution.
Create the environment and install the pinned direct dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the complete experiment pipeline with one command:

```powershell
.\.venv\Scripts\python.exe run_experiments.py
```

This executes [`final_gcn_sgc_stress_test.ipynb`](final_gcn_sgc_stress_test.ipynb)
from a clean kernel, saves the executed copy to `results/`, writes result CSVs to
`results/`, and regenerates report figures in `figures/`. The full CPU run is
computationally intensive (estimated at roughly 2–4 hours on the development
machine). Use `--dry-run` to inspect the command without starting the experiments:

```powershell
.\.venv\Scripts\python.exe run_experiments.py --dry-run
```

To browse or run selected sections interactively, open the final notebook in Jupyter
or VS Code. The earlier [`reproduce_gcn_vs_sgc.ipynb`](reproduce_gcn_vs_sgc.ipynb)
contains the public-split reproduction and depth/propagation ablations from the
midway milestone.

## Repository contents

| Path | Contents |
|---|---|
| `models.py` | PyG implementations of GCN, SGC, and MLP. |
| `reproduce_gcn_vs_sgc.ipynb` | Midway reproduction, public split, and ablations. |
| `final_gcn_sgc_stress_test.ipynb` | Fair tuning, random-split stress test, heterophily, and CSBM analysis. |
| `run_experiments.py` | One-command notebook execution and final figure generation. |
| `plot_results.py` | Rebuilds report figures and finite-seed-corrected variance summary from saved CSVs. |
| `results/` | CSV outputs; a full run also writes the executed notebook here. |
| `figures/` | Figures included in the final report. |
| `report.md` | Final report in a NeurIPS-style manuscript structure. |
| `requirements.txt` | Pinned direct runtime dependencies. |

PyTorch Geometric downloads Planetoid and heterophilous graph datasets to `data/` on
first use. The notebooks fix random seeds; CPU sparse operations and package builds
can still cause small platform-dependent numerical differences.

## Experiment outline

* Public Planetoid split: 60 validation-selected configurations each for GCN and SGC,
  followed by 10 initialization seeds for the selected settings.
* Random split study: 100 paired `train_rest` splits and 5 initialization seeds per
  model and split. This uses all nodes outside the 500-node validation and 1,000-node
  test sets for training; it is **not** the proposal's 20-labels-per-class split.
* Heterophily: Roman-empire and Amazon-ratings, each with 10 supplied splits and
  5 initialization seeds. GCN, MLP, SGC K=2, and feature-only SGC K=0 each receive
  30 validation candidates on split 0; selected settings are held fixed over the
  remaining evaluation. GCN/MLP tune four parameters, while SGC tunes weight decay
  only, so equal candidate counts are not equal compute or search capacity.
* Synthetic CSBM: a five-point edge-homophily sweep. Its class-conditional features
  are highly predictive, so the feature-only models reach ceiling accuracy; interpret
  this as a pipeline sanity check, not as evidence for graph utility.

## Latest rerun results

These are from the current saved CSVs and the user's latest completed notebook run.
Public-split and `train_rest` accuracy is mean ± standard deviation in percent;
`train_rest` differences are paired GCN−SGC values in percentage points.

| Dataset | Public GCN tuned | Public SGC K=2 | `train_rest` GCN | `train_rest` SGC K=2 | Paired difference |
|---|---:|---:|---:|---:|---:|
| Cora | 82.53 ± 0.73 | 81.18 ± 0.04 | 84.00 ± 1.98 | 86.45 ± 1.09 | −2.45 ± 1.64 |
| CiteSeer | 71.22 ± 0.92 | 72.00 ± 0.00 | 74.73 ± 1.24 | 72.05 ± 1.69 | +2.68 ± 1.02 |
| PubMed | 78.59 ± 0.75 | 78.90 ± 0.00 | 85.32 ± 0.92 | 83.28 ± 1.06 | +2.04 ± 0.76 |

On Roman-empire, MLP reaches 25.07%, SGC K=0 24.65%, SGC K=2 21.14%, and GCN
16.78%; there is no evidence of a benefit from propagation in this run. All tested
models on Amazon-ratings are at its 36.79% majority-class baseline. In the CSBM
sweep, SGC K=0 scores 100% and MLP is near 99–100%, so that experiment cannot
isolate graph utility. See the [full report](report.md) for confidence intervals,
variance estimates, and interpretation.

## References and implementation provenance

The experiments use PyTorch Geometric's dataset loaders and `GCNConv`/`SGConv`
operators. Model/training code in this repository is our implementation, informed by
Kipf & Welling (2017) and Wu et al. (2019); external training code is not vendored.
Specific cited repository revisions and protocol discrepancies are documented in
[`report.md`](report.md).
