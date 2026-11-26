# When Is Simple Graph Convolution Enough? A Reproduction and Stress Test of SGC versus GCN

**Vladislav Osetrov and Danis Abdulov**
**Final project report — Week 15, December 3, 2026**

## Abstract

Simple Graph Convolution (SGC) precomputes normalized graph propagation and then
fits a linear classifier. We compare it with a two-layer Graph Convolutional
Network (GCN) across standard citation splits, 100 paired `train_rest` splits,
two heterophilous benchmarks, and a contextual stochastic block model (CSBM).
After validation tuning, GCN leads SGC by 1.35 percentage points on Cora, while
SGC leads by 0.78 on CiteSeer and 0.31 on PubMed. On `train_rest`, SGC leads by
2.45 points on Cora, but GCN leads by 2.68 on CiteSeer and 2.04 on PubMed; all
paired bootstrap intervals exclude zero. Under equal-trial (but not equal-compute) validation searches
on the heterophily benchmarks, MLP is strongest on Roman-empire (25.07%), ahead
of feature-only SGC \(K=0\) (24.65%) and propagated SGC \(K=2\) (21.14%). All
models reach Amazon-ratings’ 36.79% majority-class baseline. In the CSBM, the
feature-only controls are near ceiling, preventing causal conclusions about
propagation. These results support conditional model selection, not a universal
claim that SGC or GCN dominates.

## 1. Introduction

The two-layer GCN of Kipf and Welling [1] applies normalized adjacency propagation
between learned transformations and nonlinear activations. Wu et al. [2] showed
that removing intermediate nonlinearities allows the propagation operators to
collapse into a fixed low-pass filter followed by multinomial logistic regression:

\[
Z_{\mathrm{SGC}} = \hat{A}^{K}X\Theta,\qquad
\hat{A}=\tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2}.
\]

This separation of graph preprocessing and classifier fitting makes SGC
computationally attractive. Its reported near-parity with GCN on citation
benchmarks motivates the “first model to try” recommendation. That conclusion
may depend on label availability, the data split, hyperparameter selection, and
whether edges connect nodes with similar labels.

We ask four questions. (1) Can the original public-split comparison be reproduced?
(2) Is a model gap stable over paired random splits? (3) Does SGC’s CiteSeer
advantage persist after giving both methods a fixed validation-tuning budget?
(4) How do propagation-based models compare with an MLP on heterophilous data?
The proposed final stage also includes a controlled contextual stochastic block
model (CSBM) sweep. We report that result, but qualify its interpretation because
the features make labels nearly trivial to classify.

## 2. Experimental setup

### 2.1 Datasets and splits

The homophilous benchmarks are the Planetoid Cora, CiteSeer, and PubMed datasets
[3]. Their standard public splits contain 20 training nodes per class, 500
validation nodes, and 1,000 test nodes. The heterophilous benchmarks are
Roman-empire and Amazon-ratings from the 10 fixed splits distributed with
PyTorch Geometric’s `HeterophilousGraphDataset` loader [4, 5]. We report edge
homophily, the fraction of edges whose endpoints share a label.

| Dataset | Nodes | Edges | Features | Classes | Edge homophily |
|---|---:|---:|---:|---:|---:|
| Cora | 2,708 | 5,278 | 1,433 | 7 | 0.810 |
| CiteSeer | 3,327 | 4,552 | 3,703 | 6 | 0.736 |
| PubMed | 19,717 | 44,324 | 500 | 3 | 0.802 |
| Roman-empire | 22,662 | 65,854 | 300 | 18 | 0.047 |
| Amazon-ratings | 24,492 | 186,100 | 300 | 5 | 0.380 |

### 2.2 Models and training

Our PyTorch Geometric implementation includes a two-layer GCN, SGC, and a
two-layer feature-only MLP. SGC \(K=0\) means zero propagation steps: it still
uses the full node-feature matrix and is a linear classifier. GCN and MLP use
Adam with first-layer-only weight decay. Early stopping now counts 10 consecutive
validation-loss non-improvements, and the checkpoint with the best validation
accuracy is restored. SGC uses Adam with learning rate 0.2 and 100 fixed epochs.
All reported evaluation is on test nodes, not validation nodes.

The final public-split tuning uses 60 configurations per model and dataset.
GCN’s search varies learning rate, first-layer weight decay, dropout, and hidden
width; SGC’s varies weight decay. Selection uses validation accuracy. The winning
models are evaluated over 10 initialization seeds. This matches the number of
candidate configurations, not the compute cost or dimensionality of the search.

On each heterophilous dataset, we independently tune GCN, MLP, SGC \(K=2\), and
feature-only SGC \(K=0\) with 30 validation candidates each on split 0, then hold
the selected settings fixed over all 10 supplied splits and five initializations
per split. GCN and MLP searches vary learning rate, weight decay, dropout, and
hidden width; each SGC search varies weight decay only. Equal trial counts
therefore do not imply equal compute or search capacity. These are validation
selected settings from one split, not nested cross-validation.

### 2.3 Random-split stress test and statistical analysis

The stored 100-split experiment uses PyG `RandomNodeSplit(split='train_rest')`:
500 validation and 1,000 test nodes are held out, and **every other node is used
for training**. This gives 1,208 training nodes on Cora, 1,827 on CiteSeer, and
18,217 on PubMed—far more than the standard 20-per-class public training sets.
We use the public-split validation-selected hyperparameters, unchanged, on each
random split. Each paired split is evaluated with five initialization seeds per
model. Thus, these results measure a larger-training-set stress regime; they do
not directly estimate split noise under the proposal’s 20-labels-per-class
protocol.

For split \(s\), the paired difference is
\(\delta_s=\mathrm{acc}_{\mathrm{GCN},s}-\mathrm{acc}_{\mathrm{SGC},s}\).
We report a 10,000-resample percentile bootstrap interval over the 100 split-level
differences and a two-sided Wilcoxon signed-rank test. Variance shares estimate
the between-split component after subtracting the finite five-seed contribution
from the observed variance of split means; the remaining within-split component
is initialization variance.

Heterophily model means and standard deviations are over 50 split/seed
evaluations. The SGC propagation-degree and GCN depth ablations use five seeds
on split 0; the SGC degree ablation holds the independently tuned \(K=2\) weight
decay fixed.

## 3. Results

### 3.1 Historical midway public-split reproduction

The midway reproduction used 10 initializations and the standard Planetoid
splits. All results are within one percentage point of the cited paper values
[1, 2].
The public-split findings remain consistent with approximate GCN–SGC parity.

| Dataset | GCN paper | SGC paper | Our GCN | Our SGC \(K=2\) | MLP | SGC \(K=0\) | SGC speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cora | 81.5 | \(81.0\pm0.0\) | \(80.7\pm0.8\) | \(81.0\pm0.0\) | \(48.1\pm14.1\) | 59.9 | \(25.2\times\) |
| CiteSeer | 70.3 | \(71.9\pm0.1\) | \(70.5\pm0.7\) | \(72.3\pm0.1\) | \(54.2\pm2.4\) | 61.4 | \(16.4\times\) |
| PubMed | 79.0 | \(78.9\pm0.0\) | \(78.3\pm0.4\) | \(78.8\pm0.0\) | \(63.2\pm15.9\) | 73.3 | \(18.1\times\) |

Accuracy is in percent; our entries are mean ± standard deviation across
initialization seeds. Removing propagation substantially reduces accuracy in the
midway ablations, confirming that the graph contributes useful signal on these
homophilous public splits.

### 3.2 Historical propagation-degree and depth ablations

The midway ablation varied SGC propagation degree \(K\) and GCN depth \(L\) on
the public splits (five seeds). SGC peaks at a moderate/high propagation order;
the best order is not universal. The GCN peaks at two layers in all three
datasets, with deeper networks especially harmful on CiteSeer.

| Dataset | SGC \(K=0\) | \(K=1\) | \(K=2\) | \(K=4\) | \(K=8\) |
|---|---:|---:|---:|---:|---:|
| Cora | 59.8 | 77.1 | 81.1 | **81.6** | 80.6 |
| CiteSeer | 61.4 | 71.1 | 72.3 | 72.5 | **72.9** |
| PubMed | 73.3 | 76.9 | 78.8 | **79.5** | 76.8 |

| Dataset | GCN \(L=1\) | \(L=2\) | \(L=3\) | \(L=4\) |
|---|---:|---:|---:|---:|
| Cora | 76.7 | **80.9** | 76.0 | 72.1 |
| CiteSeer | 68.7 | **70.2** | 62.3 | 46.9 |
| PubMed | 74.5 | **78.4** | 75.3 | 73.4 |

All entries are test accuracy (%). The drop in deeper GCNs is compatible with
optimization/overfitting effects, but these measurements do not separate those
causes from oversmoothing.

### 3.3 Equal-trial public validation tuning

After tuning, GCN leads on Cora by 1.35 percentage points, while SGC leads on
CiteSeer by 0.78 and PubMed by 0.31. These are descriptive differences; no
paired significance test was performed for the 10-seed public-split comparison.

| Dataset | GCN default | GCN tuned | SGC tuned \(K=2\) | SGC−GCN |
|---|---:|---:|---:|---:|
| Cora | \(81.65\pm1.27\) | \(82.53\pm0.73\) | \(81.18\pm0.04\) | \(-1.35\) |
| CiteSeer | \(71.07\pm0.86\) | \(71.22\pm0.92\) | \(72.00\pm0.00\) | \(+0.78\) |
| PubMed | \(78.74\pm0.40\) | \(78.59\pm0.75\) | \(78.90\pm0.00\) | \(+0.31\) |

Accuracy is mean ± sample standard deviation over 10 initialization seeds;
differences are in percentage points.
The prior midway random-split result for CiteSeer used the fixed paper-recipe
weight decay \(5\times10^{-3}\) and reported a severe SGC collapse. The final
validation search selected a much smaller value and removes that collapse in the
stored random-split runs. This sensitivity is a substantive protocol finding:
the earlier extreme result should not be treated as an intrinsic limitation of SGC.

### 3.4 Paired `train_rest` random-split stress test

| Dataset | GCN | SGC \(K=2\) | \(\Delta\) (GCN−SGC) | 95% bootstrap CI | Wilcoxon \(p\) | GCN split variance share |
|---|---:|---:|---:|---:|---:|---:|
| Cora | \(84.00\pm1.98\) | \(86.45\pm1.09\) | \(-2.45\pm1.64\) | \([-2.78,-2.13]\) | \(4.96\times10^{-18}\) | 35.2% |
| CiteSeer | \(74.73\pm1.24\) | \(72.05\pm1.69\) | \(+2.68\pm1.02\) | \([+2.48,+2.88]\) | \(3.90\times10^{-18}\) | 88.1% |
| PubMed | \(85.32\pm0.92\) | \(83.28\pm1.06\) | \(+2.04\pm0.76\) | \([+1.89,+2.19]\) | \(3.90\times10^{-18}\) | 82.0% |

The model columns show mean ± standard deviation across 100 split means; each
split mean averages five initializations. The \(\Delta\) column shows mean ±
standard deviation of the 100 paired split differences. CIs are in percentage
points. The tests reject zero paired difference for all three datasets, but the
direction is not uniform: SGC is better on Cora, whereas GCN is better on
CiteSeer and PubMed. The direction reversal rules out a blanket “GCN always wins
with more labels” conclusion. These results use the `train_rest` regime and do
not estimate uncertainty under a matched 20-labels-per-class protocol.

The estimated split contribution varies substantially by dataset (35.2–88.1%);
it should not be conflated with uncertainty under the proposal’s matched-label
split. Figure 1 visualizes the paired differences and corrected variance estimates.

![Paired differences and GCN variance components on 100 train-rest splits.](figures/fig3_split_variance.png)

**Figure 1:** Split-level paired accuracy differences (left); estimated GCN
between-split and within-split initialization variance shares (right).

### 3.5 Heterophilous graphs and homophily

| Dataset | \(h\) | GCN | SGC \(K=2\) | SGC \(K=0\) | MLP |
|---|---:|---:|---:|---:|---:|
| Roman-empire | 0.047 | \(16.78\pm2.04\) | \(21.14\pm0.35\) | \(24.65\pm0.18\) | \(25.07\pm2.87\) |
| Amazon-ratings | 0.380 | \(36.79\pm0.01\) | \(36.79\pm0.00\) | \(36.79\pm0.00\) | \(36.79\pm0.00\) |

Accuracy is mean ± standard deviation over 10 supplied splits and five seeds.
On Roman-empire, MLP is the strongest of these models; feature-only SGC \(K=0\)
is close, while propagating twice reduces accuracy to \(21.14\%\). In the
split-0 degree ablation, SGC accuracy declines from 24.43% at \(K=0\) to 19.18%
at \(K=8\). Here, graph propagation does not improve on the feature-only
baseline. This is a result for the tested setup, not a general claim about
heterophilous graphs.

Amazon-ratings is a failure case for interpretation rather than a meaningful
architecture comparison. Its largest class is 36.79% of all nodes; every tested
model is effectively at that majority-class baseline, with the SGC values
identical across \(K\). These scores indicate model collapse/underfitting and
provide no evidence that the architectures are equally effective. Its
validation-selected SGC weight decay was \(7.41\times10^{-3}\), selected on split
0 only; optimization and class-imbalance diagnostics are required before drawing
conclusions from this benchmark.

Across the five real datasets, the historic public-split citation results show
substantial graph-model gains over MLP, while the latest heterophily experiment
shows no meaningful separation on Amazon-ratings and no gain from propagation
on Roman-empire. Figure 2 includes the feature-only control. These comparisons
are descriptive: the datasets differ in features, class balance, label rates,
and size, so the apparent relationship with \(h\) is not causal.

![Observed graph benefit relative to MLP as a function of edge homophily.](figures/fig4_homophily_trend.png)

**Figure 2:** Test accuracy minus MLP. Triangles mark SGC \(K=0\) (feature-only)
for the heterophilous datasets. On Roman-empire, \(K=0\) is close to MLP and
\(K=2\) is below it; these results show no benefit from propagation.

### 3.6 Synthetic CSBM sweep

| Target \(h\) | GCN | SGC \(K=2\) | SGC \(K=0\) | MLP |
|---:|---:|---:|---:|---:|
| 0.1 | 72.66 | 72.14 | 100.00 | 99.29 |
| 0.3 | 78.89 | 79.06 | 100.00 | 99.71 |
| 0.5 | 91.97 | 93.60 | 100.00 | 99.43 |
| 0.7 | 98.63 | 98.89 | 100.00 | 99.77 |
| 0.9 | 99.34 | 99.91 | 100.00 | 99.66 |

These are mean test accuracies over five generated graphs; standard deviations
are recorded in `results/csbm_homophily_sweep.csv`. The experiment holds node and
feature dimensions fixed and varies edge homophily, but the class-conditional
feature means are so informative that a feature-only linear classifier reaches
100% and the MLP is near ceiling at every setting. This implementation therefore
does **not** isolate the marginal benefit of graph structure, nor validate the
hypothesis that SGC degrades as \(h\) falls. Figure 3 is included as a
reproducibility/diagnostic result, not as evidence for the paper’s central claim.
The CSBM should be recalibrated to a non-ceiling feature signal before a
confirmatory synthetic analysis.

![Synthetic CSBM sweep; feature-only models are already at ceiling.](figures/fig5_csbm_sweep.png)

**Figure 3:** Test accuracy by target edge homophily for the current CSBM
generator. The high MLP and \(K=0\) scores are a key limitation of this setup.

## 4. Discussion

On the canonical citation split, the tuned models remain in the reported
accuracy range, but are not uniformly within a fraction of a point: GCN leads
on Cora by 1.35 points, while SGC leads on CiteSeer by 0.78 and PubMed by 0.31.
This supports SGC as a competitive, simpler baseline, not a universal winner.
Our results do not establish that SGC is faster by a particular factor in every
setting; the reported midway timing gains depend on hardware, caching, and
implementation.

The larger-label `train_rest` stress study qualifies that recommendation.
Paired differences are statistically detectable, yet differ in sign across
datasets: SGC leads on Cora by 2.45 points, while GCN leads on CiteSeer and
PubMed by 2.68 and 2.04 points. This is consistent with model utility depending
on the dataset and training regime, not just the nominal architecture. However,
the split protocol differs from the proposal and from the public Planetoid split.
It does not answer whether the published 1.6-point CiteSeer SGC advantage is
distinguishable from split noise when each random split has exactly 20 labels
per class.

The heterophily results argue against using edge homophily alone as a model
selector. On Roman-empire, the MLP slightly exceeds feature-only SGC and both
outperform propagated SGC \(K=2\); the data show no gain from graph propagation
in this setup. Amazon-ratings predictions remain at the majority baseline and
do not support an architecture comparison. Feature quality, class imbalance,
label rate, and model optimization jointly affect these outcomes. The synthetic
sweep has a separate design issue: its feature signal is so strong that graph
effects are masked.

### Limitations and protocol discrepancies

1. **Random split size:** The completed 100-split results use `train_rest`, not
   the proposal’s fixed 20-labels-per-class split. Treat them as a separate
   larger-training-set stress test.
2. **Tuning scope:** Public-split tuning uses one validation split and 60
   candidate configurations per model. Heterophily tuning uses 30 candidates
   per model on split 0, and the selected settings are held fixed over the 10
   supplied splits. GCN and MLP search four hyperparameters while SGC searches
   weight decay only, so equal trial counts are not equal compute or search
   capacity. Heterophily selection on one split is not nested cross-validation.
3. **Variance estimator:** The split share corrects the observed variance of
   five-seed split means by subtracting estimated within-split variance divided
   by five. It is an estimator, not a fully nested study of training-set,
   validation-set, and initialization uncertainty.
4. **Amazon-ratings:** All models land at the majority-class baseline, so
   architecture comparisons are not informative until optimization and
   prediction distributions are checked.
5. **Synthetic features:** The CSBM feature-only controls reach ceiling. A
   calibrated feature-SNR sweep, ideally combined with a matched low-label-rate
   regime, is needed before interpreting the homophily trend causally.
6. **Cross-dataset trend:** Five benchmark graphs are not a controlled
   intervention on homophily. Feature dimensions, label rates, class counts, and
   graph sizes differ.
7. **Dependency version:** The midway materials cite PyTorch Geometric 2.6.0,
   while the saved final notebook was executed with PyTorch Geometric 2.8.1.
   The final `requirements.txt` pins 2.8.1 to match the recorded final outputs.

We also correct a claim in the midway report: its preliminary `train_rest`
table used the fixed CiteSeer SGC weight decay and showed a severe optimization
failure. The final CSVs use the validation-selected weight decay from the
60-trial public-split search. They show 72.05% SGC rather than the earlier
24.5%, and a paired GCN advantage of 2.68 rather than 50.63 points. The earlier
value is retained here only as a documented sensitivity result, not as the final
estimate.

## 5. Conclusion

SGC remains competitive with a two-layer GCN on public citation splits after
validation tuning, but relative performance changes across datasets and split
regimes. In the stored 100-split `train_rest` study, SGC leads on Cora while GCN
leads on CiteSeer and PubMed. Roman-empire shows no benefit from propagation
over the feature-only control, Amazon-ratings remains at a majority-class
baseline, and the current CSBM is feature-dominated. The defensible conclusion
is conditional: SGC is a strong, simple baseline on homophilous citation tasks,
but model choice should be validated under the intended label budget and data
distribution.
Matched-label random splits, per-split diagnostics, and a non-ceiling synthetic
feature regime are required to settle the proposal’s remaining causal and
split-noise questions.

## Reproducibility

The model definitions are in `models.py`; the final experiment notebook is
`final_gcn_sgc_stress_test.ipynb`. Run the full pipeline with the pinned
dependencies using `python run_experiments.py`; it executes a fresh notebook
kernel and regenerates the CSVs and figures. The development environment was
Python 3.12.4, PyTorch 2.6.0, and PyTorch Geometric 2.8.1, with CPU execution.
See `README.md` for setup, outputs, and runtime guidance.

## References

[1] T. N. Kipf and M. Welling. Semi-Supervised Classification with Graph
Convolutional Networks. *International Conference on Learning Representations*,
2017.

[2] F. Wu, A. Souza, T. Zhang, C. Fifty, T. Yu, and K. Weinberger. Simplifying
Graph Convolutional Networks. *International Conference on Machine Learning*,
2019.

[3] Z. Yang, W. Cohen, and R. Salakhutdinov. Revisiting Semi-Supervised Learning
with Graph Embeddings. *International Conference on Machine Learning*, 2016.

[4] N. Platonov, D. Kuznedelev, and others. A Critical Look at the Evaluation of
GNNs under Heterophily: Are We Really Making Progress? *International Conference
on Learning Representations*, 2023.

[5] M. Fey and J. E. Lenssen. Fast Graph Representation Learning with PyTorch
Geometric. *ICML Workshop on Representation Learning on Graphs and Manifolds*,
2019. PyTorch Geometric runtime used here: 2.8.1.

Implementation references: `tkipf/gcn` (commit `39a4089`) for the cited GCN
training conventions and `Tiiiger/SGC` (commit `2c7a272`) for SGC’s Adam
learning-rate and weight-decay protocol. The project implements the models and
training loops locally; the repositories are cited as methodological references,
not bundled source code.
