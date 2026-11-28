# When Is Simple Graph Convolution Enough?

**Vladislav Osetrov and Danis Abdulov**

**Final project report — Week 15, December 3, 2026**

## Abstract

We compare Simple Graph Convolution (SGC), a two-layer Graph Convolutional
Network (GCN), and feature-only baselines on citation graphs, random splits,
heterophilous benchmarks, and a contextual stochastic block model (CSBM).
After validation tuning, public-split accuracy is close but not uniformly tied:
GCN leads on Cora by 1.35 percentage points, while SGC leads on CiteSeer and
PubMed by 0.78 and 0.31. Across 100 paired `train_rest` splits, SGC leads on
Cora by 2.45 points; GCN leads on CiteSeer and PubMed by 2.68 and 2.04.
On Roman-empire, feature-only SGC and an MLP outperform propagated SGC; all
tested Amazon-ratings models match the majority-class baseline. CSBM features
are near perfectly predictive, so that experiment cannot isolate graph utility.
Overall, SGC is a competitive simple baseline, not a universal substitute for
GCN; model choice depends on dataset and evaluation protocol.

## 1. Introduction

Graph convolution combines node features with graph structure. A two-layer GCN
learns transformations interleaved with normalized neighborhood aggregation
[1]. Simple Graph Convolution removes intermediate nonlinearities and collapses
propagation into a fixed preprocessing step followed by a linear classifier
[2]:

\[
Z_{\mathrm{SGC}}=\hat{A}^{K}X\Theta,\qquad
\hat{A}=\tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2}.
\]

This makes SGC computationally simple, and it has been reported to approach GCN
accuracy on citation benchmarks. We test how robust that comparison is to
validation tuning and data splits, and whether propagation helps on
heterophilous data. We also report a CSBM homophily sweep, with its limitations.

## 2. Experimental setup

We use Planetoid Cora, CiteSeer, and PubMed with their standard public splits
(20 training nodes per class, 500 validation nodes, 1,000 test nodes) [3].
Roman-empire and Amazon-ratings use the ten fixed splits from PyTorch Geometric’s
heterophilous benchmark loader [4, 5]. These datasets cover a broad range of
graph sizes and label homophily:

| Dataset | Nodes | Edges | Features | Classes | Edge homophily |
|---|---:|---:|---:|---:|---:|
| Cora | 2,708 | 5,278 | 1,433 | 7 | 0.810 |
| CiteSeer | 3,327 | 4,552 | 3,703 | 6 | 0.736 |
| PubMed | 19,717 | 44,324 | 500 | 3 | 0.802 |
| Roman-empire | 22,662 | 65,854 | 300 | 18 | 0.047 |
| Amazon-ratings | 24,492 | 186,100 | 300 | 5 | 0.380 |

We report edge homophily, the fraction of edges whose endpoints share a label.
It is a coarse graph statistic; it does not describe the information in node
features, label imbalance, or whether a particular architecture can exploit
other structural patterns. Consequently, we treat differences across these
datasets as descriptive rather than as an intervention on homophily.

Models are a two-layer GCN, SGC with \(K=2\), and a two-layer MLP that ignores
edges. SGC \(K=0\) is a feature-only linear classifier: it uses the full feature
matrix but performs no graph propagation. It is not a model with zero input
features. The GCN and MLP use Adam and first-layer-only weight decay. GCN
training applies dropout and early stopping after ten consecutive validation
loss non-improvements; from training, we restore the checkpoint with highest
validation accuracy. SGC uses Adam, learning rate 0.2, and 100 fixed epochs.
All model-selection metrics are computed on validation nodes; final accuracies
are computed on test nodes.

For each public citation dataset, we select among 60 validation configurations
for GCN and SGC, then evaluate the selected settings over ten initialization
seeds. GCN’s search varies learning rate, first-layer weight decay, dropout, and
hidden width; SGC’s search varies weight decay. The search dimensions and
per-trial costs differ, so equal trial counts do not imply equal compute or an
identical effective search budget. For each heterophilous dataset, 30
validation candidates are tested for each of GCN, MLP, SGC \(K=2\), and SGC
\(K=0\) on split 0; selected settings are evaluated on ten splits and five
seeds per split. GCN/MLP tune four parameters, whereas SGC tunes weight decay
only. This single-split selection is not nested cross-validation, and its
validation set is used to select hyperparameters before evaluation on the
provided test splits.

The stress test pairs GCN and SGC on 100 PyG `train_rest` splits, holding out
500 validation and 1,000 test nodes and training on all remaining nodes
(1,208/1,827/18,217 for Cora/CiteSeer/PubMed). Public-split tuned
hyperparameters are reused, with five initialization seeds per model and
split. We report paired GCN-minus-SGC differences, 10,000-resample percentile
bootstrap intervals, and two-sided Wilcoxon tests. This larger-label regime is
not the proposal’s matched 20-labels-per-class random split. Variance shares
estimate between-split variance after subtracting the five-seed contribution;
they are descriptive estimates, not a fully nested uncertainty analysis.
The split is shared by both models, so the comparison controls for which nodes
are assigned to test and validation. It does not control for all randomness:
the reported per-split averages still depend on five initialization seeds.
Confidence intervals summarize variation across the 100 paired splits, not
uncertainty in the dataset sample or tuning process.

## 3. Results

### Public citation splits

| Dataset | Default GCN | Tuned GCN | Tuned SGC \(K=2\) | GCN−SGC |
|---|---:|---:|---:|---:|
| Cora | \(81.65\pm1.27\) | \(82.53\pm0.73\) | \(81.18\pm0.04\) | \(+1.35\) |
| CiteSeer | \(71.07\pm0.86\) | \(71.22\pm0.92\) | \(72.00\pm0.00\) | \(-0.78\) |
| PubMed | \(78.74\pm0.40\) | \(78.59\pm0.75\) | \(78.90\pm0.00\) | \(-0.31\) |

Accuracy is mean ± standard deviation over ten seeds; differences are
percentage points. Tuning yields close but dataset-dependent results. Relative
to the default GCN, the selected GCN improves Cora by 0.88 points and CiteSeer
by 0.15, while PubMed changes by -0.15. SGC is numerically highest on CiteSeer
and PubMed; tuned GCN is highest on Cora. The SGC estimates have very small
across-seed variation for these selected hyperparameters, but that does not
imply certainty over data splits or tuning choices. We did not perform paired
significance tests on these ten-seed public-split runs.

The midway experiments also recorded propagation-degree and depth sweeps
(Appendix A). Those results show that deeper GCNs are not consistently better
and that the best SGC propagation order depends on dataset. They are useful
diagnostics but are not substituted for the final validation-tuned comparison:
they use a different experiment stage and limited seed counts.

### Paired random-split stress test

| Dataset | GCN | SGC \(K=2\) | GCN−SGC (95% CI) | Wilcoxon \(p\) | GCN split variance |
|---|---:|---:|---:|---:|---:|
| Cora | \(84.00\pm1.98\) | \(86.45\pm1.09\) | \(-2.45\;[-2.78,-2.13]\) | \(4.96\cdot10^{-18}\) | 35.2% |
| CiteSeer | \(74.73\pm1.24\) | \(72.05\pm1.69\) | \(+2.68\;[2.48,2.88]\) | \(3.90\cdot10^{-18}\) | 88.1% |
| PubMed | \(85.32\pm0.92\) | \(83.28\pm1.06\) | \(+2.04\;[1.89,2.19]\) | \(3.90\cdot10^{-18}\) | 82.0% |

Model values are mean ± standard deviation across 100 split means (each averages
five seeds); CIs are in percentage points. All paired tests reject zero
difference, but the sign reverses by dataset: SGC leads on Cora, GCN on
CiteSeer and PubMed. Split contributions to GCN variance also vary widely.
Neither result should be generalized to the proposal’s lower-label protocol.

The magnitude is also dataset-specific. SGC’s Cora lead is 2.45 points, whereas
the GCN leads on CiteSeer and PubMed are 2.68 and 2.04 points. The signs match
neither a universal SGC advantage nor a universal GCN advantage. Because the
public-split hyperparameters are reused rather than retuned within every
random split, these estimates compare the chosen public-split configurations
under changing train/test assignments; they do not compare each architecture
at its split-specific optimum. This design limits tuning on each test split but
may not represent the best achievable performance for either model.

The corrected variance decomposition adds context to the paired effects. The
estimated split component accounts for 35.2% of GCN variance on Cora, 88.1% on
CiteSeer, and 82.0% on PubMed after subtracting the finite-seed contribution.
This estimator assumes the five-seed variance adequately represents
initialization noise and truncates negative between-split estimates to zero.
It should be read as a diagnostic of this experiment, rather than a universal
measure of benchmark difficulty.

![Paired differences and GCN variance components on 100 train-rest splits.](figures/fig3_split_variance.png)

**Figure 1:** Split-level paired accuracy differences (left); estimated GCN
between-split and within-split initialization variance shares (right).

### Historical reproduction and architecture ablations

The midway notebook provides a second, explicitly historical reference point.
It used the canonical public splits but preceded the final hyperparameter
search. Its feature-only controls help contextualize the current comparisons:

| Dataset | MLP | SGC \(K=0\) | SGC \(K=2\) | GCN |
|---|---:|---:|---:|---:|
| Cora | \(48.1\pm14.1\) | 59.9 | \(81.0\pm0.0\) | \(80.7\pm0.8\) |
| CiteSeer | \(54.2\pm2.4\) | 61.4 | \(72.3\pm0.1\) | \(70.5\pm0.7\) |
| PubMed | \(63.2\pm15.9\) | 73.3 | \(78.8\pm0.0\) | \(78.3\pm0.4\) |

Test accuracy (%); neural model values are mean ± standard deviation over
initialization seeds. These earlier results show a sizeable gap between SGC
with and without propagation on the citation graphs, particularly Cora and
CiteSeer. They do not establish that graph information alone explains the
entire gap: the MLP was unstable on Cora and PubMed, and the midway training
protocol was not the final tuned protocol. We retain the numbers as historical
context, not as estimates to combine with the rerun.

The earlier propagation-degree sweep illustrates why a single \(K\) cannot be
assumed optimal. Cora and PubMed peak at \(K=4\), while CiteSeer is highest at
\(K=8\) among those tested:

| Dataset | \(K=0\) | \(K=1\) | \(K=2\) | \(K=4\) | \(K=8\) |
|---|---:|---:|---:|---:|---:|
| Cora | 59.8 | 77.1 | 81.1 | **81.6** | 80.6 |
| CiteSeer | 61.4 | 71.1 | 72.3 | 72.5 | **72.9** |
| PubMed | 73.3 | 76.9 | 78.8 | **79.5** | 76.8 |

The accompanying GCN depth sweep peaks at two layers for each dataset:

| Dataset | \(L=1\) | \(L=2\) | \(L=3\) | \(L=4\) |
|---|---:|---:|---:|---:|
| Cora | 76.7 | **80.9** | 76.0 | 72.1 |
| CiteSeer | 68.7 | **70.2** | 62.3 | 46.9 |
| PubMed | 74.5 | **78.4** | 75.3 | 73.4 |

These are five-seed ablations, not a fully tuned search over depth and
propagation order. In particular, the accuracy drops at higher GCN depth are
compatible with oversmoothing, optimization difficulty, or overfitting; this
experiment does not distinguish those mechanisms. The sweeps motivate
validation-selected \(K\) and depth, rather than a universal architecture
ranking based on one setting.

### Heterophily and synthetic controls

| Dataset | GCN | SGC \(K=2\) | SGC \(K=0\) | MLP |
|---|---:|---:|---:|---:|
| Roman-empire | \(16.78\pm2.04\) | \(21.14\pm0.35\) | \(24.65\pm0.18\) | \(25.07\pm2.87\) |
| Amazon-ratings | \(36.79\pm0.01\) | \(36.79\pm0.00\) | \(36.79\pm0.00\) | \(36.79\pm0.00\) |

Values are mean ± standard deviation over ten splits and five seeds. On
Roman-empire, propagation does not improve over feature-only SGC or MLP; the
split-0 SGC degree ablation further declines from 24.43% at \(K=0\) to 19.18%
at \(K=8\). On Amazon-ratings every model is at the 36.79% majority-class
baseline, so this run does not support a meaningful architecture comparison.

The Roman-empire ranking is informative about this configuration but should not
be overstated: MLP exceeds feature-only SGC by 0.42 points, and the propagated
SGC \(K=2\) is 3.93 points below the MLP. This small feature-only/MLP gap is
descriptive across the supplied splits, not a significance test. The degree
ablation, which holds the tuned \(K=2\) regularization fixed, is monotonic:

| SGC propagation degree \(K\) | 0 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Roman-empire split-0 accuracy (%) | 24.43 | 22.57 | 20.89 | 19.80 | 19.18 |

Amazon-ratings is a failure case for model comparison. Its largest class is
36.79% of nodes, matching every tested model’s accuracy to the shown precision.
The coincident scores, including across SGC propagation degrees, are consistent
with predictions collapsing to the majority class. We therefore do not infer
that these architectures are equally effective. Its selected SGC weight decay
was \(7.41\times10^{-3}\), selected on split 0; inspecting prediction
distributions and class-aware metrics is necessary before further conclusions.

In the five-point CSBM sweep, feature-only SGC scores 100% and MLP 99.29–99.77%
at every target homophily; propagated models range from 72.14% to 99.91%.
The feature signal therefore masks any marginal graph contribution. The
cross-dataset homophily trend is also descriptive, not causal: datasets differ
in features, class balance, label rate, and size.

| Target homophily | GCN | SGC \(K=2\) | SGC \(K=0\) | MLP |
|---:|---:|---:|---:|---:|
| 0.1 | 72.66 | 72.14 | 100.00 | 99.29 |
| 0.3 | 78.89 | 79.06 | 100.00 | 99.71 |
| 0.5 | 91.97 | 93.60 | 100.00 | 99.43 |
| 0.7 | 98.63 | 98.89 | 100.00 | 99.77 |
| 0.9 | 99.34 | 99.91 | 100.00 | 99.66 |

Entries are mean test accuracy over five generated graphs; standard deviations
are recorded in the result CSV. The near-ceiling feature-only scores mean the
homophily sweep cannot establish whether propagation helps when features are
less predictive. It is included as a pipeline diagnostic, not as confirmation
of a monotonic relationship between homophily and SGC performance.

## 4. Discussion and conclusion

The central result is conditional rather than a blanket ranking. On standard
citation splits, tuned GCN and SGC are close, with the winner varying by
dataset. Under the much larger `train_rest` training sets, SGC wins on Cora
while GCN wins on CiteSeer and PubMed. These protocols answer different
questions; in particular, the latter does not measure split noise at exactly
20 labels per class. A user choosing a model for a fixed label budget should
therefore reproduce that budget in validation and evaluation rather than
extrapolate from the `train_rest` result.

The heterophily comparison cautions against selecting a model from edge
homophily alone. On Roman-empire, feature-only SGC and MLP are stronger than
propagated SGC, indicating that graph aggregation can be counterproductive in
this setting. Amazon-ratings collapses to its majority baseline and cannot
separate architectures. The CSBM’s perfectly classifiable features likewise
make it unsuitable for estimating graph benefit. These findings emphasize the
need to compare graph models with feature-only controls and to check simple
baselines such as majority prediction before interpreting scores.

Several limitations qualify the results. First, the random-split study uses
`train_rest`, not the proposal’s fixed 20 labels per class; its results apply
to a substantially larger training set. Second, the public tuning uses one
validation split and equal trial counts over search spaces of different
dimensions. Third, heterophily settings are chosen on split 0 and not nested
across all evaluation splits. Fourth, the variance decomposition estimates
only split and finite-seed components, not variation from data collection,
hyperparameter search, or implementation. Fifth, the CSBM feature signal is
too strong, and the Amazon-ratings predictions require class-wise diagnosis.
Finally, observed trends across five real graphs cannot identify a causal
effect of homophily because graph structure, feature quality, class balance,
and label availability all change together.

We also correct the preliminary CiteSeer `train_rest` failure: fixed SGC weight
decay had yielded about 24.5%, whereas the final public-split validation-selected
weight decay gives 72.05%. The initial collapse was optimization-sensitive, not
evidence of an intrinsic SGC limitation. The large change is a warning that
reported architecture comparisons can be dominated by optimization settings
when a model’s hyperparameters are not validated for the evaluated protocol.

Future work should use paired random splits with the intended 20-labels-per-class
budget and tune within a strictly separated validation set. It should report
class-wise metrics and prediction distributions for Amazon-ratings, and
calibrate CSBM feature signal so feature-only accuracy is below ceiling. A
controlled feature-signal sweep alongside graph homophily would help isolate
when propagation contributes beyond node attributes.

The comparison also illustrates why a graph-model result should be read
alongside the training protocol. SGC applies a fixed propagation operator
before fitting its classifier; after preprocessing, its learned model is
linear. GCN instead learns feature transformations while aggregating
neighborhood information during training. This makes SGC a simpler baseline
and can reduce training work when the propagated features are reused, but the
actual wall-clock advantage depends on graph size, preprocessing, caching,
hardware, and the number of training runs. The historical speed measurements
are therefore reported separately in Appendix A, rather than presented as a
hardware-independent guarantee from the current rerun.

The public-split and `train_rest` results should not be combined into one
average. The former follows the small-label Planetoid protocol; the latter
exposes each model to most nodes as training data and reuses configurations
selected on the public split. The models’ relative performance changes across
these settings and datasets. A practitioner should choose the validation
protocol to match the deployment label budget and graph availability, compare
against both feature-only and graph-based baselines, and report variation over
the relevant source of randomness. In particular, a result against one
feature-only baseline does not establish that graph structure is useful unless
the input features and optimization are controlled comparably.

The resampling statistics also require a narrow interpretation. The paired
bootstrap intervals and Wilcoxon tests summarize the observed differences over
the generated split pairs. Their small \(p\)-values indicate consistently
signed paired differences under this resampling procedure; they do not measure
the practical value of a two-point accuracy change, nor resolve dependence
between splits drawn from the same fixed graph. The effect size, confidence
interval, train/test protocol, and baseline performance should therefore be
considered together. The sign reversal across citation datasets is the central
finding, not a single pooled claim that one architecture is superior.

For future evaluations, we recommend a protocol that reports (i) the exact
number of labeled training nodes per class, (ii) tuning candidate counts and
search dimensions, (iii) seed-level and split-level variability separately,
and (iv) feature-only and majority-class baselines. For heterophily in
particular, controlled experiments should vary feature signal and graph
structure independently. Such controls would distinguish cases where
propagation adds useful neighborhood information from cases where a strong
feature classifier already explains the labels.

SGC remains a useful, simple baseline for homophilous citation tasks, but model
choice should be validated under the intended label budget and data
distribution. The code, pinned dependencies, and one-command run are documented
in `README.md`; the final experiments are in
`final_gcn_sgc_stress_test.ipynb`.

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

Implementation references: `tkipf/gcn` (commit `39a4089`) and `Tiiiger/SGC`
(commit `2c7a272`), cited as methodological references only; code is not vendored.

## Appendix

### A. Historical midway reproduction and ablations

The earlier reproduction used ten initialization seeds on the public split.
Results were in the range of the cited papers; those intermediate figures are
not the final tuned comparison.

| Dataset | GCN paper | SGC paper | Midway GCN | Midway SGC \(K=2\) | MLP | SGC \(K=0\) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cora | 81.5 | \(81.0\pm0.0\) | \(80.7\pm0.8\) | \(81.0\pm0.0\) | \(48.1\pm14.1\) | 59.9 | \(25.2\times\) |
| CiteSeer | 70.3 | \(71.9\pm0.1\) | \(70.5\pm0.7\) | \(72.3\pm0.1\) | \(54.2\pm2.4\) | 61.4 | \(16.4\times\) |
| PubMed | 79.0 | \(78.9\pm0.0\) | \(78.3\pm0.4\) | \(78.8\pm0.0\) | \(63.2\pm15.9\) | 73.3 | \(18.1\times\) |

Five-seed propagation/depth ablations from the midway notebook:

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

### B. Figures

![Observed graph benefit relative to MLP as a function of edge homophily.](figures/fig4_homophily_trend.png)

**Figure A1:** Accuracy relative to MLP by dataset homophily. Triangles denote
feature-only SGC \(K=0\); cross-dataset relationships are descriptive.

![Synthetic CSBM sweep; feature-only controls are already at ceiling.](figures/fig5_csbm_sweep.png)

**Figure A2:** CSBM test accuracy across target edge homophily. Feature-only
controls are near ceiling, limiting interpretation.
