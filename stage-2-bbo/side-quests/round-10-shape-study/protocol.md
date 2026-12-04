# Round 10 shape study protocol

This retrospective study uses the 175 official starters and the first ten returns for each of the eight functions. F5, F1, F7 and F4 receive additional experiments because the Round 10 scorecard showed substantial model disagreement or a plausible competing peak. F2, F3 and F6 are included in the full screen. F8 is a positive control with a previously tested quadratic shape.

## Course workflow

1. **Define the goal and scope** — determine which response shapes predict later scores and whether prolonged training improves generalisation. The study informs offline review of the existing incumbents.
2. **Gather the data** — load the official starter arrays after checking their hashes, then reconstruct the ten returns from the versioned result records.
3. **Explore the data** — examine score scales, directions near incumbents, geometric coverage and regional changes between rounds.
4. **Clean and preprocess the data** — keep the original measurements. Apply training-only transformations. Each neural fold has its own target mean, scale and loss mask.
5. **Select and engineer features** — compare raw coordinates, additive and interacting powers, symmetric polynomials, splines, periodic features, radial sources and learned features.
6. **Define the machine-learning task** — predict continuous scores and review competing hypotheses about maximisers. Score errors in each function’s own units.
7. **Partition the data** — use one-step chronological predictions for rounds 1–6 to choose among models. Audit choices on rounds 7–10, refitting on earlier observations before each return. Also evaluate a single fit frozen after round 6 on all four subsequent returns. Four spatial K-means holdouts test extrapolation to omitted regions for the classical models. The observations and their release dates predate this study. Historical familiarity limits prospective claims.
8. **Select and train candidate methods** — run the classical shape library, the existing local TabPFN and four neural families at three seeds and eleven training cutoffs. Additional deep Fourier residual and gated-expert networks use the smaller fixed-origin design on priority functions.
9. **Evaluate and interpret the results** — use within-function mean absolute error, individual return errors, spatial errors, simulated surface disagreement and checkpoint histories. Highlight selections made using the early block separately from hindsight minima. Preserve failures and convergence warnings.
10. **Deploy and iterate** — compare experimentally distinguishable locations, the observed incumbent and the geometry of the data before spending any of the remaining queries.

## Long-training comparison

The primary networks use full-batch AdamW with a learning rate of 0.001 and weight decay of 0.001. Each batch slice is a separate model with its own weights. The four families are a sine network, a residual tanh network, a multiplicatively gated network and a trainable mixture of signed elliptical radial sources with a linear term. The advanced Fourier-residual and mixture-of-experts runs use weight decay of 0.1. Three fixed seeds are 11, 42 and 73.

For a fixed round-6 fit, use the mean absolute error of its forecasts of rounds 7–10. A candidate for delayed improvement must meet all three conditions at a given seed.

- At epoch 4,096, training RMSE divided by the training-target standard deviation is at most 0.02.
- Both later checkpoints at 32,768 and 65,536 epochs improve four-return MAE over epoch 4,096 by at least 20%, with an absolute reduction of at least one tenth of the function’s declared practical score tolerance.
- At least two of the three seeds meet both conditions before it is reported as a repeatable training pattern. Examine the individual returns, later checkpoints, wall time and permuted-label controls before interpreting it.

The conventional checkpoint at 256 epochs gives an additional reference. Networks run to their declared final epoch regardless of validation error. The four held-out scores are a small, adaptively chosen sample. A positive screen measures a delayed improvement on this sequence. Establishing a mechanism or its applicability elsewhere requires independent observations.

## Computation and data

Use the root Capstone environment for the statistical models and the pre-existing local CPU PyTorch environment documented in the [TabPFN experiment](../tabpfn-surrogate/README.md) for neural training and TabPFN. Each worker uses one numerical thread. Model checkpoints, individual predictions, full sampled surfaces and other observation-level artefacts live in the ignored `.runtime/round-10-shape-study/` directory. The study uses local compute and does not query the course portal.

[Round 10 peak-confidence notebook](../../notebooks/round_10_global_peak_confidence.ipynb) · [Periodic neural representation reference](https://www.vincentsitzmann.com/siren/)

## Subsequent tests of the proposed shapes

The 2024 and November archives supply observations at coordinates outside the official sample. Removing every official six-decimal coordinate precedes evaluation in either direction. Duplicate archive coordinates are combined by their median. The November peer and 2024 errors are reported separately for the most precise recovered shapes. Archive-trained methods use four fixed coordinate folds for model selection. Their official transfer scores measure error across sources. Some archived results influenced historical query choices.

F5's nine-term equation came from the 2024 archive. Degrees four through eight competed on grouped archive validation. The chosen degree-eight basis contained 53 potential coefficients. Its small coefficients were removed relative to the largest before predicting the official series. F7 varies source count, shrinkage and score transformation. A legal grid witness and a continuous upper bound bracket each fitted peak. Resampling evaluates its stability across 256 coordinate samples per selected archive and loss combination. The original 64 were retained and extended to reduce Monte Carlo uncertainty.

F2–F4 use 2,048 joint Gaussian-process draws for coarse and expanded challenger sets. Hyperparameters are selected using archived coordinates. Predictive uncertainty is conditional on those settings and the fitted trend. F6 has 512 coordinate resamples under an absolute-distance model in each data scope. Coefficient uncertainty for F5's earlier folded quartic uses 4,096 draws with the latent signs fixed.

The long-training programme adds fresh seeds, one fold-local target permutation per function/cutoff, and checkpoint predictions at disjoint archive coordinates. Symmetry-aware networks share their encoder across coordinates. F5, F7, F3 and F6 have million-epoch residual and product networks. The F4 radial and product networks also continue to one million epochs with archive checks. The shared-coordinate networks run on F5, F7, F3 and the F8 control. Inspection of later checkpoints is descriptive. The original delayed-improvement rule uses only the three designated epochs.

A secondary F2/F3 analysis compares single-axis, additive and joint GP noise models. Archived four-fold 90% interval scores select geometry, link, length and noise level before assessing the ten official returns. For a selected raw additive model, draw all axis components jointly and maximise their sum over a tensor grid with the official incumbent included.

After that screen, a million-epoch single-index neural network tests whether gradient descent learns a dominant input direction on F2 and F3. A second F2 network fixes the direction to input 1. We save the squared components of the unit direction and the archive prediction errors at each checkpoint. This is an exploratory follow-up to the geometry results.

Four further target permutations challenge the four initially positive neural comparisons. Each uses the same three seeds and round-6 cutoff. F1 source recovery is also repeated across all seven-, eight- and nine-starter subsets. F5 term recovery is tested across archive subsets before refitting the retained terms.

F7 has an additional pair of differentiable four-source networks trained on official observations. They share positive elliptical Gaussian components and differ in their loss on raw or log scores. Both run for 1,048,576 epochs with archived coordinates reserved for evaluation.

The F6 slope check compares a symmetric absolute-distance pyramid with three extensions. These allow separate slopes on either side of each coordinate peak, a shared fitted exponent, or both. Four disjoint archive folds and transfer to all official coordinates assess the shapes. Within each fitting scope the four share 512 coordinate resamples. The optimiser starts from the symmetric pyramid. The results give convergence counts and near-peak frequencies with and without fits that reached the evaluation limit.

The all-function concavity check solves a linear programme at every measured input to obtain its upper concave envelope. Half the largest gap gives the minimum uniform score adjustment compatible with concavity on the sampled hull. F4 and F6 are also checked with each archive separately. The number of inputs expressible as mixtures of other observed inputs indicates how many locations can test concavity.

Two exploratory continuations double the training budget to 2,097,152 epochs. The F5 residual network tests whether the false maximum seen at the million-epoch checkpoint persists. The F7 log-loss four-source network tests whether its late forecast plateau persists. Both resume the same optimiser, seeds and training cutoffs. These continuations were chosen after inspecting the million-epoch results.

## Course clue and fixed benchmark checks

In the Module 0 video *Introduction to the capstone project* (transcript, p. 2), Ruth identifies the NeurIPS 2020 Black-Box Optimisation Challenge and says she competed with Cog Imperial. The organisers describe the hidden objectives as validation scores for machine-learning models on real datasets. The introduction gives a reason to examine competition methods. Neither source identifies the eight course functions. [Organisers’ competition report](https://proceedings.mlr.press/v133/turner21a.html)

The original F7 experiment fitted the heights, centres and widths of Gaussian sources. It found the four-source shape but omitted the comparison with published Hartmann coefficients. The fixed-form checks below were added after the training study. They evaluate the original coordinates with published coefficients and no parameter fitting. Each count uses an absolute score tolerance of 10⁻¹². [Hartmann definitions for 3, 4 and 6 inputs](https://botorch.readthedocs.io/en/latest/_modules/botorch/test_functions/synthetic.html#Hartmann)

| Official function | Formula checked | Matching observations | Smallest maximum absolute error across the forms checked |
| --- | --- | ---: | ---: |
| F3 | Both signs of Hartmann-3 | 0 of 25 | 2.45024 |
| F4 | Hartmann-4 with both signs, its absolute value, and both signs of its unscaled sum | 0 of 40 | 31.51137 |
| F5 | Same Hartmann-4 forms as F4 | 0 of 30 | 8661.12172 |
| F7 | Sign-reversed Hartmann-6 | 40 of 40 | 8.88 × 10⁻¹⁶ |

F7 also reproduces all 115 rows at 113 distinct non-official coordinates in the 2024 archive exactly. In the November peer snapshot, 23 of 30 non-official coordinates agree within tolerance and the largest discrepancy is 0.06654. The cause of those seven discrepancies is unresolved. [F7 formula and official check](hartmann6.py)

For future rounds, check published formulas suggested by the dimension and shape before fitting additional parameters. Record the sign, scaling, source, number of observations and largest residual. For the remaining fitted models, an estimate of peak confidence is conditional on the candidate shapes and noise assumptions. The next official return can test a frozen forecast at a new coordinate.

## Benchmark identity screen for F2, F3, F4 and F6

The screen uses the original official input precision and requires every score to agree within an absolute tolerance of 10⁻¹². The same comparison recovers sign-reversed Hartmann-6 on all 40 F7 observations (maximum error 8.88 × 10⁻¹⁶). The entries below include named formulas, simple distance and radial shapes, and the 24 noiseless BBOB functions. Each BBOB function counts as one entry across its 15 tested instances. [Reproducible screen](benchmark_screen.py) · [Per-formula errors, winning variants and control](benchmark_screen.json)

| Function | Official rows | Catalogue entries | Closest fixed variant | Largest absolute error over all rows |
| --- | ---: | ---: | --- | ---: |
| F2 | 20 | 52 | Griewank on the raw inputs | 0.578808 |
| F3 | 25 | 48 | Negative squared Schwefel 2.21, centred inputs | 0.160393 |
| F4 | 40 | 51 | Negative Gallagher 101-peaks, instance 14, raw inputs with the benchmark optimum subtracted before negation | 13.653179 |
| F6 | 30 | 45 | Negative Euclidean distance on inputs scaled to [−1, 1] | 1.069184 |

F2 includes Branin, Goldstein–Price and its published logarithmic form, six-hump camel, and Forrester and Gramacy–Lee profiles along either axis. F3 includes Ishigami, the one-axis profiles and Hartmann-3. F4 includes Shekel-5/7/10, Colville, Powell singular and Power Sum. F6 includes Friedman 1, Manhattan distance and the Schwefel absolute-value functions. All four also include smooth and rippled functions such as Ackley, Salomon, Rastrigin, Rosenbrock and Griewank. [SFU test-function library](https://www.sfu.ca/~ssurjano/optimization.html) · [Ishigami](https://www.sfu.ca/~ssurjano/ishigami.html) · [Friedman 1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html) · [Salomon](https://www.al-roomi.org/benchmarks/unconstrained/n-dimensions/184-salomon-s-function) · [COCO BBOB suite](https://coco-platform.org/testsuites/bbob/overview.html)

**Coordinate and score conventions.** For the named formulas we checked raw inputs, centred inputs, scaling to [−1, 1], and a linear map to the reference box listed in the script. We permuted axes for order-sensitive formulas. For F4 we also centred inputs at 0.4, at both unit and tenfold scale. The BBOB screen kept each instance's supplied orientation and used raw inputs and its [−5, 5] box, with and without its known objective offset. We tested both signs of each output and its absolute value where that gives a distinct shape. For F3 we also tested both signs of its square.

Across the four functions, none of the 32,550 fixed variants reproduced the observations. A further 16,275 comparisons allowed a fitted output slope and intercept. Each fit used only the official starters, then had to reproduce those starters and all ten weekly scores. None passed. These counts include related variants. They do not estimate the probability that an untested formula is correct.

**Shifted F4 peaks.** The high observations near 0.4 on each axis warranted a separate test. For a Gaussian radial peak, Ackley, Rastrigin, Salomon and the three Shekel forms, we fitted four centre coordinates, a shared input scale and an output slope and intercept. Each fit used 30 starters and eight starting configurations. All 56 searches converged. Ackley had the smallest starter RMSE (0.473), with a maximum error of 1.214 on the ten subsequent returns. The other six fits also missed the weekly values. This supports a broad peak but leaves its equation unresolved.

**Repeated inputs.** In the pinned 2024 archive, the largest score spreads at identical recorded inputs were 0.164162 for F2 (eight returns at the centre), 0.015742 for F3 and 0.061287 for F6. A deterministic formula assigns one value to each of those inputs, so it cannot reproduce all the archived returns as recorded. Noise and inconsistencies in the historical records remain possible explanations. All five repeated F4 coordinates had identical archived scores. The four official series each contain ten weekly returns and have no exactly duplicated full input through Round 10.

Run the screen from the Capstone repository root. The optional repeat check requires both pinned cohort archives. The formula screen itself requires only the official starter arrays and Round 1–10 records.

~~~powershell
.\.venv\Scripts\python.exe stage-2-bbo/side-quests/round-10-shape-study/benchmark_screen.py --check-repeats
~~~
