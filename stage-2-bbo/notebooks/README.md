# Notebooks

## Shared implementation

Use [`Shared/`](Shared/README.md) for helpers reused by several functions and
`Function_N/FunctionSpecificShared/` for helpers tied to one function across
weeks. The shared-helper guide lists the modelling and plotting modules.
Weekly notebooks retain their data, assumptions, teaching steps and decisions.

## Week 13 notebook pairs and Round 12 return

The [final query decisions](../submissions/Week_13/README.md) link the eight
observation reviews and eight prediction notebooks. Each prediction notebook
refits its models and checks its line against the [submitted batch](../submissions/Week_13/submissions.txt).
All eight recommendations were [submitted unchanged on 21 December 2026](../submissions/Week_13/submission-confirmation.json).
The notebooks preserve the evidence available before the final results.

- [Official observations](round_12_observations.ipynb) checks all eight inputs and the new records.
- [Forecast review](round_12_forecast_review.ipynb) distinguishes the accepted queries from the first shortlist.
- [Cohort comparison](round_12_cohort_comparison.ipynb) compares the three samples and matches reporting cut-offs.

## Week 12 notebook pairs

The [reviewed choices and notebook index](../submissions/Week_12/initial-proposal.md)
links the observation review and model predictions for each function. They use
the 11 official returns per function and the 10 December cohort refresh.

## Round 11 return

- [Official observations](round_11_observations.ipynb) reconciles all eight evaluated inputs with the prepared batch and shows the change in each record.
- [Forecast review](round_11_forecast_review.ipynb) compares each return with the forecast at that input, including the earlier F7 candidate.
- [Published cohort standings](round_11_cohort_comparison.ipynb) compares weekly bests and repeats the comparison at each peer’s last available round.

All three notebooks include their executed outputs. The cohort notebook uses the [4 December local snapshot](../data/README.md#published-cohort-comparison-on-4-december-2026).

## Round 10 return

- [Official observations](round_10_observations.ipynb) compares each of the eight returns with its previous best.
- [Forecast review](round_10_forecast_review.ipynb) compares the returned scores with the predictions saved for the exact submitted inputs on 25 November.

Both notebooks include their executed tables. To rerun them, select the
Capstone environment. Their inputs are included in this repository.

[Have we reached the global maximum?](round_10_global_peak_confidence.ipynb)
estimates exact and near-maximum probabilities for all eight functions through
Round 10. It compares a quadratic over the full portal grid with a Gaussian
process over a set of challengers. The saved scorecard and chart can be read
directly. Rerunning also requires the [official starter arrays](../data/README.md#source-data-and-recovery).

[Which peaks have we found?](../side-quests/round-10-shape-study/round_10_shape_study.ipynb)
tests the scorecard's shape assumptions against the official returns and pinned
archives. It includes whole-domain bounds for fitted F1, F5 and F7 surfaces
and neural forecasts tracked through 2,097,152 epochs.

## Week 10 reviews

Start with the [eight weekly decision notebooks](../results/week-10-review.md#weekly-decision-notebooks).
Each uses **Expectations → Results → Predictions** with function-specific
evidence, a local and broader peak check, and the Week 10 decision as
prepared on 25 November. The [advisory notebooks](../submissions/Week_10/advisory-review.md)
show the options alongside the experimental ranking. The [cross-function story](capstone_decision_story.ipynb)
traces changes from the first round to the prepared batch. The
[submission record](../submissions/Week_10/README.md) identifies the inputs
confirmed on 28 November.

The [Week 10 review](../results/week-10-review.md) links the exploration and
prediction notebooks for each function in both scopes. The official datasets
have **247 observations through round 9**. The pooled datasets add **243**
published returns. Each pooled prediction notebook benchmarks a frozen
transformer against an attention-off ablation and the reference GP.
[Week 10 snapshots](../data/README.md#week-10-notebook-snapshots)

## Week 9 reviews

The [Week 9 review](../results/week-09-review.md) links all sixteen executed
observation and model notebooks. They use **239 official observations through
round 8** and compare the refreshed fits on held-out official targets.
[Week 9 snapshots](../data/README.md#week-9-notebook-snapshots)

The [full-cohort notebooks](../results/week-09-cohort-review.md#provisional-next-inputs)
use 217 published peer returns alongside the official rows and compare both
sets of provisional GP inputs.
The cohort model notebooks also compare preprocessing, alternative surrogates
and blends on two nested validation splits. [Cross-function study](../results/week-09-cohort-surrogate-study.md)

## Week 8 reviews

The 12 November return added eight matched inputs and outputs. The
[Week 8 review](../results/week-08-review.md) links all sixteen executed
notebooks, with comparisons against the forecasts saved before the Week 7
return. The [local snapshots](../data/README.md#week-8-notebook-snapshots)
contain **231 official observations**. The refreshed model notebooks produced
provisional candidates for the Week 8 query.

<a id="current-work-week-7-reviews"></a>

## Week 7 reviews

The **Week 6 results arrived on 2 November 2026 at 07:28 GMT** and were ingested
on 5 November. All eight submitted inputs match. Independent Week 7 snapshots
contain **223 official observations through round 6**; seven queries remain per
function, including Week 7. Earlier notebooks, CSVs and selection evidence are
preserved. The saved Week 6 final selection supplies the historical GP and
neural forecasts at the inputs actually submitted.

| Function | Measured review | Updated models | Rows | Latest rank |
| --- | --- | --- | ---: | ---: |
| 1 | [Exploration](Function_1/Week_07/official/exploration.ipynb) | [Predictions](Function_1/Week_07/official/model_predictions.ipynb) | 16 | 1/16 |
| 2 | [Exploration](Function_2/Week_07/official/exploration-review.ipynb) | [Predictions](Function_2/Week_07/official/model_predictions.ipynb) | 16 | 1/16 |
| 3 | [Exploration](Function_3/Week_07/official/exploration-review.ipynb) | [Predictions](Function_3/Week_07/official/model_predictions.ipynb) | 21 | 19/21 |
| 4 | [Observations](Function_4/Week_07/official/observation_review.ipynb) | [Predictions](Function_4/Week_07/official/model_predictions.ipynb) | 36 | 2/36 |
| 5 | [Observations](Function_5/Week_07/observation_review.ipynb) | [Predictions](Function_5/Week_07/model_predictions.ipynb) | 26 | 6/26 |
| 6 | [Observations](Function_6/Week_07/observation_review.ipynb) | [Predictions](Function_6/Week_07/model_predictions.ipynb) | 26 | 1/26 |
| 7 | [Observations](Function_7/Week_07/observation_review.ipynb) | [Predictions](Function_7/Week_07/model_predictions.ipynb) | 36 | 1/36 |
| 8 | [Observations](Function_8/Week_07/observation_review.ipynb) | [Predictions](Function_8/Week_07/model_predictions.ipynb) | 46 | 1/46 |

Rank 1 is the highest signed output, including starting observations and all
six official returns. Functions 1, 2, 6, 7 and 8 have new numerical incumbents;
Function 1 remains practically zero. Function 4 is second best. Function 5's
exploration beats every starting observation but remains far below its
incumbent, and Function 3 is third from last.

Use each notebook's own directory and the Capstone-local kernel. Retained
peer rows for Functions 1–4 are unchanged, with a new local audit linking the
previous snapshot. Each model notebook refreshes its fitted models, held-out
checks, figures, provisional candidate and offline GP/neural explorer.
The Week 7 review links per-function reports and records interpretation and
verification. The selection review records all eight agreed choices prepared
on 10 November. [Week 7 review](../results/week-07-review.md) ·
[Executed selection review](../submissions/Week_07/selection_review.ipynb)
Function 1's Week 6 activity-hypothesis notebook remains historical evidence
for the central query, assessed in the new observation review.

### Function 1: full Week 7 signed/magnitude comparison

The [executed activity notebook](Function_1/Week_07/official/activity_hypothesis.ipynb)
and [report](Function_1/Week_07/activity-hypothesis.md) repeat the full
signed-score, log-magnitude and raw-magnitude comparison on 16 official rows
and six unchanged peers. They retain shared pools, official-target validation,
four GP families, scope/weight controls and signed predictions at each point.
A median benchmark weakens the raw-magnitude fit's case. Its earlier recommendation
was **`0.340635-0.362578`**, one log-magnitude-led exploration query, with a
material risk of a negative return. It is recommended for discussion,
without final agreement or submission. The original signed model evidence
and earlier weekly snapshots are preserved; seven queries remain.

### Function 1: official-only source-shaped comparison

The [executed source notebook](Function_1/Week_07/official/source_shape_comparison.ipynb)
and [report](Function_1/Week_07/source-shape.md) compare circular/axis-aligned
Gaussian source hypotheses with the saved official-only GP and neural fits.
Every held-out target remains in evaluation; positive subset selection occurs
inside each fold. The source reduces signed-log MAE but worsens RMSE, and the
GP remains better on log magnitude. Larger-subset and all-magnitude failures
are retained alongside the stable five/six-reading local peak.

The **agreed Week 7 choice is `0.627916-0.628953`**, testing that positive
component with one query. The [selection record](../submissions/Week_07/README.md)
records agreement on 5 November 2026; nothing has been submitted. No peer data
or reported location enters fitting or selection.

<a id="current-work-week-6-observation-and-exploration-reviews"></a>

## Previous work: Week 6 observation and exploration reviews

**Historical snapshot used to choose Week 6.** Submission was confirmed on
31 October and the 2 November return is reviewed in Week 7 above. These
preserved snapshots contain **215 observations through round 5**. See the
[submission record](../submissions/Week_06/README.md).

The Week 5 return arrived on **30 October 2026 at 14:57 GMT**. All eight inputs
match the submitted queries. The new independent official snapshots contain
**215 observations through round 5**, with earlier weeks and cohort studies
preserved. Each notebook has a saved execution, regenerated figures, updated
ranks and a comparison with the actual Week 5 selection record.

| Function | Week 6 notebook | Observations |
| --- | --- | ---: |
| 1 | [Exploration](Function_1/Week_06/official/exploration.ipynb) | 15 |
| 2 | [Exploration review](Function_2/Week_06/official/exploration-review.ipynb) | 15 |
| 3 | [Exploration review](Function_3/Week_06/official/exploration-review.ipynb) | 20 |
| 4 | [Observation review](Function_4/Week_06/official/observation_review.ipynb) | 35 |
| 5 | [Observation review](Function_5/Week_06/observation_review.ipynb) | 25 |
| 6 | [Observation review](Function_6/Week_06/observation_review.ipynb) | 25 |
| 7 | [Observation review](Function_7/Week_06/observation_review.ipynb) | 35 |
| 8 | [Observation review](Function_8/Week_06/observation_review.ipynb) | 45 |

Use the capstone-local `.venv` kernel and each notebook's own folder as its
working directory: `Week_06/official/` for Functions 1–4 and `Week_06/` for
Functions 5–8. Local `observations.csv` files retain full float64 precision and
remain Git-ignored; see the [Week 6 data notes](../data/README.md#week-6-notebook-snapshots).

Function 4 is the only new incumbent, at `0.6501304054949952`. Function 1's fixed
coverage shortlist is complete. Functions 2 and 3 compare the return with their
saved cohort-informed forecasts, while their new CSVs contain official rows
only. Their fixed-plan storyboards explicitly stop at Week 4; current coverage
views include round 5. The measured reviews retain their original executions;
the separate model notebooks retain the original provisional next queries.
Their preparation-time budget was eight including Week 6; seven future queries
remain after the confirmed sixth submission.

### Week 6 model and neural comparisons

Each function now has an executed `model_predictions.ipynb` beside its measured
review and a week-level `report.md`. The [cross-function review](../results/week-06-model-review.md)
links all eight notebooks, reports and offline GP/neural input explorers.

| Function | Prediction notebook | Interpretation |
| --- | --- | --- |
| 1 | [Model predictions](Function_1/Week_06/official/model_predictions.ipynb) | [Report](Function_1/Week_06/report.md) |
| 2 | [Model predictions](Function_2/Week_06/official/model_predictions.ipynb) | [Report](Function_2/Week_06/report.md) |
| 3 | [Model predictions](Function_3/Week_06/official/model_predictions.ipynb) | [Report](Function_3/Week_06/report.md) |
| 4 | [Model predictions](Function_4/Week_06/official/model_predictions.ipynb) | [Report](Function_4/Week_06/report.md) |
| 5 | [Model predictions](Function_5/Week_06/model_predictions.ipynb) | [Report](Function_5/Week_06/report.md) |
| 6 | [Model predictions](Function_6/Week_06/model_predictions.ipynb) | [Report](Function_6/Week_06/report.md) |
| 7 | [Model predictions](Function_7/Week_06/model_predictions.ipynb) | [Report](Function_7/Week_06/report.md) |
| 8 | [Model predictions](Function_8/Week_06/model_predictions.ipynb) | [Report](Function_8/Week_06/report.md) |

Three small neural architectures use seeds 11, 42 and 73, with input and target
scaling fitted inside each held-out fold. Architecture selection averages seed
errors; the seed-mean comparison then scores their mean held-out predictions.
The selected GP has lower declared error for six functions. Neural ensembles
have lower RMSE for Functions 5 and 6, substantially so for Function 5. These
are provisional predictive checks on small, adaptively sampled datasets.

Function 1 now proposes a signed-score GP-UCB input after completing its fixed
coverage plan. Its fixed signed-log scale preserves signed-output ordering;
magnitude is a separate diagnostic. Its limited validation gain and broad SD
remain explicit. No inverse-transformed raw posterior mean is claimed.

Functions 1–4 compare official and unchanged, audited peer training on identical
official targets. The declared criterion selects GP and training scope; peer
reports never change official progress or query allowance. Function 5 retains
the 0.02 spacing safeguard and log-target GP comparator. Candidate searches use
seeded broad/local pools; the geometric comparator is explicitly a finite-pool
farthest-point proxy. These model outputs retain their pre-submission state;
the final eight submitted inputs are recorded in the selection review below.

Each `figures/neural-network-explorer.html` runs offline and allows architecture
selection, all input controls, conditional response curves and incumbent/proposal
resets. Neural seed variation is labelled separately from latent GP uncertainty.

The subsequent [Week 6 selection review](../submissions/Week_06/README.md) now
records the final prepared choices separately from those notebook proposals.
The [executed selection notebook](../submissions/Week_06/selection_review.ipynb)
reviews Function 5's global information query and Function 6's neural candidate
against GP predictions. The [eight-line input file](../submissions/Week_06/submissions.txt)
is now owner-confirmed as submitted on **31 October 2026**, with results pending;
earlier fitted-model notebooks remain unchanged.

### Function 1: agreed central-region hunch

The separate [activity-hypothesis notebook](Function_1/Week_06/official/activity_hypothesis.ipynb)
and [reading report](Function_1/Week_06/activity-hypothesis.md) test whether
ignoring sign draws a query towards the centre. They fit signed-log score,
log magnitude and raw absolute magnitude separately on shared candidate pools,
with the same official-target validation and retained-peer comparison.

At the current UCB weight of 1.96, the log- and raw-magnitude proposals are
49.4% and 72.2% closer to the geometric centre than the original signed-UCB query.
The same direction holds for all eight fixed GP-family/training-scope controls.
The signed mean-only candidate is already central; its uncertainty bonus
explains the original upper-region location. The conclusion therefore depends
on the acquisition rule. Activity is a possible information objective and does
not establish a positive return or the true source location.

The agreed prepared input is now **`0.537942-0.522217`**, the saved signed-log
mean maximum, following through on the central-region hunch. None of Function 1's
outputs so far is regarded as clearly non-zero in practical or source-detection
terms. Stored observations and earlier fitted-model outputs remain unchanged.
The separate selection record preserves this choice; Week 6 submission was
confirmed by the owner on 31 October 2026. Function 2 is also agreed at **`0.700520-0.000114`** with
uncertainty weight **1.96**. Function 3 is agreed at
**`0.721213-0.830963-0.001845`**, with weight **1.96** and the peer-data reliance
caveat retained. Function 4 is agreed at
**`0.408963-0.412546-0.416464-0.438393`** with weight **1.96**, retaining the
GP forecast caveat at the known positive incumbent. Function 5 is agreed at
**`0.000000-0.000000-0.999999-0.999999`** for one exploration query, with the
low-return expectation, unfinished local x3 check and unproven optimum retained.
Function 6 is agreed at **`0.398303-0.269220-0.627336-0.768441-0.000000`** for
one focused neural-led test, retaining the modest error advantage, worse weekly
error, tiny predicted gain, model disagreement and boundary extrapolation.
Function 7 is agreed at **`0.000000-0.135108-0.370684-0.306265-0.311144-0.649736`**
with weight **1.96**, retaining the below-incumbent mean, extrapolation and
weight-sensitive point as caveats. Function 8 is agreed at
**`0.022327-0.096114-0.237034-0.202848-0.982361-0.880106-0.159960-0.678158`**
with weight **1.96**, retaining sparse-data, extrapolation, modest mean-gain and
weight-sensitivity caveats. All eight choices are finalised as of **31 October
2026**; submission was subsequently confirmed by the owner, with results pending.

Observation-review verification used the local interpreter for all eight executions: **88 completed
code cells, 25 embedded PNG charts and 29 figure files**. The round import,
weekly-observation, exploration-review and exploration-plot helper suites passed
**39 tests**. Readback checked notebook schemas, saved errors, exact CSV/NumPy
agreement, unchanged earlier snapshots and import idempotency.

## Module 14 reporting cutoff

Use each function's `Week_03/` notebooks to review the decisions made for
Module 14. Their independent CSV snapshots contain **191 observations through
round 2**: 12, 12, 17, 32, 22, 22, 32 and 42 rows for Functions 1–8.
All eight Week 3 inputs were submitted; confirmation was recorded on
12 October 2026. Functions 1–3 used the next points in their saved coverage
shortlists, and Functions 4–8 used updated GP comparisons and UCB selection.
The [Stage 2 overview](../README.md) records that module-end position.

The third-query return and Week 4 runs below are later workspace history.
They must not be used to explain the earlier Week 3 decisions or reflection.

## Week 5 discussion study: neural networks and other surrogates

Separate `surrogate_comparison.ipynb` notebooks now compare three small neural
architectures with three fixed initialisations against the linear, kernel and
GP alternatives. Each also trains logistic, linear-SVM, RBF-SVM and neural
classifiers, identifies actual support vectors, checks input backpropagation
against finite differences and demonstrates bounded surrogate ascent/descent.
The [cross-function comparison](../results/week-05-surrogate-comparison.md)
links the numerical results and seven reflection sections for every function.
The [final Week 5 discussion draft](../docs/week-05-discussion-draft.md)
uses this evidence; posting was confirmed on **29 October 2026**.

| Function | New notebook | Study report |
| --- | --- | --- |
| 1 | [Surrogate comparison](Function_1/Week_05/official/surrogate_comparison.ipynb) | [Evidence and figures](Function_1/Week_05/official/surrogate-study/report.md) |
| 2 | [Surrogate comparison](Function_2/Week_05/official/surrogate_comparison.ipynb) | [Evidence and figures](Function_2/Week_05/official/surrogate-study/report.md) |
| 3 | [Surrogate comparison](Function_3/Week_05/official/surrogate_comparison.ipynb) | [Evidence and figures](Function_3/Week_05/official/surrogate-study/report.md) |
| 4 | [Surrogate comparison](Function_4/Week_05/official/surrogate_comparison.ipynb) | [Evidence and figures](Function_4/Week_05/official/surrogate-study/report.md) |
| 5 | [Surrogate comparison](Function_5/Week_05/surrogate_comparison.ipynb) | [Evidence and figures](Function_5/Week_05/surrogate-study/report.md) |
| 6 | [Surrogate comparison](Function_6/Week_05/surrogate_comparison.ipynb) | [Evidence and figures](Function_6/Week_05/surrogate-study/report.md) |
| 7 | [Surrogate comparison](Function_7/Week_05/surrogate_comparison.ipynb) | [Evidence and figures](Function_7/Week_05/surrogate-study/report.md) |
| 8 | [Surrogate comparison](Function_8/Week_05/surrogate_comparison.ipynb) | [Evidence and figures](Function_8/Week_05/surrogate-study/report.md) |

These are retrospective experiments dated **29 October 2026**, using only the
207 official observations through round 4. They preserve the submitted fifth
queries and their pending-result status. Their results must not be used to
explain earlier decisions. The upper-quartile classification threshold, input
scaling and regression target scaling are learned within training folds;
Function 1 retains its fixed signed-log objective scale. Neural architectures
are compared across all three seeds rather than selecting the luckiest fit.
Warnings, local-gradient limitations and the absence of an independent final
test set remain part of the evidence. See the
[execution guide](../docs/reproducing-the-analyses.md#week-5-discussion-surrogate-comparisons).

## Previous work: Week 5 observation reviews

All eight `Function_N/Week_05/` folders contain independent local CSV snapshots
through round 4 and saved executions of the current Week 4 observation pattern:

| Function | Week 5 notebook | Observations |
| --- | --- | ---: |
| 1 | [Results report, including cohort comparison](Function_1/Week_05/report.md); [official exploration](Function_1/Week_05/official/exploration.ipynb), then [official model predictions](Function_1/Week_05/official/model_predictions.ipynb) | 14 |
| 2 | [Results report, including cohort comparison](Function_2/Week_05/report.md); [official exploration review](Function_2/Week_05/official/exploration-review.ipynb), then [official model predictions](Function_2/Week_05/official/model_predictions.ipynb) | 14 |
| 3 | [Results report, including cohort comparison](Function_3/Week_05/report.md); [official exploration review](Function_3/Week_05/official/exploration-review.ipynb), then [official model predictions](Function_3/Week_05/official/model_predictions.ipynb) | 19 |
| 4 | [Results report, including cohort comparison](Function_4/Week_05/report.md); [official observation review](Function_4/Week_05/official/observation_review.ipynb), then [official model predictions](Function_4/Week_05/official/model_predictions.ipynb) | 34 |
| 5 | [Observation review](Function_5/Week_05/observation_review.ipynb), [model predictions](Function_5/Week_05/model_predictions.ipynb), [report](Function_5/Week_05/report.md) | 24 |
| 6 | [Observation review](Function_6/Week_05/observation_review.ipynb), [model predictions](Function_6/Week_05/model_predictions.ipynb), [report](Function_6/Week_05/report.md) | 24 |
| 7 | [Observation review](Function_7/Week_05/observation_review.ipynb), [model predictions](Function_7/Week_05/model_predictions.ipynb), [report](Function_7/Week_05/report.md) | 34 |
| 8 | [Observation review](Function_8/Week_05/observation_review.ipynb), [model predictions](Function_8/Week_05/model_predictions.ipynb), [report](Function_8/Week_05/report.md) | 44 |

- Function 1: `exploration.ipynb`, retaining output number lines, sampling-gap
  views, interactive terrain/cloud figures and the fixed exploration progression.
  Matching official and cohort notebooks live in separate folders, with settings
  at the top, shared helpers and discussion in `report.md`. Model predictions
  compare signed-score and magnitude targets separately; the final saved coverage
  point remains the actual plan. Its brief does not state that it is noisy,
  so no noise analysis is included.
- Function 2: `exploration-review.ipynb` closes the saved coverage plan. Its
  `model_predictions.ipynb` continues with held-out comparisons, fitted surfaces,
  uncertainty, candidate selection and sensitivity checks using all 14 observations.
  These notebooks and their figures are in `Week_05/official/`; the week-level
  `report.md` presents their results alongside the separate `cohort/` comparison.
- Function 3: `exploration-review.ipynb` closes its fixed plan, followed by an
  executed `model_predictions.ipynb` using all 19 observations. Conditional curves,
  planes and interactive terrains retain all three inputs and full 3D hull checks.
  Official and pooled notebooks live in `Week_05/official/` and `Week_05/cohort/`;
  their discussion and comparison are in the week-level `report.md`.
- Function 4: `observation_review.ipynb` and a new `model_predictions.ipynb`
  live in `Week_05/official/`, with matching notebooks under `cohort/` and a
  week-level `report.md`. The pooled snapshot adds six retained peer returns.
  Calculations use shared helpers, with settings at the top and all four
  inputs retained. The problem description does not state that it is noisy,
  so no noise analysis is included.
- Functions 5–8: `observation_review.ipynb`, retaining measured-output ranks,
  round progress, strongest full input profiles, distance comparisons and a
  check against the saved Week 4 forecast for the actual submitted input.
  Executed `model_predictions.ipynb` notebooks now continue with held-out model
  comparisons, conditional curves, GP/UCB candidate selection and sensitivity
  checks; interpretation and the course lifecycle are in each week's `report.md`.

The snapshots contain **207 observations**: 14, 14, 19, 34, 24, 24, 34 and 44
rows respectively. They include the Week 4 return received on **23 October 2026**;
all eight inputs match the saved submissions. Only Function 7 improves its
incumbent, to `2.6189682154023832`. Source data and earlier weekly files are
unchanged. The raw feedback and CSV snapshots remain Git-ignored; see the
[data notes](../data/README.md#week-5-notebook-snapshots).

Use the capstone-local `.venv` with each notebook's folder as the working
directory. For Functions 1–4, use `Week_05/official/` or `Week_05/cohort/`;
the other functions still use their `Week_05/` folder. All eight observation
notebooks were executed from that interpreter and their
figures regenerated. All eight functions also have saved Week 5 model runs.
Function 1 retains its fixed coverage plan, with model choices labelled
hypothetical. The [Week 5 submission](../submissions/Week_05/README.md)
records the reviewed selections: pooled candidates for Functions 2 and 3,
the official GP's saved common-pool candidate for Function 4 and the new
official-data candidates for Functions 5–8. Function 5 adds an explicit 0.02
spacing safeguard against near-repeats. Submission was confirmed by the project
owner on **29 October 2026**; results are pending and eight future query
opportunities remain per function. Function 1's final saved exploration point
has now been submitted, completing the inputs from all three fixed shortlists.
Saved notebook wording and query budgets retain their pre-submission context.

### Function 1: retained cohort comparison

In `Function_1/Week_05/cohort/`, [exploration](Function_1/Week_05/cohort/exploration.ipynb)
and [model predictions](Function_1/Week_05/cohort/model_predictions.ipynb) use
**20 observations**: all 14 official rows plus six accepted peer returns from
the pinned 20 October snapshot. Both versions have their own figures and local
CSV. The week-level [report](Function_1/Week_05/report.md) contains the discussion.

The five established model families are refitted independently to the signed-log
score and log absolute magnitude. Paired checks score the same 14 official
targets, and both fits use a symmetric common candidate pool. Peer training rows
reduce the selected magnitude GP's paired MAE by 20.1%, while increasing the
selected signed GP's by 2.8%. Magnitude is a separate diagnostic objective and
does not predict sign. The saved coverage input, `0.912140-0.861783`, remains
unchanged. See the [data notes](../data/README.md#function-1-week-5-cohort-comparison)
for reconstruction and provenance checks.

### Function 2: retained cohort comparison

In `Function_2/Week_05/cohort/`, [cohort exploration review](Function_2/Week_05/cohort/exploration-review.ipynb)
and [cohort model predictions](Function_2/Week_05/cohort/model_predictions.ipynb) are
separate, executed copies of the official notebooks. They use 19 observations:
the 14 official rows plus five accepted peer returns from the pinned 20 October
cohort snapshot. No peer repository refresh is implied. The official notebooks,
data and provisional proposal remain unchanged.

The model copy compares the same seven model families, scores the same 14 official
held-out targets with and without peer training rows, and compares both fitted
policies on one common candidate pool. Its final discussion distinguishes the
new exploratory alternative from the official proposal. Figures live under
`cohort/figures/`, alongside the official version's `official/figures/`, with
each version's own local coverage cache. The pooled CSV and detailed
source audit remain local and Git-ignored; see the
[data notes](../data/README.md#function-2-week-5-cohort-comparison).

### Function 3: retained cohort comparison

In `Function_3/Week_05/cohort/`, [cohort exploration review](Function_3/Week_05/cohort/exploration-review.ipynb)
and [cohort model predictions](Function_3/Week_05/cohort/model_predictions.ipynb) are
executed copies using **24 observations**: the 19 official rows and five accepted
peer returns from the same pinned 20 October snapshot. Official data, model
results and proposal are preserved. Each version has its own `figures/` and
local coverage cache alongside its notebooks.

The comparison retains all three inputs, the same seven model families, and
conditional 3D plots. It scores the same 19 official targets with and without
peer training rows, and compares both policies on one common candidate pool.
The shared-length-scale GP becomes preferred, while the separate-length-scale
GP's paired error increases. The week-level [report](Function_3/Week_05/report.md)
records the low-x3 exploratory alternative and its limitations. Settings remain
at the top of each notebook, with calculations in shared helpers. Function 3's
course description does not state that it is noisy, so no noise analysis is
included. See the
[data notes](../data/README.md#function-3-week-5-cohort-comparison) for the local
pooled CSV and pinned source audit.

### Function 4: retained cohort comparison

In `Function_4/Week_05/cohort/`, [observation review](Function_4/Week_05/cohort/observation_review.ipynb)
and [model predictions](Function_4/Week_05/cohort/model_predictions.ipynb) use
**40 observations**: 34 official rows plus six accepted peer returns from the
pinned 20 October snapshot. The peer-reported best is 0.712146, compared with
the official best of -0.129918. Official progress and the saved Week 4 forecast
remain distinct from that pooled evidence.

The same five established model families are compared on identical official
targets. Peer training rows improve kernel ridge's RMSE but increase the GP's;
the GP remains the strongest of those methods. The [report](Function_4/Week_05/report.md)
contains the results, four-coordinate proposal profiles and the common-candidate
comparison, including its search sensitivity. See the
[data notes](../data/README.md#function-4-week-5-cohort-comparison) for the local
snapshot and checksum verification.

The course lifecycle for the original observation-only rollover is listed below.
The model notebooks for Functions 1–4 follow the same ten steps through
candidate comparison and hypothetical or proposed next inputs; none performs
a portal submission. Function 1's report also records its distinct magnitude
target and retained coverage plan.

1. **Define the goal and scope** — review the fourth return and prepare the next week's evidence.
2. **Gather the data** — retain the results email and original cumulative attachments.
3. **Explore the data** — regenerate output, coverage, progress and input-profile views.
4. **Clean and preprocess the data** — validate dimensions, bounds, precision and cumulative history; add each return once.
5. **Select and engineer features** — retain the existing ordered input coordinates; no new features are required.
6. **Define the machine-learning task** — not applicable to new modelling here; the existing regression/optimisation task is unchanged.
7. **Partition the data** — not applicable to descriptive observation reviews; no model is evaluated on these snapshots.
8. **Select and train candidate methods** — not applicable; Week 5 fitting is separate work.
9. **Evaluate and interpret the results** — compare measured returns, incumbents, ranks and saved pre-return forecasts.
10. **Deploy and iterate** — no deployment or portal submission applies; carry this evidence into the next query review.

## Previous workspace: Week 4 observation reviews and model studies

Each `Function_N/Week_04/` notebook expects a local `observations.csv`
with all initial observations and the three confirmed weekly returns. Expected
row counts for Functions 1–8 are 13, 13, 18, 33, 23, 23, 33 and 43
(199 total). The schema remains `observation_id,source_round,x1,...,y`.

These are independent snapshots of the accumulated data as of 14 October 2026.
They are Git-ignored and are not supplied by a fresh checkout. Follow the
[recovery instructions](../data/README.md#recovering-earlier-snapshots) before
running the notebooks on a new machine.
See the [data notes](../data/README.md#week-4-notebook-snapshots) for provenance
and verification. Earlier weekly snapshots and notebooks remain unchanged.

Functions 1–3 have `exploration.ipynb` and `model_predictions.ipynb`, with saved
executions and figures. Functions 4–8 use `observation_review.ipynb` followed by
`model_predictions.ipynb`. Their observation reviews retain the output number
line, distinguish initial observations from returned queries, track the best
observed output across rounds, and compare the strongest full input profiles.
All five observation reviews and all eight model notebooks have saved executions
and figures. Week 4 submission was confirmed on 20 October 2026.

Functions 1–3 keep measured-output and coverage reviews in exploration, with
fitted surfaces, validation, uncertainty and hypothetical model-led queries in
model predictions. The two-input functions share contour and terrain plots;
Function 3 uses coordinate curves and conditional planes through its three-input
space. Their actual next queries still follow the saved coverage sequence.

Functions 1–3 skip the first two evaluated points of the saved Week 2
shortlists. Function 1 has two planned points left; Functions 2 and 3 each
have one. Functions 4–8 retain their modelling and candidate-search settings.
The project owner reviewed the Week 4 runs and retained the existing strategies.
Function 7's new best is recorded in its observation review. The eight selected
inputs are retained in the [Week 4 submission file](../submissions/Week_04/submissions.txt).

Use the capstone-local `.venv` kernel and each notebook's own week directory
as the working directory. For Functions 1–3, run exploration first; for
Functions 4–8, run observation review first. Continue in model predictions.
The CSVs retain full float64 precision and the new notebooks
load them with `float_precision="round_trip"`. Ten weekly query opportunities
were available per function at the start of Week 4. All eight Week 4 inputs
were submitted; their outputs are now recorded in the round 4 results and
reviewed in the Week 5 notebooks above.

## Weekly output review convention

Use `Shared/output_helpers.py` for the printed review and reuse the same report
in the observed-output chart caption. State the returned value and its actual
rank together, for example `rank 5/17 (1 = highest output)`, then compare it with
the earlier output range. Keep the rank definition beside the actual rank;
do not present `rank 1` as a standalone summary of the latest result.

When discussing percentages, distinguish earlier observations strictly below
the new value from the chart's share of all observations at or below it,
including the new result. Keep the next-query commentary brief and grounded in
the result; reuse the saved shortlist unless the evidence justifies changing it.

## Previous work: Week 3

`Function_N/Week_03/` retains the analyses that selected the eight
[Week 3 inputs](../submissions/Week_03/submissions.txt). Their fixed snapshots
contain 191 observations through round 2. Submission was confirmed on
12 October 2026; the return arrived on 14 October. All eight inputs matched,
and Function 7 improved its incumbent. The saved pre-submission wording and
outputs remain historical. See the [submission log](../submissions/README.md).

## Previous work: Week 2

`Function_N/Week_02/exploration.ipynb` exists for all eight functions. Each
reviews the round 1 return and compares geometric coverage batches using shared
helpers in `Shared/`. Functions 1–3 selected the first points of four-, three-
and three-point batches respectively for Week 2.

Functions 4–8 also contain `Week_02/model_predictions.ipynb`. These compare
regression models with leave-one-out validation and select one next input using
a Gaussian-process upper confidence bound. The saved outputs document model
errors, candidate comparisons and limitations. The
[methodology guide](../docs/methodology.md#week-2-approach-and-submitted-inputs) summarises the
Week 2 methods; the [submission log](../submissions/README.md) now records
its confirmed results.

Run each Week 2 notebook with its own directory as the working directory and
its local `observations.csv` beside it. These CSV files are ignored by Git;
populate them with observations through round 1 only, as described in
[the data notes](../data/README.md#recovering-earlier-snapshots). The expected
row counts are 11, 11, 16, 31, 21, 21, 31 and 41 (183 total).
Coverage caches are local and keyed to their data, search code and settings.
The superseded practice notebooks are retained in Git history; the
function/week folders and shared helpers are the maintained workflow.

The sections below describe the historical Week 1 studies.

## Function 1 exploration

[`01-data-validation-and-exploration.ipynb`](Function_1/Week_01/01-data-validation-and-exploration.ipynb)
is a finished descriptive first look at Function 1: all ten observations, ranked
locations, sampling gaps and output magnitudes, with a second scale comparison
excluding the largest-magnitude output from the charts only. It then uses
sequential maximin sampling to propose the first new point, with a comparison
against the central gap and a map of the selected location. A boundary trade-off
then compares average coverage from the corner, an inset point and the centre.
Finally it optimises that average directly and proposes `(0.468429, 0.435440)`.
The taper strategy explains why this first query prioritises coverage and how
later observations can justify concentrating on a promising region. A closing
comparison identifies what changes when coordinate-pair plots become projections.
No portal submission is made. It contains brief plot calls;
loading, basic checks and plotting live in
[`initial_exploration.py`](../src/initial_exploration.py).

Run from the capstone repository root using its existing environment:

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py
```

The runner saves an executed notebook, six PNG figures and a self-contained
`analysis.html` under the ignored `.runtime/function-1-initial-analysis/`
directory. The HTML hides code and embeds the charts, so it can be opened on
another computer without Python or the repository. The source notebook has no
saved outputs; the full supplied data remain local.

This notebook's prose describes Function 1 specifically. The other functions
have their own descriptive notebooks and reuse the plotting helpers. With
eight inputs there are 28 distinct pairs. Pairwise gap maps describe projected
coverage, not coverage of the full eight-dimensional space.

[`coverage_optimisation.py`](../src/coverage_optimisation.py) contains the
two-dimensional area integral and search. Its focused checks use standard
`unittest`: `.\run-python.ps1 -m unittest discover -s stage-2-bbo/tests` from the repository
root, using the same environment.

## Planning several coverage points

[`01b-function-1-batch-coverage.ipynb`](Function_1/Week_01/01b-function-1-batch-coverage.ipynb) explores
jointly selecting N = 2 and N = 3 points, with N = 1 as the reference. It compares
joint and sequential selection, plots remaining gaps on a common colour scale,
and reports measured computation times. Run:

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py --batch-coverage
```

The self-contained HTML, executed notebook, figure and `study.json` are saved to
`.runtime/function-1-batch-coverage/`. Computation and presentation helpers live in
[`coverage_optimisation.py`](../src/coverage_optimisation.py) and
[`batch_coverage_analysis.py`](../src/batch_coverage_analysis.py).

## Function 2 exploration

[`01c-function-2-initial-exploration.ipynb`](Function_2/Week_01/01c-function-2-initial-exploration.ipynb)
shows all ten supplied observations, ranked locations, sampling gaps and ordered
outputs on their original and logarithmic-magnitude scales. Its observations
distinguish the course's noisy log-likelihood description from what the small
sample establishes. Its taper discussion connects the upper-left coverage gap
with the hypothesis of a promising region near `x1 = 0.7`, and frames the move
from learning towards fine tuning. It also establishes what to compare as
dimensionality increases. The selection section fits an x1-only explanation and
a local two-input explanation, maps coverage benefit and standardised predictive
disagreement, and compares mixtures of the two scores. Noise, predictive checks
and a less restrictive two-input fit expose sensitivity to the modelling choices.
All observations are retained; no portal query is submitted.

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py --function 2
```

The executed notebook, five PNG figures, `selection-study.json` and self-contained HTML are saved under
`.runtime/function-2-initial-analysis/`. Loading and plotting reuse
[`initial_exploration.py`](../src/initial_exploration.py); the notebook contains
short calls and descriptive prose. Fitting, scoring, search and additional plots
live in [`function_2_selection.py`](../src/function_2_selection.py).

## Function 2 decision risk

[`01d-function-2-decision-risk.ipynb`](Function_2/Week_01/01d-function-2-decision-risk.ipynb) replaces
the coverage/hypothesis weighting question with expected shortfall of the final
recommendation. It calculates finite-set knowledge-gradient values under three
models and compares eight first queries followed by twelve simulated queries
under a declared taper policy. Model, noise, grid and simulation limitations are
explicit; the final recommendation may be an unqueried point in the finite pool.

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py --function 2 --decision-risk
```

The executed notebook, two figures, `risk-study.json` and standalone HTML are
saved to `.runtime/function-2-risk/`. The helper is
[`function_2_risk.py`](../src/function_2_risk.py). No portal evaluations are used.

## Function 3 exploration

[`01e-function-3-initial-exploration.ipynb`](Function_3/Week_01/01e-function-3-initial-exploration.ipynb)
shows all fifteen observations, all three ranked coordinate-pair projections,
projected sampling gaps and three slices measuring distance in the full cube.
Ordered raw/log-magnitude charts include a second view without the worst output.
Input/output plots and a small correlation sensitivity comparison show how that
observation affects the apparent x3 trend. The taper discussion identifies
coverage gaps and competing explanations without selecting a query or fitting a
model.

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py --function 3
```

The executed notebook, six PNG figures, `exploration-summary.json` and standalone
HTML are saved under `.runtime/function-3-initial-analysis/`. The source notebook
remains unexecuted. Helpers live in
[`multidimensional_exploration.py`](../src/multidimensional_exploration.py) and
[`initial_exploration.py`](../src/initial_exploration.py).

## Remaining explorations and knowledge-gradient studies

`01-function-N-initial-exploration.ipynb` covers Functions 4–8. Each displays all
supplied rows, every coordinate-pair projection in readable groups, projected
gaps on common scales, a full-space coverage summary and output-scale comparisons.
The prose identifies the function's observed patterns and their limitations.

`02-function-N-decision-risk.ipynb` covers Functions 1 and 3–8. These compare
additive effects with local and separate-length interactions, checking held-out
prediction, noise, candidate pools and a thirteen-query taper policy. A larger
pool recomputes the conservative decision criterion; the selected point also
appears in the bounded-pool rollout. Function 1 deliberately retains coverage
after an inconclusive raw-output KG comparison. Function 2 uses its existing
`01d` study.

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py --function 8
.venv\Scripts\python.exe stage-2-bbo/scripts/run_initial_analysis.py --function 8 --decision-risk
.venv\Scripts\python.exe stage-2-bbo/scripts/build_first_query_review.py
```

To compute all remaining risk studies before rendering, use:

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/run_risk_studies.py
```

Numerical results are reused only when the supplied data and numerical source
fingerprints match. Changed report prose or plotting code does not repeat the
expensive calculations. Reading copies and executed notebooks remain under
`.runtime/`; these Week 1 source notebooks retain no outputs. The final local
review page links all sixteen exploration/risk reports and includes the eight
portal strings.

## Originally planned later notebook sequence

These filenames are a plan, not existing notebooks. Current weekly analyses
use the `Function_N/Week_XX/` layout described above.

2. `02-gaussian-process-baseline.ipynb`
3. `03-acquisition-comparison.ipynb`
4. `04-iterative-optimisation.ipynb`
5. `05-final-analysis.ipynb`

The iterative notebook should be rerunnable from the observation log rather
than depending on hidden notebook state.
