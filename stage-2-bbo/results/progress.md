# Results and progress

[The introduction](../README.md) explains the experiment in plain language.
The [round 11 record](../submissions/round-11-results.json) contains the eight
returns received on 4 December. The [observation notebook](../notebooks/round_11_observations.ipynb)
shows the three new bests. The [forecast review](../notebooks/round_11_forecast_review.ipynb)
checks the score predictions and the [cohort comparison](../notebooks/round_11_cohort_comparison.ipynb)
compares bests at the available publication cutoffs.

This page records measured outcomes through round 6, received on **2 November
2026 at 07:28 GMT** and ingested on 5 November. All eight Week 6 inputs match
the submitted batch and the cumulative attachments match the earlier history.
The official total is **223 observations**. Functions 1, 2, 6, 7 and 8 have new
numerical incumbents; Function 1 remains practically zero. Seven queries remain
per function, including Week 7. The [Week 7 notebooks](../notebooks/README.md#current-work-week-7-reviews)
have independent snapshots and saved observation/model runs. The [Week 6
selection record](../submissions/Week_06/README.md) preserves the forecasts and
decision evidence used before these results arrived.

## Week 5 discussion and retrospective studies

The project owner confirmed posting the [Week 5 discussion
draft](../docs/week-05-discussion-draft.md) on **29 October 2026**. It addresses
the seven reflection criteria using the [eight surrogate
studies](week-05-surrogate-comparison.md), which were run after the fifth-query
submission using the 207 official observations through round 4. Discussion
posting is separate from query submission; these retrospective studies predate
the round 5 returns received on 30 October.
No marked result or completion of the peer-comment requirement is recorded.

The following study findings describe the evidence available on 29 October,
before the fifth-query returns.

F5's upper-corner score of **8662.405001** remains the measured best. Two later
nearby returns were lower, and all four fitted neural derivatives at the corner
were positive; the bounded ascent trial accepted no steps. This supports the
working hypothesis that the permitted boundary corner may be at or near the
maximum, without proving a global maximum.

F3's RBF classifier uses 14 of 19 observations as support vectors, but its
leave-one-out predictions label all 19 bad and miss all five good results
(50% balanced accuracy). The support-vector count alone does not invalidate
classification. The predictive evidence argues against using this fitted
classifier to guide queries, without ruling out all classification approaches.

## How to read progress

The aim is to raise the **best observed output** for each function. A returned
score can be lower than that best; the best-so-far line then stays flat. A flat
line does not mean nothing was learned, but it does mean no higher output has
been observed. The true global maxima are unknown.

![Best observed output for each of the eight functions at the start and after rounds 1–6; seven functions have improved numerically, while Function 3 remains at its starting best.](figures/best-observed-progress.png)

*Every panel has its own output scale. Read changes within a panel; heights and
slopes cannot be compared across functions. The chart uses the full-precision
values in the round result records; dots mark the recorded bests and lines
join the checkpoints. Round 6 raises the numerical bests for Functions
1, 2, 6, 7 and 8; Function 1's scores remain practically zero.*

Values are rounded for readability; the structured records retain full precision.

| Function | Starting best | Best after round 1 | Best after round 2 | Best after round 3 | Best after round 4 | Best after round 5 | Best after round 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.710875e-16 | 7.710875e-16 | 7.710875e-16 | 7.710875e-16 | 7.710875e-16 | 7.710875e-16 | 2.170913e-14 |
| 2 | 0.611205 | 0.611205 | 0.611205 | 0.611205 | 0.611205 | 0.611205 | 0.723058 |
| 3 | -0.034835 | -0.034835 | -0.034835 | -0.034835 | -0.034835 | -0.034835 | -0.034835 |
| 4 | -4.025542 | -2.738157 | -0.129918 | -0.129918 | -0.129918 | 0.650130 | 0.650130 |
| 5 | 1088.859618 | 3933.145724 | 8662.405001 | 8662.405001 | 8662.405001 | 8662.405001 | 8662.405001 |
| 6 | -0.714265 | -0.378691 | -0.378691 | -0.378691 | -0.378691 | -0.378691 | -0.328192 |
| 7 | 1.364968 | 1.405759 | 2.075222 | 2.552418 | 2.618968 | 2.618968 | 2.739375 |
| 8 | 9.598482 | 9.598482 | 9.598482 | 9.598482 | 9.598482 | 9.598482 | 9.782943 |

## Round 6 results

The **2 November 2026, 07:28 GMT** results email contains all six rounds.
All eight new inputs match `Week_06/submissions.txt`; only those eight returns
were added, giving **223 observations**. Earlier weekly snapshots are unchanged.

| Function | Returned output | Rank (1 = highest output) | Best observed after round 6 | Improved incumbent? |
| --- | ---: | --- | ---: | --- |
| 1 | 2.170913e-14 | 1/16 | 2.170913e-14 | Yes, numerically; practically zero |
| 2 | 0.723058 | 1/16 | 0.723058 | Yes |
| 3 | -0.121417 | 19/21 | -0.034835 | No |
| 4 | 0.489906 | 2/36 | 0.650130 | No |
| 5 | 1616.625747 | 6/26 | 8662.405001 | No |
| 6 | -0.328192 | 1/26 | -0.328192 | Yes |
| 7 | 2.739375 | 1/36 | 2.739375 | Yes |
| 8 | 9.782943 | 1/46 | 9.782943 | Yes |

Function 6's focused neural-led query produces its first improvement since
round 1. Function 8 first exceeds its starting best. Function 4 supplies a
second nearby positive result despite its saved negative GP mean. Function 5's
exploration beats every starting observation but remains far below the
incumbent; both saved model means underpredicted it substantially. Function 3
is third from last and misses both saved model means.

See the [round 6 record](../submissions/round-06-results.json), [Week 7 review](week-07-review.md)
and [data notes](../data/README.md#week-7-notebook-snapshots). The sixteen Week 7
observation/model notebooks have saved executions, regenerated figures and
new offline GP/neural explorers. Forecast comparisons use the final Week 6
selection, including the changed inputs for Functions 1, 5 and 6; those
forecasts are never reconstructed from round 6 data. The new candidates are
provisional and unsubmitted. Seven query opportunities remain, including Week 7.

## Previous results: round 5

The Week 5 results email arrived on **30 October 2026 at 14:57 GMT**. All eight
inputs match `Week_05/submissions.txt`. The five-round cumulative attachments
agree exactly with the retained earlier returns. Only the eight new observations
were added, giving **215 observations**; earlier weekly snapshots remain unchanged.

Function 4 improves from `-0.12991814521724931` to `0.6501304054949952`, a gain of
`0.7800485507122445`. No other incumbent changes. See the [round 5 result
record](../submissions/round-05-results.json) and [Week 6 data
notes](../data/README.md#week-6-notebook-snapshots).

| Function | Returned output | Rank (1 = highest output) | Best observed after round 5 | Improved incumbent? |
| --- | ---: | --- | ---: | --- |
| 1 | -1.386359e-94 | 11/15 | 7.710875e-16 | No |
| 2 | 0.322508 | 4/15 | 0.611205 | No |
| 3 | -0.098369 | 12/20 | -0.034835 | No |
| 4 | 0.650130 | 1/35 | 0.650130 | Yes |
| 5 | 8283.828104 | 4/25 | 8662.405001 | No |
| 6 | -0.651572 | 3/25 | -0.378691 | No |
| 7 | 2.458557 | 3/35 | 2.618968 | No |
| 8 | 9.218300 | 5/45 | 9.598482 | No |

The Week 6 notebooks retain the established exploration pattern for Functions
1–3 and measured-output, progress and full-input profiles for Functions 4–8.
Forecast checks use the preserved Week 5 selection record at the actual
submitted point, including the cohort-informed fits for Functions 2 and 3 and
the official common-pool choice for Function 4. No model is refitted in these
reviews. Function 1's fixed coverage shortlist is complete; eight weekly query
opportunities were available per function at preparation, including Week 6;
seven remain after the confirmed sixth submission.

The subsequent [Week 6 model review](week-06-model-review.md) now records all
eight provisional next queries, with neural comparisons and offline GP/neural
input explorers. Function 1 has moved to signed-score GP UCB after completing
its fixed coverage plan. Neural ensembles have lower held-out error for
Functions 5 and 6; selected GPs lead for the other six. These fitted results
do not add measured observations or confirm any portal submission.

The [Week 6 selection review](../submissions/Week_06/README.md) has subsequently
finalised all eight inputs, submitted with owner confirmation on **31 October
2026**. It retains Functions 2–4, 7 and 8, follows Function 1's central-region
hunch using its signed-mean candidate, switches Function 5 to one global
information query, and chooses Function 6's neural ensemble candidate for one
focused test with a GP cross-check. Its return is recorded in round 6 above;
the pre-submission model outputs remain unchanged.

## Previous results: round 4

The Week 4 results email arrived on **23 October 2026 at 03:53 BST**. All eight
inputs match `Week_04/submissions.txt`. The cumulative attachments contain four
rounds and agree exactly with the retained history. Adding only the eight new
returns gives **207 observations**; earlier snapshots remain unchanged.

Function 7 improves from `2.55241765269229` to `2.6189682154023832`, a gain of
`0.06655056271009308`. No other incumbent changes. See the
[round 4 result record](../submissions/round-04-results.json) and
[Week 5 data notes](../data/README.md#week-5-notebook-snapshots).

| Function | Returned output | Best observed after round 4 | Improved incumbent? |
| --- | ---: | ---: | --- |
| 1 | -9.545890e-172 | 7.710875e-16 | No |
| 2 | 0.131194 | 0.611205 | No |
| 3 | -0.056642 | -0.034835 | No |
| 4 | -1.259160 | -0.129918 | No |
| 5 | 8449.982375 | 8662.405001 | No |
| 6 | -0.917070 | -0.378691 | No |
| 7 | 2.618968 | 2.618968 | Yes |
| 8 | 8.818303 | 9.598482 | No |

All eight Week 5 observation notebooks follow the latest Week 4 pattern, with
executions and figures saved. Function 1's final fixed exploration point has
been submitted; Functions 2 and 3 have completed their shortlists. All eight model studies
and the [Week 5 selection review](../submissions/Week_05/README.md) are complete;
the eight-line input file preserves the submitted inputs. The review selects
pooled candidates for Functions 2 and 3, the official GP's saved common-pool
candidate for Function 4 and new official-data candidates for Functions 5–8.
Eight future weekly queries remain per function after the fifth submission.

## Previous results: round 3

The Week 3 results email arrived on **14 October 2026 at 10:16 BST**. All eight
returned inputs match the saved Week 3 submissions. The three-round cumulative
attachments agree exactly with both earlier returns. Adding only the eight new
observations gives **199 confirmed observations**; the initial data and earlier
weekly snapshots remain unchanged.

Function 7 improved from `2.075221839308756` to `2.55241765269229`, a gain of
`0.477195813383534`. No other incumbent improved. See the
[round 3 results record](../submissions/round-03-results.json) and
[Week 4 data notes](../data/README.md#week-4-notebook-snapshots).

| Function | Returned output | Best observed after round 3 | Improved incumbent? |
| --- | ---: | ---: | --- |
| 1 | 1.972812e-200 | 7.710875e-16 | No |
| 2 | 0.156096 | 0.611205 | No |
| 3 | -0.054209 | -0.034835 | No |
| 4 | -0.347965 | -0.129918 | No |
| 5 | 8525.753289 | 8662.405001 | No |
| 6 | -0.551379 | -0.378691 | No |
| 7 | 2.552418 | 2.552418 | Yes |
| 8 | 8.798303 | 9.598482 | No |

Function 1's small positive return remains below its incumbent; scientific
notation preserves the distinction from zero. Week 4 has thirteen notebooks
using independent CSV snapshots, with initial runs saved pending review.
The existing Week 4 strategies were retained and all eight inputs were submitted,
confirmed on 20 October 2026.

## Previous results: round 2

The Week 2 results email arrived on **8 October 2026 at 18:42 BST**. All eight
returned inputs match the saved Week 2 submissions. The results record covers
**191 observations**. The Week 3 notebooks use a consolidated CSV snapshot of
that round beside each notebook. These local files are Git-ignored and must be
restored or rebuilt on a fresh checkout; see the [data notes](../data/README.md).
Initial observations and earlier analyses are preserved.

Functions 4, 5 and 7 improved their incumbents. Function 5 returned
`8662.405001248297`, up from its previous best of `3933.145723875986`.
The cumulative attachments were reconciled with Week 1 before adding the eight
new observations. See the [round 2 results record](../submissions/round-02-results.json)
and [Week 3 data notes](../data/README.md#week-3-notebook-snapshots).

| Function | Returned output | Best observed after round 2 | Improved incumbent? |
| --- | ---: | ---: | --- |
| 1 | -4.057745e-109 | 7.710875e-16 | No |
| 2 | 0.031095 | 0.611205 | No |
| 3 | -0.051282 | -0.034835 | No |
| 4 | -0.129918 | -0.129918 | Yes |
| 5 | 8662.405001 | 8662.405001 | Yes |
| 6 | -1.124281 | -0.378691 | No |
| 7 | 2.075222 | 2.075222 | Yes |
| 8 | 9.518300 | 9.598482 | No |

Function 1's round 2 output is extremely close to zero, but remains below its
small positive incumbent. The scientific notation preserves that distinction.

## Best inputs from the returned queries

Functions 4–7 have beaten their starting bests. Their current best inputs are
listed below, exactly as evaluated by the portal. Functions 1, 2, 3 and 8 still
have incumbents from the starting data; their locations remain in the authorised
local datasets and analysis notebooks, rather than being copied here.

| Function | Current best evaluated input | Output | Found in |
| --- | --- | ---: | --- |
| 4 | `0.419096-0.406060-0.408855-0.426466` | 0.650130 | Round 5 |
| 5 | `0.999999-0.999999-0.999999-0.999999` | 8662.405001 | Round 2 |
| 6 | `0.344331-0.260596-0.575965-0.745346-0.066311` | -0.378691 | Round 1 |
| 7 | `0.002902-0.196293-0.424115-0.271557-0.287658-0.746916` | 2.618968 | Round 4 |

## Previous results: round 1

The first results email arrived on **5 October 2026 at 00:38 BST**. All eight
returned inputs match the saved proposals. The recorded dataset then contained
**183 observations**. Those historical snapshots are recoverable from Git;
see [recovering earlier snapshots](../data/README.md#recovering-earlier-snapshots).
The round 1 import record documents preservation of the original 175 observations.

Functions **4, 5, 6 and 7** improved their best observed values. The other four
incumbents are unchanged. Values below are rounded for readability; the
[results record](../submissions/round-01-results.json) retains full precision.

| Function | Returned output | Best observed after round 1 | Improved incumbent? |
| --- | ---: | ---: | --- |
| 1 | -0.00550935 | 7.710875e-16 | No |
| 2 | 0.283444 | 0.611205 | No |
| 3 | -0.0564312 | -0.0348353 | No |
| 4 | -2.738157 | -2.738157 | Yes |
| 5 | 3933.145724 | 3933.145724 | Yes |
| 6 | -0.378691 | -0.378691 | Yes |
| 7 | 1.405759 | 1.405759 | Yes |
| 8 | 9.498300 | 9.598482 | No |

Start with the [Function 1 result analysis](../results/function-1-round-01-analysis.md).
Its returned output, `-0.00550934555381189`, is a new minimum; the best observed
value is unchanged. Average sampling distance fell by 7.53776%, while the three
existing GP families still failed to beat the mean baseline on held-out RMSE.
The [Function 2 result analysis](../results/function-2-round-01-analysis.md) records
its fifth-ranked return, unchanged incumbent and stronger held-out support for
the x1-only and flexible models. Its next-query choices remain sensitive to
model and noise assumptions. All eight functions now have Week 2 exploration
notebooks reviewing the returned observation, output scale and sampling gaps.
Functions 4–8 also have Week 2 model-comparison and query-selection notebooks.

See the [round results record](../submissions/round-01-results.json) and
[accumulated data layout](../data/README.md#accumulated-observations-round-3).
The [first-query proposals](first-query-proposals.md) describe historical
pre-evaluation work; their proposal JSON and source arrays remain unchanged.

## Week 4: evaluated

The [saved Week 3 inputs](../submissions/Week_03/submissions.txt) have now been
evaluated. Their submission confirmation was recorded on 12 October 2026; the
return arrived on 14 October. The exact portal submission timestamp was not supplied.

Week 4 copies preserve the existing methods. Functions 1–3 advance to the next
unevaluated points in their saved shortlists; Functions 4–8 retain their model
and acquisition settings for a fresh comparison. Initial runs are saved for
Functions 1–4 exploration and Function 4 model predictions, pending review.
All Week 4 runs have now been reviewed and the existing strategies retained.
Submission was confirmed on 20 October 2026; see the [selected inputs](../submissions/Week_04/submissions.txt).
The return arrived on 23 October and is reviewed in the Week 5 observation notebooks.
See the
[notebook guide](../notebooks/README.md) for the working sequence.

## Inspecting an individual result

The current observation reviews are in each function's `Week_05/` folder.
Function 1 uses `exploration.ipynb`; Functions 2 and 3 use `exploration-review.ipynb`
and continue in `model_predictions.ipynb`; Functions 4–8 use `observation_review.ipynb`.
Their fixed snapshots include all four returned rounds. Earlier `Week_03/` and
`Week_04/` notebooks preserve the evidence used for those weeks' decisions. See
the [notebook guide](../notebooks/README.md).
Standalone round 1 reports for [Function 1](function-1-round-01-analysis.md) and
[Function 2](function-2-round-01-analysis.md) explain how a lower returned score
affected coverage, modelling and the next decision.

Prediction error and acquisition scores are discussed in
[methodology](../docs/methodology.md#week-2-approach-and-submitted-inputs). They
are model diagnostics, separate from the measured optimisation progress here.
