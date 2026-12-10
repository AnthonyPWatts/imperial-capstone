# Model card for the Stage 2 black-box optimisation approach

**Round-ten version · eight independent searches · results through 30 November 2026**

## Overview

Each round I choose one set of input values for each of eight functions (F1–F8).
That submission is a *query*. The course portal returns a score, and the aim is to
get a higher one. I call the strategy the *taper* because early queries explore gaps
in the starting data and later ones concentrate on promising regions. For each
function, a Gaussian process (GP) estimates the score and uncertainty at possible inputs.

**One forecast I overruled.** The 2024 cohort published an archive of the inputs
entrants had tried and the scores they received. For F6, one entrant had found four
high scores close together, inside the allowed range. In round ten my GP favoured
a point on the edge, predicting −0.200 there and −0.290 at the centre of those four
inputs. I chose the centre. The portal returned **0.031579**, a new best for me.
That tells me the GP underestimated my chosen point. I didn’t try the edge that
round, so I still don’t know which would have scored higher.
[2024 archive and source records](../side-quests/historical-cohort-2024/README.md) ·
[Saved alternatives and decision](../submissions/Week_10/README.md) ·
[Forecast checked against the return](../notebooks/round_10_forecast_review.ipynb)

## Intended use

The approach supports a person choosing the next experiment on a bounded course
function, with 13 additional evaluations per function and feedback between rounds.
Using a fitted peak as proof of a global optimum, or using these models to set
parameters on real equipment, would go beyond the evidence.

## Strategy across ten rounds

| Rounds | What changed |
| --- | --- |
| 1–3 | F1’s starter scores offered little guidance, so I chose points far from existing observations. In round two, F4–F8 used separate GPs to favour high predicted scores while allowing for uncertainty. [Early decisions](methodology.md#week-2-approach-and-submitted-inputs) |
| 4–6 | I compared competing forecasts against returns. In round six, both the GP and a small neural network favoured a local F6 candidate over my original proposal. Its score raised the best from −0.378691 to −0.328192. [F6 comparison](methodology.md#worked-example-for-function-6-in-round-6) |
| 7–9 | F1 tested a narrow positive peak. F5 varied one coordinate at a time near its best corner. Round nine produced no new bests across the eight functions. [Round-seven choices](../submissions/Week_07/README.md) · [Round-nine outcomes](../results/week-10-review.md) |
| 10 | Published comparisons changed several choices. I repeated an archived F2 input and moved into the interior on F6 and F7. For F8 the comparison suggested a quadratic. Fitted to the starter data, it predicted all nine subsequent returns to rounding precision. Its peak then scored 10. [Round-ten decision record](../submissions/Week_10/README.md) |

## Performance by function

Gain is the highest score observed by round ten minus the best starter score, in each
function’s own units. Five of the eight round-ten queries set new bests. F5’s lower
return was useful too. Moving only its fourth coordinate measured how sharply the score
fell away from the best corner. Figures are rounded. [Full-precision results](../submissions/round-10-results.json)

| Function | Starter best | Round-ten return | Best through round 10 | Gain over starter | Round of best |
| --- | ---: | ---: | ---: | ---: | ---: |
| F1 | 7.710875e-16 | 1.999997 | 1.999997 | 1.999997 | 10 |
| F2 | 0.611205 | 0.755630 | 0.755630 | 0.144425 | 10 |
| F3 | −0.034835 | −0.016160 | −0.004952 | 0.029883 | 8 |
| F4 | −4.025542 | 0.554587 | 0.666090 | 4.691632 | 7 |
| F5 | 1088.859618 | 7934.721425 | 8662.405001 | 7573.545383 | 2 |
| F6 | −0.714265 | 0.031579 | 0.031579 | 0.745844 | 10 |
| F7 | 1.364968 | 3.313640 | 3.313640 | 1.948672 | 10 |
| F8 | 9.598482 | 10.000000 | 10.000000 | 0.401518 | 10 |

To check forecast quality, I tested the models on official observations set aside
from training. If a classmate had published a score at the same input to six decimal
places, I kept that observation out of training too. The comparison used mean
absolute error on F1’s signed-log scale and root mean square error in each other
function’s raw units. Compare models within a function. [Held-out evaluation](../results/week-10-review.md#pooled-validation-and-tabular-transformer-experiment)

In round eight the F2 GP forecast 0.738 with a predictive standard deviation of
0.038. The portal returned 0.532, about 5.4 standard deviations below the forecast.
[Recorded F2 forecast and return](../results/week-09-review.md)

## Assumptions and limitations

A smooth GP can overlook a narrow peak. Published results can also overrepresent
successful regions or repeated trials. F2’s eight archived scores at the same input
ranged from 0.756 to 0.920. My single return near the low end gives little evidence
about how often the high scores recur.

Timing matters when explaining a decision. The two-source fit for F1 came after the
round-ten query. On F7, my AI learning companion later recognised Hartmann-6, a
published six-input test function. Reversing the sign of its output reproduced all
40 official scores to within 8.9 × 10⁻¹⁶.
The recorded reason for the round-ten F7 query was the cluster of archived results.
[Retrospective shape study](../side-quests/round-10-shape-study/README.md)

## Ethical considerations and reproducibility

Another entrant’s search influenced which experiments I spent my own budget on.
The [datasheet](datasheet.md) identifies the sources and reuse limits. The saved
shortlist, submitted inputs and returned scores let a reader check where my judgement
changed the model’s recommendation. These evaluations measure function scores, so they
tell us nothing about how costs or errors would fall across groups of people. For a
real process, I would agree safe limits with the people bearing the cost and check who
would carry the risk of each proposed trial.

The detail I’d add as more results arrive is a count for each function of how often
the score landed more than two predicted standard deviations from the GP forecast.
That would put the F2 miss in context. The weekly notebooks already record the settings
and alternatives. The [observation notebook](../notebooks/round_10_observations.ipynb)
checks which points the portal evaluated, and the [reproduction guide](reproducing-the-analyses.md#week-10-reviews)
gives the data snapshots, environment and commands to rerun the comparisons.
