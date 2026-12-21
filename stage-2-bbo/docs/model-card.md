# Model card for the Stage 2 black-box optimisation approach

**Updated 21 December 2026 · eight searches · results through Round 12**

All eight functions have improved on their best starter score. The last confirmed
results arrived on 14 December. I submitted the [final eight queries](../submissions/Week_13/README.md)
on 21 December. Those scores are pending and no queries remain.

## Model description

The aim is to find the highest score I can for each function. Each round I use its
earlier input vectors and scores to choose one new evaluation, called a *query*.
Each vector has two to eight coordinates in the range `0 ≤ x < 1`. The output of
the decision process is one six-decimal vector per function. The portal returns
a single score for each vector.

Early on, I used Gaussian processes (GPs) to estimate the score and uncertainty
at untried inputs. As the evidence accumulated, different questions mattered
for different functions. Could I predict the exact shape of the peak? Would a
repeat give a different score? Which small change did several models agree on?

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

## How the strategy evolved

| Rounds | What changed |
| --- | --- |
| 1–3 | F1’s starter scores offered little guidance, so I chose points far from existing observations. In round two, F4–F8 used separate GPs to favour high predicted scores while allowing for uncertainty. [Early decisions](methodology.md#week-2-approach-and-submitted-inputs) |
| 4–6 | I compared competing forecasts against returns. In round six, both the GP and a small neural network favoured a local F6 candidate over my original proposal. Its score raised the best from −0.378691 to −0.328192. [F6 comparison](methodology.md#worked-example-for-function-6-in-round-6) |
| 7–9 | F1 tested a narrow positive peak. F5 varied one coordinate at a time near its best corner. Round nine produced no new bests across the eight functions. [Round-seven choices](../submissions/Week_07/README.md) · [Round-nine outcomes](../results/week-10-review.md) |
| 10 | Published comparisons changed several choices. I repeated an archived F2 input and moved into the interior on F6 and F7. For F8 the comparison suggested a quadratic. Fitted to the starter data, it predicted all nine subsequent returns to rounding precision. Its peak then scored 10. [Round-ten decision record](../submissions/Week_10/README.md) |
| 11 | I repeated the centre on F2 and tested a two-source model on F1. F7’s return matched the forecast for the earlier candidate that went to the portal. F1, F2 and F7 improved. [Evaluated inputs](../submissions/Week_11/README.md) |
| 12 | On F4 I switched to a local search after a large forecast error. On F6 I changed just the fifth coordinate. On F7 I tested the fitted peak. All three set records. [Decisions](../submissions/Week_12/initial-proposal.md) · [Forecast review](../notebooks/round_12_forecast_review.ipynb) |
| 13 | I used the last queries to try to beat the records already on file. Seven inputs were new to my history. F2 repeated the centre. [Submitted inputs and rationale](../submissions/Week_13/README.md) |

## Performance by function

Gain is the best confirmed score through Round 12 minus the best starter score.
Each row uses that function’s own units. I calculated gains before rounding.
F3’s least negative score is still its Round 8 result. Each function links
to its progress plot and the input that produced its best score.

| Function | Starter best | Round 11 | Round 12 | Best so far | Gain | Best round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [F1](../notebooks/Function_1/Week_13/observation_review.ipynb) | 7.710875e-16 | 1.999999999676 | 1.997610 | 1.999999999676 | 1.999999999676 | 11 |
| [F2](../notebooks/Function_2/Week_13/observation_review.ipynb) | 0.611205 | 0.798650 | 0.754087 | 0.798650 | 0.187444 | 11 |
| [F3](../notebooks/Function_3/Week_13/observation_review.ipynb) | −0.034835 | −0.013621 | −0.014766 | −0.004952 | 0.029883 | 8 |
| [F4](../notebooks/Function_4/Week_13/observation_review.ipynb) | −4.025542 | −0.074293 | 0.738437 | 0.738437 | 4.763979 | 12 |
| [F5](../notebooks/Function_5/Week_13/observation_review.ipynb) | 1088.859618 | 8612.461146 | 8612.508714 | 8662.405001 | 7573.545383 | 2 |
| [F6](../notebooks/Function_6/Week_13/observation_review.ipynb) | −0.714265 | −0.091228 | 0.054781 | 0.054781 | 0.769046 | 12 |
| [F7](../notebooks/Function_7/Week_13/observation_review.ipynb) | 1.364968 | 3.322356465 | 3.322368011 | 3.322368011 | 1.957399707 | 12 |
| [F8](../notebooks/Function_8/Week_13/observation_review.ipynb) | 9.598482 | 9.995000 | 9.995275 | 10.000000 | 0.401518 | 10 |

[Round 11 results](../submissions/round-11-results.json) ·
[Round 12 results](../submissions/round-12-results.json) ·
[Round 12 changes in the best scores](../notebooks/round_12_observations.ipynb)

## Final methods and trade-offs

**F1, F5, F7 and F8 — testing the shape of a peak.** A two-source model, squared
power sums, sign-reversed Hartmann-6 and an additive quadratic respectively
predicted the Round 12 scores within 0.00000001. F5 offered a useful test.
The last two inputs had the same coordinate sum, yet the score rose by 0.047568
when I spread the reduction across two coordinates instead of four. The power
sums predicted that difference.

All four fitted peaks had already been measured. Assuming the best score across
rounds counts, a repeat on a deterministic function can only tie the record.
For each function I chose the untried neighbour with the highest predicted score,
changing one coordinate by 0.000001. All four models predict a small loss. A gain would challenge
the fitted response. The leaderboard formula is unconfirmed.

**F2 and F3 — allowing for variation.** I ranked local inputs by the estimated
chance of beating the record. The official GP models carried half the weight
and each advisory source a quarter. These weights reflect judgement. F2 returned
0.755630 and 0.798650 at `(0.5, 0.5)`. Four of eight archived centre scores beat
both. Including those draws changed the decision from a fresh point to another
repeat. F3 stayed close to its Round 8 best. The model gave the Round 12 input a 72.5%
chance of improvement. It fell short. I use these estimates to rank alternatives
and have too few trials to establish how well the probabilities are calibrated.

**F4 — recovering from a miss.** In Round 11 the combined forecast was 1.0484
and the result was −0.0743. Two local fits predicted 0.729 and 0.736 for the
revised Round 12 input. It scored 0.738437. For the final query I treated the
four coordinates as locally interchangeable and chose a small move that improved
the prediction in all four fits, using official data alone or with one or both
advisory samples. Their forecasts span 0.7473–0.7506. That range measures
model disagreement and gives no guarantee about the final score.

**F6 — estimating the centre.** Restoring the fifth coordinate to its Round 10
value raised the score from −0.091228 to 0.054781. One comparison cannot isolate
the effect of that coordinate from noise. I modelled the score as falling with
the sum of absolute distances from a peak. Repeated fits to simulated noisy
observations suggested a small adjustment with an estimated mean gain of 0.005
over repeating the previous input, compared with residual variation of about 0.05.

## Validation and limitations

In the Round 10 comparison, I tested the models on official observations set aside
from training. If a classmate had published a score at the same input to six decimal
places, I kept that observation out of training too. The comparison used mean
absolute error on F1’s signed-log scale and root mean square error in each other
function’s raw units. Compare models within a function. [Held-out evaluation](../results/week-10-review.md#pooled-validation-and-tabular-transformer-experiment)

In round eight the F2 GP forecast 0.738 with a predictive standard deviation of
0.038. The portal returned 0.532, about 5.4 standard deviations below the forecast.
[Recorded F2 forecast and return](../results/week-09-review.md)

A smooth GP can overlook a narrow peak. Published scores concentrate on promising
regions. When I held out the Round 12 F4 point, the fit with both advisory sources
missed by 0.00056 and the official-only fit by 0.048. I had already used observations
from this region to choose the neighbourhood and models, so this retrospective
check is less independent than forecasting the next return.
[Local validation](../notebooks/Function_4/Week_13/model_predictions.ipynb)

Timing matters when explaining a decision. The two-source fit for F1 came after the
round-ten query. On F7, my AI learning companion later recognised Hartmann-6, a
published six-input test function. Reversing the sign of its output reproduced all
42 official scores through Round 12 to within 8.9 × 10⁻¹⁶.
The recorded reason for the round-ten F7 query was the cluster of archived results.
[Retrospective shape study](../side-quests/round-10-shape-study/README.md)

## Ethical considerations and reproducibility

For Round 13, published current-cohort and 2024 results informed the fits for F2, F3, F4
and F6. On the other four functions I used them to check the fitted scores and
exclude previously tried neighbours. Permission for assessed reuse of these
external observations remains unresolved.
The [datasheet](datasheet.md) identifies the sources and reuse limits. The saved
shortlist, submitted inputs and returned scores let a reader check where my judgement
changed the model’s recommendation. These evaluations measure function scores, so they
tell us nothing about how costs or errors would fall across groups of people. For a
real process, I would agree safe limits with the people bearing the cost and check who
would carry the risk of each proposed trial.

I used AI assistance to develop and check the analyses and generate candidate
inputs. I challenged the proposed repeats at four measured peaks and submitted
the revised recommendations unchanged. The [Week 13 record](../submissions/Week_13/README.md#reproduction-and-data-use)
links the executed notebooks, the dated input sources and the command to reproduce
the forecasts. The [submission confirmation](../submissions/Week_13/submission-confirmation.json)
identifies the exact file to compare with the final return.
