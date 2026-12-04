# Week 11 submitted inputs and results

**Evaluation confirmed on 4 December 2026 at 12:11 GMT.** The return confirms
seven primary proposals. For F7, I intended to submit the peak identified by
Hartmann-6, but forgot to replace the earlier input in the portal. The point
I submitted came from the four-source model fitted to the 2024 archive.
The portal evaluated `0.201222-0.150353-0.477810-0.275240-0.311726-0.657232` and returned
**3.322356465374949**, exactly the Hartmann-6 score saved for that alternative.
The revised point in the proposal table has a modelled advantage of 0.000011546018.
The submission time is unknown. F1, F2 and F7 set new bests, taking the
official series to 263 observations with two queries per function remaining.
[Eight evaluated inputs](confirmed-inputs.txt) · [Official scores](../round-11-results.json) ·
[Forecast review](../../notebooks/round_11_forecast_review.ipynb)

## Proposal frozen on 3 December 2026

Round 10 supplies 255 official observations. Three queries per function remain, including this batch. The eight lines in the input file follow portal order. F2 deliberately repeats an official input. The other seven are new to the official series. F1 has been evaluated independently in the archive. [Prepared inputs](submissions.txt) · [Frozen forecasts and component weights](proposals.json) · [Round 10 shape study](../../side-quests/round-10-shape-study/round_10_shape_study.ipynb)

## Where the next query goes

| Function | Portal input | Best official score | Week 11 forecast and reason |
| --- | --- | ---: | --- |
| F1 | `0.628540-0.628540` | 1.999996826 | **1.9999999997.** The two-source fit identifies this legal grid maximum 18 ticks away on each axis. The available gain is about 0.00000317. The 2024 archive corroborates the input. |
| F2 | `0.500000-0.500000` | 0.755630 | **Median 0.7822.** Repeat the centre. Its eight archived returns all beat the official score recorded here in Round 10. The repeat-informed forecast gives a 78% chance of a higher return. The Gaussian-process mixture alone gives 35% here and 43% at its preferred new point. |
| F3 | `0.520860-0.629486-0.471253` | −0.004952 | **Median −0.00188.** The estimated chance of beating the record is 76%, against 61% at the incumbent. The move stays close to the best official region. The raw-score component permits positive returns, while every observed return has been negative. |
| F4 | `0.391280-0.392192-0.387230-0.391775` | 0.666090 | **Weighted forecast 1.0484.** The pooled wave model gives 1.336, the official wave model 0.615 and the pooled Gaussian process 0.263. Only the pooled wave model predicts a new record here, making this the most speculative choice. |
| F5 | `0.999353-0.999353-0.999353-0.999353` | 8,662.4050 | **8,612.4611.** The all-upper corner already reached the recovered maximum. Moving all four inputs together tests their combined effect. The predicted loss of 49.94 uses half the 100-point practical margin. |
| F6 | `0.418414-0.366033-0.650506-0.764372-0.094493` | 0.031579 | **Weighted forecast 0.00129.** This is the exact legal maximum of the weighted pyramid surface. Its fitted improvement over the incumbent input is 0.01738, but the Round 10 observation already exceeds the new forecast by 0.03029. |
| F7 | `0.201689-0.150011-0.476874-0.275332-0.311652-0.657301` | 3.313640 | **Formula score 3.322368011.** Sign-reversed Hartmann-6 reproduces all 40 official observations. The revised input gains 0.008728203 over the official best and 0.000011546 over the previous proposal on the same formula. |
| F8 | `0.100000-0.150000-0.158868-0.150000-0.800000-0.500000-0.200000-0.441886` | 10.000000 | **9.99500.** The submitted vertex already scored 10. Move the steepest and shallowest axes together. Each contributes a predicted loss of 0.0025, giving a direct test of the fitted curvature and additivity. |

## What changed in the models

These are judgemental decision weights informed by the previous study’s archived validation, chronological forecasts and shape checks. F2 and F3 optimise the predicted probability that **one noisy return** beats the official record. F1, F4, F6 and F7 target score. F5 and F8 spend an otherwise redundant peak query on a near-peak shape check.

| Function | Models used in the decision |
| --- | --- |
| F1, F5, F8 | 100% on the recovered two-source, four-square and separable quadratic models respectively. All three were refitted to the full official histories. |
| F2 | 50% input-1 Gaussian process, 40% additive and 10% joint. The first won the coordinate validation and the additive model won when whole input-1 levels were held out. At the centre, the eight archive repeats supply eight empirical observations alongside four observations’ worth of weight on the GP forecast. Those archive repeats were excluded from GP fitting. The 78% estimate depends on transfer between cohorts. |
| F3 | 50% raw additive Gaussian process, 40% negative-square additive and 10% negative-square joint. This gives 90% to the best-supported input structure and tests the effect of a zero ceiling. The central 80% interval for one return is −0.01161 to +0.01373 under the mixture. |
| F4 | 65% pooled radial trend with radial and axis waves, 25% official radial trend with axis waves, 10% pooled Matérn Gaussian process. The first model won archive validation and the second won the early official comparison. |
| F6 | 65% pooled symmetric pyramid, 20% official symmetric pyramid and 15% pooled asymmetric pyramid. Every component’s score is a sum of piecewise-linear axis functions. Checking both legal ticks beside every component centre and the two boundaries gives the exact mixture maximum. |
| F7 | 100% on the fixed sign-reversed Hartmann-6 formula. The 30 starters match exactly and the ten weekly returns match to within 8.88 × 10⁻¹⁶. The previous proposal scored 3.322356465 on this formula. The remote rival scores 3.083675766. [Benchmark check](../../side-quests/round-10-shape-study/round_10_shape_study.ipynb#f7) |

For F2–F4, the search includes official observations, archived coordinates, domain corners, a broad Sobol sample and local perturbations. Continuous refinement from twelve spread-out starts is followed by scoring the rounded, six-decimal inputs. The JSON records the shortlisted alternatives and forecasts at the old incumbents. For F5, all four inputs retreat equally until a further grid tick would cross the half-margin loss budget. F7 compares all 15,625 legal inputs within two ticks per axis of the published peak coordinates. For F8, the signs of the two moves maximise distance from the nearest retained observation among the four designs.

## Check against later official returns

Freezing the official training data at Round 6 and forecasting Rounds 7–10 gave the following mean absolute errors. The comparison column predicts the best score known at Round 6 on every input. Archived observations at all official coordinates were excluded from model fitting. The shape selection and weights drew on the completed Round 10 study, so this check is retrospective.

| Function | Weighted model MAE | Round 6 best as forecast |
| --- | ---: | ---: |
| F1 | 9.1 × 10⁻¹⁵ | 1.9972 |
| F4 | 0.07286 | 0.06640 |
| F5 | 3.0 × 10⁻¹² | 527.3620 |
| F6 | 0.05377 | 0.16511 |
| F7 | 5.6 × 10⁻¹⁶ | 0.317649 |
| F8 | 8.9 × 10⁻¹⁶ | 0.14314 |

F4’s leading wave model alone scored 0.05345 on these four returns. Its weighted ensemble did slightly worse than the constant benchmark. For the F2 and F3 GP mixtures, the Brier scores were 0.0821 and 0.000056 respectively for the event that an evaluation beats the fixed Round 6 best. Lower is better. Four nearby returns give limited evidence about the calibration of the Week 11 probabilities.

## Reproduction and provenance

From the Capstone repository root, run the following with the official starters, ten confirmed rounds and the two pinned archives available. Supply a separate output folder to compare a fresh run with the prepared record.

~~~powershell
.\.venv\Scripts\python.exe stage-2-bbo/scripts/prepare_week_11.py --output .runtime/week-11-replay
~~~

The model study used the 2024 archive and 25 November peer snapshot. This is a cohort-informed proposal. The existing project review records the open question about use of external returns for assessment. The generator records the Round 10 source commit and hashes of the input manifest, shape study results and decision script. [Course data-use record](../../docs/capstone-data-policy.md) · [Decision code](../../scripts/prepare_week_11.py) · [Official Round 10 results](../round-10-results.json)
