# Week 13 submitted inputs

**Submission confirmed on 21 December 2026.** The project owner confirmed that all
[eight inputs](submissions.txt) were submitted exactly as recommended, in F1 to F8 order.
The [confirmation record](submission-confirmation.json) includes the file checksum.
The [course allocation](../../docs/module-12-intake.md) is exhausted. The final results
are pending, so the official record remains at 271 observations through Round 12.

## Decision record before submission

The [forecast snapshot](proposals.json) and notebooks preserve the pre-submission
analysis. The confirmation above records the subsequent submission.

The working assumption is that each function keeps its best score across all 13 rounds. The course material reviewed does not specify how the leaderboard combines results.

[Round 12 observations](../../notebooks/round_12_observations.ipynb) · [Forecast review](../../notebooks/round_12_forecast_review.ipynb) · [Cohort comparison](../../notebooks/round_12_cohort_comparison.ipynb) · [Forecasts and alternatives](proposals.json)

| Function | Submitted input | Official best | Decision | Executed notebooks |
| --- | --- | ---: | --- | --- |
| F1 | `0.628539-0.628540` | 1.999999999676 | Lower dial 1 by 0.000001 from Week 11. The two-source model predicts a loss of just 3.04 × 10⁻⁹. | [Observations](../../notebooks/Function_1/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_1/Week_13/model_predictions.ipynb) |
| F2 | `0.500000-0.500000` | 0.798650 | Repeat the centre. It returned 0.755630 in Week 10 and 0.798650 in Week 11. The adjusted estimate of beating the record is 40% here and 25% at the best new local input. | [Observations](../../notebooks/Function_2/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_2/Week_13/model_predictions.ipynb) |
| F3 | `0.532693-0.602508-0.443265` | −0.004952 | Return close to Week 8, with the second dial at 0.602508. Estimated record chance is 57% versus 54% at the incumbent. The official model alone gives 34% at the selected point. | [Observations](../../notebooks/Function_3/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_3/Week_13/model_predictions.ipynb) |
| F4 | `0.415651-0.415651-0.360755-0.415651` | 0.738437 | Refine Week 12. The four local fits predict 0.7473–0.7506. The largest coordinate change is 0.003642. | [Observations](../../notebooks/Function_4/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_4/Week_13/model_predictions.ipynb) |
| F5 | `0.999998-0.999999-0.999999-0.999999` | 8662.405001 | Lower dial 1 by 0.000001 from the Week 2 upper corner. The fitted score falls by about 0.0194 to 8662.3856. | [Observations](../../notebooks/Function_5/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_5/Week_13/model_predictions.ipynb) |
| F6 | `0.417950-0.361634-0.648967-0.770821-0.102447` | 0.054781 | Make a small adjustment near Week 12. The estimated mean is −0.038 versus −0.043 at the incumbent. The residual spread is about 0.05, so another record needs a favourable draw. | [Observations](../../notebooks/Function_6/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_6/Week_13/model_predictions.ipynb) |
| F7 | `0.201690-0.150011-0.476874-0.275332-0.311652-0.657301` | 3.322368011 | Raise dial 1 by 0.000001 from Week 12. The Hartmann-6 formula predicts a loss of about 4.38 × 10⁻¹³. | [Observations](../../notebooks/Function_7/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_7/Week_13/model_predictions.ipynb) |
| F8 | `0.100000-0.150000-0.130000-0.150000-0.800000-0.500000-0.200000-0.600001` | 10 | Raise dial 8 by 0.000001 from Week 10. The fitted quadratic is flattest along this dial and predicts a loss of about 10⁻¹³. | [Observations](../../notebooks/Function_8/Week_13/observation_review.ipynb) · [Model](../../notebooks/Function_8/Week_13/model_predictions.ipynb) |

## What changed after Round 12

The [14 December return](../round-12-results.json) confirmed all eight [reviewed inputs](../Week_12/submissions.txt). F4, F6 and F7 improved. The four structural models for F1, F5, F7 and F8 each predicted the latest return to within 0.00000001.

**Why change four inputs that already look optimal?** If each function keeps its best result, an exact repeat on a deterministic function can only tie the record. A lower result leaves the record intact. For F1, F5, F7 and F8, the search considers every legal move of 0.000001 on one dial from the measured peak, excludes inputs already seen in any of the three samples and selects the highest fitted score left. Numerical ties favour positive steps, then earlier dials. All four fits predict small losses. An improvement would require the hidden response to differ from the fitted surface.

**Why repeat F2?** Identical centre inputs gave different scores in Weeks 10 and 11. Another evaluation can beat both, and four of the eight archived centre returns exceeded the current record.

**F4 offers the clearest improvement.** The official fit and three versions with additional observations all favour the same small move. Each treats the four dials as interchangeable near this peak. The fit using both advisory samples missed the last score by 0.00056 when holding it out. The official-only fit missed by 0.048. The neighbourhood and the models were chosen with knowledge of this region, so the range in the table describes disagreement between fits. The true score could lie outside that range.

**F2, F3 and F6 have noisy returns.** Each official model has half the decision weight. The current cohort and 2024 fits each have a quarter. These are judgement weights. F2 and F3 use the chance of a new record as a ranking score. On F2 the eight archived centre repeats are held out of training and enter the final estimate with the same four-observation model weight used in Week 12. The centre beats the best fresh alternative only after this adjustment. F3 failed to improve last week despite a 72.5% model estimate. Its raw model permits positive values even though every observed score is negative. The small estimated advantage is uncertain. F6 uses the mean score under simulated uncertainty about the peak location.

## Reproduction and data use

The [selection code](../../notebooks/Shared/week_13_review.py) rebuilds 271 official observations from the starters and twelve round records. The [21 December refresh](../../data/README.md#current-cohort-refresh-on-21-december-2026) supplies 410 eligible rows and the [2024 archive](../../side-quests/historical-cohort-2024/README.md) supplies 874. Advisory fits exclude coordinates already in the official history and use one median per remaining location within each sample. They influence F2, F3, F4 and F6. The other four functions use external scores as cross-checks. One published F8 score differs by about 0.00000467. The official observations agree with the fitted quadratic.

The comparison data are self-reported and concentrated in promising regions. The [project’s data-use review](../../docs/capstone-data-policy.md) records the open question about assessed use of external returns. The official record and the recommendations remain separate. The authorised source files and the identified cohort audit stay local.

Run each notebook pair with the capstone kernel after restoring the dated data. To recalculate the eight lines from the capstone repository root without changing the saved batch, run the following command.

~~~powershell
.\run-python.ps1 -c "import sys; sys.path.insert(0, 'stage-2-bbo/notebooks/Shared'); from week_13_review import prepare; print(*(p['portal_input'] for p in prepare()['proposals']), sep=chr(10))"
~~~

## Course workflow for this round

1. **Define the goal and scope** — use the last query for each function to try to beat its best recorded score.
2. **Gather the data** — reconcile the results email, refresh the known repositories and verify the 2024 archive.
3. **Explore the data** — compare trajectories, repeat variability and the best measured inputs.
4. **Clean and preprocess the data** — validate coordinates, isolate conflicts and separate official repeats from external samples.
5. **Select and engineer features** — use each function’s dials and test only the relevant shape assumptions.
6. **Define the machine-learning task** — estimate continuous scores or the chance of beating a record for optimisation.
7. **Partition the data** — compare saved forecasts with Round 12, replay recent observations and hold out local F4 points. The final query remains unevaluated.
8. **Select and train candidate methods** — refit the structural, Gaussian-process and absolute-distance models.
9. **Evaluate and interpret the results** — compare each choice with the incumbent and record model disagreement.
10. **Deploy and iterate** — all eight checked inputs were submitted unchanged. Compare them with the final return when it arrives.
