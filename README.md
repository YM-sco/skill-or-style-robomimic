# Skill or Style?

**How much of a smoothness score's agreement with operator tier depends on which operators are compared?**

Yang QIN · MSc DSBA, ESSEC Business School & CentraleSupélec · Advanced Machine Learning

![Hand paths of 270 Can demonstrations by operator; darker means jerkier commands](assets/paths.png)

*Every training demonstration of Can, one line each. Columns are tiers, rows are the two people within a tier. Darker means jerkier commands; V₃ is each person's median.*

Trajectory smoothness is used as a cheap filter for robot demonstrations. In the data used here, each operator belongs to exactly one proficiency tier and each tier has two operators, so a score that recognises *who* is operating also looks as if it recognises *how well*. This repository separates the two as far as six operators per task allow.

## Findings

1. **The direction of raw smoothness depends on the pair and on scale.** It ranks the better operator lower in 5 of 12 operator pairs. Two of these are clear (B1–W1 and B1–W2 on Square); the bootstrap intervals of the other three include 0.5. Dividing by mean command amplitude leaves 1 of 12.
2. **Operators within one tier can differ more than the tiers do.** Raw smoothness separates the two *better* operators more sharply than it separates better from worse, on all three tasks.
3. **Controlling duration also changes who is compared.** Position jerk appears to become a strong tier signal in narrow duration bands. Almost all of that rise comes from the operators who remain in the band.
4. **Transfer reverses when within-tier differences exceed the tier difference.** A closed-form discriminant, computed from all four operators involved, agrees with the direction of all 12 transfers. It explains the reversals after the fact and does not predict results for unseen operators.
5. **Phase timing on Can does not support a tier interpretation.** Three of four better–worse pairs barely overlap in duration, and two *worse* operators differ from each other more than any better–worse pair.

These results describe the operators in this dataset. No policy was trained, so nothing here shows that a filter raises or lowers task success.

## Data

[robomimic Multi-Human v0.1](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html) contains successful human demonstrations in simulation for Lift, Can and Square. Six operators per task gave 50 demonstrations each. The tiers (better B, okay O, worse W) describe people, not individual trajectories ([Mandlekar et al., §3.2 and Appendix B.1](https://arxiv.org/pdf/2108.03298)).

All analyses use the official training split, 45 demonstrations per operator and task. The other 90 demonstrations come from the same operators and were evaluated once, after the analysis was frozen.

## 1. Pairs and scale

Scores favour shorter duration or lower command variation, measured as the mean norm of third differences of the six motion commands. AUROC compares better with worse, with half credit for ties.

| Task | Duration | Raw smoothness | Normalised smoothness | Holdout · duration | Holdout · raw smoothness |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lift | 0.944 | 0.826 | 0.976 | 0.96 | 0.78 |
| Can | 0.956 | 0.571 | 0.764 | 0.98 | 0.35 |
| Square | 0.932 | 0.404 | 0.550 | 0.98 | 0.34 |

![Smoothness distribution of each operator, and AUROC of each of the 12 operator pairs](assets/people.png)

*(a) Raw V₃ by operator, log scale. The dashed line marks the smoothest half; the numbers give the share of each person's demonstrations inside it. (b) AUROC by operator pair, with 95% percentile intervals from 2000 bootstrap samples of each person's demonstrations. The intervals describe these operators only. The shaded side means the worse operator ranks higher.*

On the holdout set, raw smoothness on Can falls below 0.5. Each tier has only ten holdout demonstrations per task, so these values are imprecise.

Better operators tend to use larger commands, which raw variation penalises. The gain from normalising should not be credited to smoothness alone. On Can and Square, amplitude by itself (0.867 and 0.730) ranks tiers better than normalised smoothness. The choice of denominator also matters. Dividing by first differences instead leaves 4 of 12 pairs reversed.

Within the better tier, the raw score gives B1 over B2 an AUROC of 0.145, 0.067 and 0.019. With operators as the unit of replication, only one of nine tier effects has p < 0.05, before any correction for multiple tests. With two operators per tier this test has little power.

[Pairs and within-tier AUROC](reference/audit/pairs.csv) · [Intervals](reference/audit/pair_ci.csv) · [Other normalisations](reference/audit/normalisations.csv) · [Nested variance](reference/audit/nested.csv)

## 2. Duration bands

Overall AUROC is an exact weighted average of pair AUROCs, so a change between samples splits into a change in pair weights (composition) and a change within pairs.

![Pair weights and AUROC of position jerk as the duration band narrows on Can and Square](assets/flow.png)

| Position jerk | All | Narrowest band | Change | Composition | Within pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Can, 140–175 steps | 0.610 | 0.917 | +0.307 | +0.311 | −0.005 |
| Square, 200–240 steps | 0.430 | 0.894 | +0.464 | +0.477 | −0.012 |

The bands and the rise follow [Bassi (2026)](https://arxiv.org/abs/2610.17427), who compares all 200 better and worse demonstrations per task. This repository uses the 180 in the training split. In the narrowest Square band, all 16 better demonstrations come from B2.

[All bands and scores](reference/audit/bands.csv)

## 3. Transfer to other operators

A logistic regression on five command features is trained on 36 demonstrations per operator, either from the two test operators or from the other two. Both models are tested on the same 9 + 9 demonstrations. Mean AUROC falls from 0.997, 0.977 and 0.982 to 0.506, 0.637 and 0.493. Values are means over five folds and five split seeds, ± sample SD across seeds.

| Test pair | Lift | Can | Square |
| --- | ---: | ---: | ---: |
| B1 vs W1 | 0.997 ± 0.001 | 0.983 ± 0.007 | 0.823 ± 0.010 |
| B2 vs W2 | 0.909 ± 0.011 | 0.999 ± 0.002 | 0.905 ± 0.012 |
| B1 vs W2 | 0.021 ± 0.005 | 0.183 ± 0.016 | 0.024 ± 0.005 |
| B2 vs W1 | 0.098 ± 0.014 | 0.385 ± 0.009 | 0.219 ± 0.014 |

![Four Square operators in the discriminant plane, and calculated against observed transfer](assets/geometry.png)

*(a, b) Square demonstrations in the plane spanned by the tier difference and the shared personal difference. Arrows run from worse to better. Transfer holds when the training and test arrows align and reverses when they are more than 90° apart. (c) AUROC calculated from the discriminant, and observed.*

A shared-covariance Gaussian discriminant, built from the means and covariances of all four operators, including the two being tested, agrees with all 12 directions (correlation 0.95, mean absolute error 0.086). This is a retrospective check, not a forecast for new operators. Swapping the training and test pairs leaves the sign of the underlying inner product unchanged, so the two reversed rows are not independent evidence.

[Transfer results](reference/train/transfer.csv) · [Predictions](reference/audit/predicted_transfer.csv) · [Geometry](reference/audit/geometry.csv) · [Plane coordinates](reference/audit/plane.csv)

## 4. Supporting checks

**Gaussian mixtures.** Clusters fitted without labels, after linear adjustment for log duration, agree with operator identity within tiers (AMI 0.434 ± 0.028, 0.380 ± 0.124 and 0.310 ± 0.028 over five seeds, against permutation 95th percentiles near 0.013). Clusters on duration alone already reach 0.462, 0.248 and 0.192, and the linear adjustment leaves duration information in the gripper feature. The clusters show that identity is present, not that it is independent of duration. [Results](reference/train/ami.csv) · [Plot](assets/04_identity.png)

**Huber regression on Can phase timing.** All four better–worse contrasts are positive, and Huber reduces the largest shift after removing one operator by 37.6% (4.2% with single gripper cycles only). An earlier version of this page read this as a consistent association with tier. The overlap check below does not support that reading.

| Contrast | Shared duration range | Demonstrations in range | Huber | Huber, range only |
| --- | --- | ---: | ---: | ---: |
| B1 − W1 | 123–148 | 19 / 3 | 0.388 | – |
| B2 − W2 | 216–236 | 1 / 3 | 0.433 | – |
| B1 − W2 | none | 0 / 0 | 0.419 | – |
| B2 − W1 | 130–236 | 43 / 22 | 0.129 | 0.193 |
| W1 − W2, same tier | 216–706 | 24 / 40 | 0.596 | 0.840 |

[Overlap and same-tier contrasts](reference/audit/phase_overlap.csv) · [Pair coefficients](reference/train/phase_by_pair.csv) · [Weights](reference/train/phase_weights.csv) · [Plot](assets/06_phase_audit.png)

**What a filter would keep.** Keeping the smoothest half of Square by the raw score retains 4% of B1 (better) and 96% of W2 (worse). After normalisation the figures are 49% and 82%. [Retention by operator](reference/audit/retention.csv)

**What did not work.** An early mixture model on individual time steps reached 0.627 ± 0.005 AUROC on Can against 0.956 for duration. [Scores](reference/train/pilot_scores.csv) · [Failure log](docs/failure_log.md)

## Planned and exploratory analyses

The criteria for transfer, clustering and Huber regression were fixed on 16 December 2026 in a [local analysis plan](docs/analysis_plan_v3.md) (in Chinese). It was frozen by checksum before the training experiments and was not registered externally. Normalisation, duration-band decomposition, nested tests, the closed-form transfer check, overlap checks and the filter simulation were added after the main results were known. They are exploratory and use training demonstrations only.

## Reproduce

On macOS or Linux, with Bash, curl and either [uv](https://docs.astral.sh/uv/) or Python 3.11:

```bash
bash reproduce.sh --check
```

This needs no raw data. It verifies checksums, checks the saved tables and the Can regression equations, and recomputes the ten operator-audit tables from per-demonstration training features.

```bash
bash reproduce.sh
```

The full run downloads about 284 MB from Stanford if needed, verifies it against [sources.json](sources.json), rebuilds every training analysis and compares the results with the archived tables. Set `MH_ROOT` to reuse local files laid out as `lift/mh/low_dim.hdf5`, `can/mh/low_dim.hdf5` and `square/mh/low_dim.hdf5`. Neither command evaluates the raw held-out trajectories again.

| Where | Contents |
| --- | --- |
| [src/operator_audit.py](src/operator_audit.py), [src/path_table.py](src/path_table.py), [src/audit_plots.py](src/audit_plots.py) | Exploratory operator audit and its figures |
| [src/e0.py](src/e0.py), [src/pilot.py](src/pilot.py) | Features and the early time-step model |
| [src/e1.py](src/e1.py), [src/e2.py](src/e2.py) | Pair ranking, transfer, mixtures, permutation tests |
| [src/e3.py](src/e3.py), [src/supplement.py](src/supplement.py), [src/phase_audit.py](src/phase_audit.py) | Gripper phases, Huber IRLS and controls |
| [src/e4_protocol.py](src/e4_protocol.py) | Record of the single held-out evaluation |
| [reference/train](reference/train), [reference/audit](reference/audit), [reference/valid](reference/valid) | Archived training, audit and held-out tables |

The reference run used Python 3.11 on Apple Silicon. Mixture fits can drift slightly on other platforms, and [src/compare.py](src/compare.py) reports the first mismatch per table.

## Data credit

Mandlekar et al., [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://proceedings.mlr.press/v164/mandlekar22a.html), CoRL 2021. Raw trajectories are downloaded from the dataset hosts and are not redistributed here.
