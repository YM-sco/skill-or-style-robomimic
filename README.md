# Skill or Style?

**Do smoother robot commands signal operator proficiency or individual habits?**

Yang QIN · MSc in Data Sciences & Business Analytics (DSBA) · ESSEC Business School & CentraleSupélec  
Advanced Machine Learning · Individual project

On Lift, a classifier tested on unfamiliar operators averaged **0.506 AUROC**. The average hides four very different results. Two operator pairs retained the expected ranking (0.997 and 0.909). The other two reversed it (0.021 and 0.098). A smoothness filter can favor a particular way of controlling the robot, even when a team wants to select for proficiency.

## What the labels can tell us

[robomimic Multi-Human v0.1](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html) contains successful human demonstrations in simulation. For each task, six people used RoboTurk to provide 50 demonstrations each. Two operators belong to each tier (better, okay, worse). The labels describe people. A person's 50 trajectories share one label regardless of their individual quality.

[Mandlekar et al., §3.2 and Appendix B.1](https://arxiv.org/pdf/2108.03298) describe experience groups and use average trajectory length as a dataset quality proxy. They give no numerical cutoffs for the tiers. Only two people represent each tier, so operator identity and proficiency are confounded. No downstream policy or real robot was evaluated here.

## How useful is smoothness alone?

The two fixed scores favor shorter duration or lower command variation. Variation is the mean Euclidean norm of third differences of the first six command coordinates. This is a command-level proxy for smoothness. Neither score uses tier labels. AUROC compares better against worse with half credit for ties.

| Task | Train · shorter | Train · smoother | Holdout · shorter | Holdout · smoother |
| --- | ---: | ---: | ---: | ---: |
| Lift | 0.944 | 0.826 | 0.960 | 0.780 |
| Can | 0.956 | 0.571 | 0.980 | 0.350 |
| Square | 0.932 | 0.404 | 0.980 | 0.340 |

[Training scores](reference/train/fixed.csv) · [Held-out scores](reference/valid/fixed.csv) · [Pair-level plot](assets/02_pairs.png)

Each task has 270 training demonstrations and 30 held-out demonstrations from the **same operators**. The held-out ranking uses ten better and ten worse demonstrations per task. Duration consistently tracks tier in this sample. Command smoothness changes direction across tasks.

Even a strong matched result can have narrow coverage. On Lift, the better operator was smoother in **738 of 743** comparisons with absolute log-duration difference below 0.15. All came from B2 versus W1, reusing just 45 and 34 demonstrations. The other three pairs had no matches. [Inspect the counts](reference/reference_pairs.csv).

## What happens when the people change?

**Lecture 8 · Grouped evaluation.** If a model relies on operator-specific cues, replacing the training operators should hurt its ranking on the same test demonstrations. This supervised logistic regression diagnostic uses five command features, including smoothness. It is separate from the fixed scores.

For each target pair, train on 36 other demonstrations per target operator or 36 per operator from the complementary pair. Test both models on the same 9 + 9 demonstrations. The table gives **unseen-operator AUROC**, averaged over five folds within each of five split seeds, then summarized as mean ± sample SD across seeds.

| Target pair | Lift | Can | Square |
| --- | ---: | ---: | ---: |
| B1 vs W1 | 0.997 ± 0.001 | 0.983 ± 0.007 | 0.823 ± 0.010 |
| B2 vs W2 | 0.909 ± 0.011 | 0.999 ± 0.002 | 0.905 ± 0.012 |
| B1 vs W2 | 0.021 ± 0.005 | 0.183 ± 0.016 | 0.024 ± 0.005 |
| B2 vs W1 | 0.098 ± 0.014 | 0.385 ± 0.009 | 0.219 ± 0.014 |

B and W denote the better and worse tiers. Each row uses a different training pair. The two transfer directions in each pairing show the same pattern across tasks. This rules out interpreting the near-half averages as uniformly weak ranking. It cannot establish a single global ordering of people. In particular, the **fixed** smoothness score favors B2 over W1 on Lift, while the **learned** rule trained on B1 and W2 reverses that comparison.

[Transfer plot](assets/03_transfer.png) · [All pair results](reference/train/transfer.csv)

**Lecture 6 · Gaussian mixtures.** A mixture fits density without access to proficiency. If the command features encode individual habits, its clusters should distinguish people within tiers even after linear adjustment for log duration. Five-fold predictive log density selected the component count and covariance structure. Adjusted mutual information (AMI) was computed separately in each tier and averaged. With duration-adjusted features, within-tier AMI was 0.434 ± 0.028, 0.380 ± 0.124 and 0.310 ± 0.028 on Lift, Can and Square. Each exceeded the corresponding 95th percentile from 1,000 within-tier permutations. This evidence concerns the five features jointly. It cannot isolate the share attributable to smoothness.

[Clustering results](reference/train/ami.csv) · [Held-out agreement](reference/valid/ami.csv)

## Does timing carry information beyond duration?

**Lecture 2 · Huber regression and IRLS.** If large residuals pull the fitted tier contrast toward a few unusual trajectories, limiting their influence should stabilize the contrast when one person is removed. On Can, the response is the log ratio of steps before the first sustained close command to steps from that close to the first sustained release, adding one to each count. Regressions adjust for log duration. A positive contrast means the better tier allocates relatively more time before closing.

![Can tier coefficients by pair and cumulative proportion of trajectories at or below each IRLS weight](assets/06_phase_audit.png)

- Across the four observed pairs, **all four Huber contrasts were positive**. For B2 versus W1, least squares gave −0.032 and Huber gave +0.129. These comparisons share operators.
- In the pooled training fit, the 24 multiple-cycle trajectories averaged **0.410** weight versus **0.970** for 234 single-cycle trajectories. The 24 lowest weights included 20 multiple-cycle trajectories. The weight calculation uses residuals only. Extra gripper commands may reflect regrasping, but cannot confirm physical contact.
- Of those 24 multiple-cycle trajectories, **21 came from the worse tier**. Downweighting may suppress meaningful difficulty. The largest coefficient shift after removing one operator fell by 37.6% with Huber. With single cycles only, the reduction was 4.2%.

Phase timing therefore has a consistent conditional association across the observed Can pairs. It remains an exploratory candidate for evaluation on new operators. The pair fits use tier labels and cannot serve directly as a label-free quality score.

[Pair coefficients](reference/train/phase_by_pair.csv) · [Final weights](reference/train/phase_weights.csv) · [Cycle counts](reference/train/phase_summary.csv) · [Deletion control](reference/train/s2.csv)

<details>
<summary>Supplementary checks and pilot</summary>

An earlier [Can pilot](reference/train/pilot_scores.csv) scored out-of-fold trajectories by mean state-action log density. It reached 0.627 ± 0.005 AUROC across five initializations against 0.956 for duration. The later clustering analysis asks what information these data retain about operators. [Feature ablations](reference/train/s1.csv), [other transfer designs](reference/train/transfer.csv), [additional clustering representations](assets/04_identity.png) and [single-cycle sensitivity](reference/train/stability.csv) are available separately.

</details>

## Reproduce

From the repository root on macOS or Linux, with Bash, curl and either [uv](https://docs.astral.sh/uv/) or Python 3.11 with venv and pip, run

```bash
bash reproduce.sh
```

The script creates a local virtual environment, installs [pinned packages](requirements.txt), fetches approximately 284 MB of data from Stanford if missing, and verifies the byte counts and SHA-256 digests in [sources.json](sources.json). To reuse local files, set `MH_ROOT` to the directory containing `lift/mh/low_dim.hdf5`, `can/mh/low_dim.hdf5` and `square/mh/low_dim.hdf5`.

The full run rebuilds all training analyses and figures, compares twelve training summaries with the archived values, and checks the held-out results from saved predictions. The model-selection step includes 9,000 mixture fits. Seeds are 0–4 for repeated fits or splits. The Can pilot and mixture selection use fixed fold assignments with seed 2026. A smoke test stops the mixture search if its estimated runtime exceeds 15 minutes.

For a **quick audit without downloading the HDF5 files**, run

```bash
bash reproduce.sh --check
```

The audit checks the Can regression estimating equations and recomputes the final IRLS weights from saved training coefficients. It also verifies the reference checksums and recomputes ranking, match counts, within-tier agreement and phase coverage from the saved tables. The original holdout was evaluated once. Neither command fits models on it or evaluates its raw trajectories again. The [inference functions](src/e4_protocol.py) document that pass.

| Where | Contents |
| --- | --- |
| [src/e0.py](src/e0.py) and [src/pilot.py](src/pilot.py) | Training masks, features and out-of-fold Can pilot |
| [src/e1.py](src/e1.py) and [src/e2.py](src/e2.py) | Pair matching, transfer, mixture selection, clustering and permutation tests |
| [src/e3.py](src/e3.py) and [src/supplement.py](src/supplement.py) | Gripper phases, Huber IRLS, numerical checks and sensitivity controls |
| [Phase audit](src/phase_audit.py) and [figure](src/plot_phase_audit.py) | Coefficients, weight diagnostics and their plot |
| [reference/train](reference/train) and [reference/valid](reference/valid) | Archived comparison tables and held-out predictions |
| `results/`, `figures/`, `followup/` | Generated training tables, figures and controls |

The reference run used Python 3.11 on Apple Silicon. Small floating-point changes across platforms can affect mixture fits. [The comparison script](src/compare.py) reports the first mismatch per table. Generated files stay separate from the references.

## Data credit

Mandlekar et al., [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://proceedings.mlr.press/v164/mandlekar22a.html), CoRL. The raw trajectories are obtained directly from the dataset hosts.
