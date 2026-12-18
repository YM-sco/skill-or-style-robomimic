# Skill or Style?

**Do steadier robot commands signal operator proficiency?**

Yang QIN · MSc DSBA · Advanced Machine Learning · CentraleSupélec

A team curating robot demonstrations might prioritize trajectories with smooth commands. What happens when the same rule is applied to a different operator? I tested this on Lift, Can and Square from [robomimic Multi-Human v0.1](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html).

**The strongest result is also the most fragile.** On Lift, the steadier demonstration came from the higher tier in 738 of 743 duration-matched comparisons. All 743 came from the same two operators, reusing 45 and 34 demonstrations. The other three operator pairs had no matches. [Inspect the counts](reference/reference_pairs.csv).

![Operator-pair ranking, matched wins and unique demonstrations on the three tasks](assets/02_pairs.png)

Each row compares one better-tier operator (B) with one worse-tier operator (W). The middle panel retains pairs whose absolute log-duration difference is below 0.15. Hollow markers indicate fewer than ten distinct demonstrations on at least one side. NA means no matches. Matched wins count strict wins, while AUROC gives half credit for ties.

## What the scores measure

A higher score favors shorter duration or lower command variation. Variation is the mean Euclidean norm of third differences of the first six action coordinates. Both scores are fixed without tier labels. AUROC measures how often a better-tier demonstration outranks a worse-tier one.

| Task | Train · shorter | Train · steadier | Holdout · shorter | Holdout · steadier |
| --- | ---: | ---: | ---: | ---: |
| Lift | 0.944 | 0.826 | 0.960 | 0.780 |
| Can | 0.956 | 0.571 | 0.980 | 0.350 |
| Square | 0.932 | 0.404 | 0.980 | 0.340 |

[Training scores](reference/train/fixed.csv) · [Held-out scores](reference/valid/fixed.csv)

Each task has six operators, two per tier. Each contributed 45 training and five held-out demonstrations. The official `valid` split contains new demonstrations from the **same operators**. Each held-out AUROC uses only ten better and ten worse demonstrations. The okay tier is included in the clustering and phase analyses. Operator tier is a proxy for proficiency. These data alone cannot establish which demonstrations improve a downstream policy.

## Three checks on interpretation

1. **Operator transfer.** A separate supervised logistic regression diagnostic holds the evaluation demonstrations and training size fixed, then changes which operators supply the training data. The mean AUROC loss on switching from seen to unseen operators was 0.491 ± 0.005 on Lift, 0.340 ± 0.006 on Can and 0.489 ± 0.006 on Square. These are sample standard deviations across five split seeds. They do not quantify uncertainty over new operators. [Plot](assets/03_transfer.png) · [Results](reference/train/transfer.csv)
2. **Identity within each tier.** Fit Gaussian mixtures without labels and choose the component count and covariance type by five-fold predictive log density. Measure adjusted mutual information with operator identity separately within each tier. Repeat after regressing out log duration, compare with Ward clustering and use 1,000 within-tier permutations per task and representation. [Plot](assets/04_identity.png) · [Results](reference/train/ami.csv)
3. **Sensitivity to gripper cycles.** On Can, replacing least squares with Huber regression reduced the largest leave-one-operator-out coefficient shift by 37.6%. Restricting the sample to single-cycle trajectories reduced that advantage to 4.2%. A control removes the same counts at random within operators. [Stability](reference/train/stability.csv) · [Control](reference/train/s2.csv)

An earlier [Can pilot](reference/train/pilot_scores.csv) scored held-out trajectories within the training split by average state-action log density. It reached 0.627 ± 0.005 AUROC across five initializations, compared with 0.956 for duration. The later clustering analysis asks what information the features retain about operators.

## Reproduce

From the repository root on macOS or Linux, with Bash, curl and either [uv](https://docs.astral.sh/uv/) or Python 3.11 with venv and pip, run

```bash
bash reproduce.sh
```

The script creates a local virtual environment, installs [pinned packages](requirements.txt), fetches approximately 284 MB of data from Stanford if missing, and verifies the byte counts and SHA-256 digests in [sources.json](sources.json). To reuse local files, set `MH_ROOT` to the directory containing `lift/mh/low_dim.hdf5`, `can/mh/low_dim.hdf5` and `square/mh/low_dim.hdf5`.

The full run rebuilds all training analyses and figures, compares nine training summaries with the archived values, and checks the held-out results from saved predictions. The model-selection step includes 9,000 mixture fits. Seeds are 0–4 for repeated fits or splits. The Can pilot and mixture selection use fixed fold assignments with seed 2026. A smoke test stops the mixture search if its estimated runtime exceeds 15 minutes.

For a **quick audit without downloading the HDF5 files**, run

```bash
bash reproduce.sh --check
```

The audit verifies the reference checksums and recomputes ranking, match counts, within-tier agreement and phase coverage from the saved tables. The original holdout was evaluated once. Neither command fits models on it or evaluates its raw trajectories again. The [inference functions](src/e4_protocol.py) document that pass.

| Where | Contents |
| --- | --- |
| [src/e0.py](src/e0.py) and [src/pilot.py](src/pilot.py) | Training masks, features and out-of-fold Can pilot |
| [src/e1.py](src/e1.py) and [src/e2.py](src/e2.py) | Pair matching, transfer, mixture selection, clustering and permutation tests |
| [src/e3.py](src/e3.py) and [src/supplement.py](src/supplement.py) | Gripper phases, Huber IRLS, numerical checks and sensitivity controls |
| [reference/train](reference/train) and [reference/valid](reference/valid) | Archived comparison tables and held-out predictions |
| `results/`, `figures/`, `followup/` | Generated training tables, figures and controls |

The reference run used Python 3.11 on Apple Silicon. Small floating-point changes across platforms can affect mixture fits. [The comparison script](src/compare.py) reports the first mismatch per table. Generated files stay separate from the references.

## Data credit

Mandlekar et al., [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://proceedings.mlr.press/v164/mandlekar22a.html), CoRL. The raw trajectories are obtained directly from the dataset hosts.
