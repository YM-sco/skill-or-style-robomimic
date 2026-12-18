"""Can pilot. Fit without tiers and join evaluation labels after scoring."""
import h5py
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from base import DATA, SEEDS, check, labels, save

OBS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]


def load(d):
    return np.column_stack([d["obs"][k][:] for k in OBS] + [d["actions"][:]]).astype(float)


def score(demos):
    scores = np.full((len(SEEDS), len(demos)), np.nan)
    for fit, hold in KFold(5, shuffle=True, random_state=2026).split(demos):
        scaler = StandardScaler()
        x = scaler.fit_transform(np.concatenate([demos[i] for i in fit]))
        test = scaler.transform(np.concatenate([demos[i] for i in hold]))
        cuts = np.cumsum([len(demos[i]) for i in hold])[:-1]
        for seed in SEEDS:
            model = GaussianMixture(n_components=8, covariance_type="diag", reg_covar=1e-5,
                                    n_init=1, max_iter=300, tol=1e-3, random_state=seed)
            model.fit(x)
            check(model.converged_, "Can pilot did not converge")
            # Express densities in the original coordinates across folds.
            lp = model.score_samples(test) - np.log(scaler.scale_).sum()
            scores[seed, hold] = [part.mean() for part in np.split(lp, cuts)]
    check(np.isfinite(scores).all(), "missing out-of-fold predictions")
    return scores


if __name__ == "__main__":
    with h5py.File(DATA / "can/mh/low_dim.hdf5", "r") as f:
        ids = sorted(f["mask/train"].asstr()[:], key=lambda s: int(s.split("_")[1]))
        demos = [load(f["data"][d]) for d in ids]
    check(len(demos) == 270 and all(x.shape[1] == 30 for x in demos), "unexpected Can inputs")
    with threadpool_limits(limits=1):
        scores = score(demos)
    ref = labels()
    tier = np.array([ref["can", d]["level"] for d in ids])
    seconds = np.array([len(d) / 20 for d in demos])
    keep = tier != "okay"
    y = tier[keep] == "better"
    baseline = roc_auc_score(y, -seconds[keep])
    output = []
    for seed, v in enumerate(scores):
        auc = roc_auc_score(y, v[keep])
        output.append(dict(seed=seed, n=len(y), gmm_auroc=auc, time_auroc=baseline,
                           difference=auc-baseline,
                           spearman_gmm_vs_seconds_all_270=spearmanr(v, seconds).statistic))
    save("pilot_scores", output)
    print("Can pilot complete")
