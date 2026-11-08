"""Camera-ready analysis (cached results only, no LLM calls or retrieval). Usage: python -m src.selector_family_analysis [repo_root]

Selector-family comparison (paper Table 7). Recovery computed two ways:
  'paper'      = orig + max TRUE utility among accepted (what Table 6 MS MARCO row uses)
  'deployable' = orig + utility of the single highest-PREDICTED accepted candidate
"""
import sys, csv, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score

root = sys.argv[1] if len(sys.argv) > 1 else "."
d = np.load(f"{root}/results/selector_features_checkpoint.npz", allow_pickle=True)
X, y, u, g = d["X"], d["y_binary"], d["y_utility"], d["groups"]
rows = list(csv.DictReader(open(f"{root}/results/oracle_experiment.csv")))
orig = np.array([float(r["orig_ndcg10"]) for r in rows]); orc = np.array([float(r["oracle_ndcg10"]) for r in rows])
qids = [r["qid"] for r in rows]
assert len(X) == 8 * len(rows) and all(g[8*i] == q for i, q in enumerate(qids))
U = u.reshape(-1, 8)
print(f"pairs={len(X)} pos_rate={y.mean():.3f} orig={orig.mean():.4f} oracle={orc.mean():.4f}")

models = {
 "LR (paper)": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
 "LR std+isotonic": lambda: CalibratedClassifierCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), method="isotonic", cv=3),
 "GBDT": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=0),
 "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1),
 "MLP(32,16)": lambda: make_pipeline(StandardScaler(), MLPClassifier((32,16), alpha=1e-3, max_iter=2000, early_stopping=True, random_state=0)),
}

def recov(P, thr):
    acc = P > thr
    paper = np.where(acc.any(1), np.where(acc, U, -np.inf).max(1), 0.0)
    best = np.where(acc, P, -np.inf).argmax(1)
    dep = np.where(acc.any(1), U[np.arange(len(U)), best], 0.0)
    H = (orc - orig).mean()
    return paper.mean()/H*100, dep.mean()/H*100, acc.any(1).mean()*100

nq = len(rows); res = {}
for name, mk in models.items():
    aucs, aps, rp, rd, ex = [], [], [], [], []
    for seed in range(5):
        P = np.zeros(len(X))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(np.arange(nq)):
            m = lambda idx: (np.repeat(idx*8, 8) + np.tile(np.arange(8), len(idx)))
            clf = mk().fit(X[m(tr)], y[m(tr)]); P[m(te)] = clf.predict_proba(X[m(te)])[:, 1]
            aucs.append(roc_auc_score(y[m(te)], P[m(te)])); aps.append(average_precision_score(y[m(te)], P[m(te)]))
        P8 = P.reshape(-1, 8)
        # threshold: 0.5 for balanced models; for calibrated/unbalanced use base-rate-matched top quantile
        thr = 0.5
        a, b, c = recov(P8, thr); rp.append(a); rd.append(b); ex.append(c)
    res[name] = P8
    print(f"{name:18s} AUROC {np.mean(aucs):.3f}±{np.std(aucs):.3f}  AUPRC {np.mean(aps):.3f}  "
          f"recovery paper-metric {np.mean(rp):+.1f}%  deployable {np.mean(rd):+.1f}%  expanded {np.mean(ex):.0f}%")

# threshold sweep for deployable recovery, LR paper
print("\nLR(paper) deployable recovery vs threshold:")
P = res["LR (paper)"]
for thr in [0.5, 0.6, 0.7, 0.8, 0.9]:
    a, b, c = recov(P, thr); print(f"  thr={thr}: paper {a:+.1f}%  deployable {b:+.1f}%  queries expanded {c:.0f}%")
