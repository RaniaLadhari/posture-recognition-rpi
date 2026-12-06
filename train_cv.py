"""
train_cv.py - session-grouped cross-validation and training of the Random Forest

Role: training (laptop)
Inputs : dataset/<class>/*.jpg, poses from server.run_pose (NCNN decoder)
Outputs: held-out accuracy; cached feat_<model>.npz; posture_rf_<tag>.joblib when SAVE=1
Env vars: SAVE, plus MODEL, SW, SH read through server.py
"""
import os, re, glob, numpy as np, cv2, joblib
from server import run_pose, MODEL
from features import extract
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import confusion_matrix

tag = os.path.basename(MODEL)
cache = f"feat_{tag}.npz"
if os.path.exists(cache):
    d = np.load(cache)
    X, y, g, own, total = d["X"], d["y"], d["g"], d["own"], int(d["total"])
else:
    rows, total = [], 0
    for cls in sorted(os.listdir("dataset")):
        for p in sorted(glob.glob(f"dataset/{cls}/*")):
            img = cv2.imread(p)
            if img is None:
                continue
            total += 1
            res = run_pose(img)
            if res is None:
                continue
            f = extract(*res)
            if f is None:
                continue
            m = re.match(r"own_(\d+)", os.path.basename(p))
            rows.append((f, cls, int(m.group(1)) / 1000 if m else -1.0, p))
    gname = {}
    for cls in sorted({r[1] for r in rows}):
        ts = sorted((r[2], r[3]) for r in rows if r[1] == cls and r[2] >= 0)
        sid, prev = 0, None
        for t, p in ts:
            if prev is not None and t - prev > 120:
                sid += 1
            gname[p] = f"{cls}-s{sid}"
            prev = t
    names = [gname.get(r[3], r[3]) for r in rows]
    _, g = np.unique(names, return_inverse=True)
    X = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    own = np.array([r[2] >= 0 for r in rows])
    np.savez(cache, X=X, y=y, g=g, own=own, total=total)

print(f"model {tag} | images {total} | usable {len(X)} | own {own.sum()} | groups {len(set(g))}")
clf = RandomForestClassifier(n_estimators=100, max_depth=10,
                             class_weight="balanced", random_state=0)
pred = cross_val_predict(clf, X, y, groups=g, cv=GroupKFold(5))
print(f"held-out accuracy: all {np.mean(pred == y):.1%} | own {np.mean(pred[own] == y[own]):.1%}"
      f" | public {np.mean(pred[~own] == y[~own]):.1%}")
labels = sorted(set(y))
print(labels)
print(confusion_matrix(y, pred, labels=labels))
if os.environ.get("SAVE"):
    clf.fit(X, y)
    joblib.dump(clf, f"posture_rf_{tag}.joblib")
    print("saved", f"posture_rf_{tag}.joblib")
