import joblib, numpy as np
clf = joblib.load("posture_rf.joblib")
L, R, F, T, V, offs, off = [], [], [], [], [], [], 0
for e in clf.estimators_:
    t = e.tree_
    offs.append(off)
    L.append(np.where(t.children_left < 0, -1, t.children_left + off))
    R.append(np.where(t.children_right < 0, -1, t.children_right + off))
    F.append(t.feature)
    T.append(t.threshold)
    v = t.value[:, 0, :]
    V.append(v / v.sum(axis=1, keepdims=True))
    off += t.node_count
np.savez("rf_arrays.npz",
         classes=clf.classes_.astype(str), offs=np.array(offs),
         left=np.concatenate(L), right=np.concatenate(R),
         feat=np.concatenate(F), thr=np.concatenate(T),
         val=np.concatenate(V))
print("trees", len(offs), "nodes", off, "classes", list(clf.classes_))
