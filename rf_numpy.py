"""
rf_numpy.py - pure NumPy Random Forest (replaces scikit-learn on the Pi)

Role: Pi server classifier
Inputs : rf_arrays.npz exported from the trained joblib model by export_rf.py
Outputs: predict_proba, predict, classes_ (same results as scikit-learn)
Env vars: none (default array file: rf_arrays.npz)
"""
import numpy as np

class RF:
    def __init__(self, path="rf_arrays.npz"):
        d = np.load(path, allow_pickle=False)
        self.classes_ = d["classes"]
        self.offs = d["offs"].tolist()
        self.left = d["left"].tolist()
        self.right = d["right"].tolist()
        self.feat = d["feat"].tolist()
        self.thr = d["thr"].tolist()
        self.val = d["val"]

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float32).tolist()
        left, right, feat, thr = self.left, self.right, self.feat, self.thr
        leaves = []
        for node in self.offs:
            while left[node] != -1:
                node = left[node] if x[feat[node]] <= thr[node] else right[node]
            leaves.append(node)
        return self.val[leaves].mean(axis=0)

    def predict(self, x):
        return self.classes_[int(np.argmax(self.predict_proba(x)))]
