import glob, random, numpy as np, cv2, joblib, time
from features import extract
from server import run_pose
from rf_numpy import RF
clf = joblib.load("posture_rf.joblib")
mine = RF()
files = glob.glob("dataset/*/own_*")
random.seed(1); random.shuffle(files)
n = same = 0; worst = 0.0; t = 0.0
for p in files[:120]:
    res = run_pose(cv2.imread(p))
    if res is None:
        continue
    f = extract(*res)
    if f is None:
        continue
    a = clf.predict_proba([f])[0]
    t0 = time.time(); b = mine.predict_proba(f); t += time.time() - t0
    n += 1
    same += (clf.classes_[a.argmax()] == mine.classes_[b.argmax()])
    worst = max(worst, float(np.abs(a - b).max()))
print(f"samples {n} | same label {same}/{n} | max prob difference {worst:.2e} | {t/n*1000:.2f} ms per call")
