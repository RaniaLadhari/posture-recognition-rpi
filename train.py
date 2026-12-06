import sys, glob, os
import numpy as np, cv2, joblib
from ultralytics import YOLO
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from features import extract

model = YOLO("yolo11n-pose.pt")
X, y = [], []
for cls in sorted(os.listdir("dataset")):
    for path in glob.glob(f"dataset/{cls}/*"):
        img = cv2.imread(path)
        if img is None:
            continue
        r = model(img, imgsz=320, verbose=False)[0]
        if len(r.boxes) == 0:
            continue
        i = int(np.argmax((r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()))
        f = extract(r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())
        if f is not None:
            X.append(f); y.append(cls)

X, y = np.array(X), np.array(y)
print("samples used:", len(X), {c: int((y == c).sum()) for c in set(y)})

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
clf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=0).fit(Xtr, ytr)
pred = clf.predict(Xte)
print(classification_report(yte, pred))
print(confusion_matrix(yte, pred, labels=sorted(set(y))))
joblib.dump(clf, "posture_rf.joblib")
