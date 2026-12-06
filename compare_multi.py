import sys, glob, random, numpy as np, cv2, joblib
from ultralytics import YOLO
from features import extract
import server_multi as sm

pt = YOLO("yolo11n-pose.pt")
clf = joblib.load("posture_rf.joblib")

def lab(kp, conf):
    f = extract(kp, conf)
    return "unknown" if f is None else str(clf.predict([f])[0])

files = sys.argv[1:]
verbose = bool(files)
if not files:
    files = glob.glob("dataset/*/own_*")
    random.seed(2); random.shuffle(files)
    files = files[:100]
n = same_count = same_labels = 0
for p in files:
    img = cv2.imread(p)
    r = pt(img, imgsz=320, verbose=False)[0]
    a = []
    for i in range(len(r.boxes)):
        x1, _, x2, _ = r.boxes.xyxy[i].cpu().numpy()
        a.append(((x1 + x2) / 2, lab(r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())))
    a = [l for _, l in sorted(a)]
    b = []
    for q in sm.detect_all(img):
        b.append(((q["box"][0] + q["box"][2]) / 2, sm.raw_label(q["kp"], q["conf"])[0]))
    b = [l for _, l in sorted(b)]
    n += 1
    same_count += len(a) == len(b)
    same_labels += a == b
    if verbose:
        print(p, "\n  live.py :", a, "\n  ncnn    :", b)
print(f"images {n} | same number of people {same_count}/{n} | same labels {same_labels}/{n}")
