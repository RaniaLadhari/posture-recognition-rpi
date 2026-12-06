import glob, random, numpy as np, cv2, joblib
from ultralytics import YOLO
from features import extract
from server import run_pose

pt = YOLO("yolo11n-pose.pt")
clf = joblib.load("posture_rf.joblib")

def label(kp, conf):
    f = extract(kp, conf)
    return "unknown" if f is None else str(clf.predict([f])[0])

files = glob.glob("dataset/*/own_*")
random.seed(0); random.shuffle(files)
n = agree = unk_pt = unk_nc = 0
for p in files[:150]:
    img = cv2.imread(p)
    r = pt(img, imgsz=320, verbose=False)[0]
    if len(r.boxes) == 0:
        continue
    i = int(np.argmax((r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()))
    a = label(r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())
    res = run_pose(img)
    b = "no person" if res is None else label(*res)
    n += 1; agree += (a == b); unk_pt += (a == "unknown"); unk_nc += (b == "unknown")
print(f"images {n} | same label as live.py: {agree/n:.0%} | unknown: live.py {unk_pt}, ncnn {unk_nc}")
