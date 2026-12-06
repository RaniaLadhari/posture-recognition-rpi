import glob
import numpy as np, cv2
from ultralytics import YOLO
from features import extract

model = YOLO("yolo11n-pose.pt")
for cls in ["standing", "sitting", "lying", "bending"]:
    files = glob.glob(f"dataset/{cls}/own_*")
    used = nobody = partial = 0
    for p in files:
        r = model(cv2.imread(p), imgsz=320, verbose=False)[0]
        if len(r.boxes) == 0:
            nobody += 1
            continue
        i = int(np.argmax((r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()))
        f = extract(r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())
        if f is None:
            partial += 1
        else:
            used += 1
    print(f"{cls:9s} own: {len(files):3d}  used: {used:3d}  no person: {nobody:3d}  body not fully visible: {partial:3d}")
