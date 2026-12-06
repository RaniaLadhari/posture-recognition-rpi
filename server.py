"""
server.py - pose inference core (NCNN YOLO11n-pose) and Flask /pose endpoint

Role: Pi server (base module, also imported by server_multi.py and train_cv.py)
Inputs : JPEG frame (HTTP POST /pose)
Outputs: keypoints (x, y) and confidences of the largest person, or None
Env vars (default): SW (320), SH (256), MODEL (yolo11n-pose_ncnn_model), NT (2), PORT (5000)
"""
import os, time
import numpy as np, cv2, ncnn
from flask import Flask, request, jsonify

SW = int(os.environ.get("SW", 320))
SH = int(os.environ.get("SH", 256))
MODEL = os.environ.get("MODEL", "yolo11n-pose_ncnn_model")
CONF_MIN = 0.25

net = ncnn.Net()
net.opt.use_vulkan_compute = False
net.opt.num_threads = int(os.environ.get("NT", 2))
net.load_param(f"{MODEL}/model.ncnn.param")
net.load_model(f"{MODEL}/model.ncnn.bin")
IN_NAME = net.input_names()[0]
OUT_NAME = net.output_names()[0]
print("model:", MODEL, "input:", SW, "x", SH, IN_NAME, OUT_NAME)

app = Flask(__name__)

def run_pose(img):
    h, w = img.shape[:2]
    scale = min(SW / w, SH / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    padx, pady = (SW - nw) // 2, (SH - nh) // 2
    canvas = np.full((SH, SW, 3), 114, np.uint8)
    canvas[pady:pady + nh, padx:padx + nw] = cv2.resize(img, (nw, nh))
    mat = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_BGR2RGB, SW, SH)
    mat.substract_mean_normalize([], [1 / 255.0] * 3)
    with net.create_extractor() as ex:
        ex.input(IN_NAME, mat)
        _, out = ex.extract(OUT_NAME)
        out = np.array(out)
    if out.ndim == 3:
        out = out[0]
    if out.shape[0] != 56:
        out = out.T
    scores = out[4]
    idx = np.where(scores > CONF_MIN)[0]
    if len(idx) == 0:
        return None
    cx, cy, bw, bh = out[0, idx], out[1, idx], out[2, idx], out[3, idx]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
    keep = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores[idx].tolist(), CONF_MIN, 0.7)).flatten()
    j = keep[np.argmax((bw * bh)[keep])]
    kp = out[5:, idx[j]].reshape(17, 3)
    xy = np.stack([(kp[:, 0] - padx) / scale, (kp[:, 1] - pady) / scale], 1)
    return xy, kp[:, 2]

@app.post("/pose")
def pose():
    t = time.time()
    img = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(found=False), 400
    res = run_pose(img)
    ms = int((time.time() - t) * 1000)
    if res is None:
        return jsonify(found=False, ms=ms)
    xy, conf = res
    return jsonify(found=True, kp=xy.tolist(), conf=conf.tolist(), ms=ms)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
