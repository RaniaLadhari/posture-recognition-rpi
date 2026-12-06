"""
server_multi.py - multi-person posture server with tracking, LCD and LED

Role: Pi server
Pipeline: detect all people -> features -> Random Forest -> IoU tracker -> 7-frame vote -> LCD + LED
Inputs : JPEG frame (HTTP POST /pose)
Outputs: JSON {found, ms, people:[{n, id, label, raw, prob, box, kp, conf}]}
Env vars (default): MINSCORE (0.25), MAXP (8), plus SW, SH, MODEL, NT, PORT from server.py
"""
import os, time, threading, cv2, ncnn, numpy as np
from collections import deque, Counter
from flask import Flask, request, jsonify
import server as base
import led
from features import extract
from rf_numpy import RF

SW, SH = base.SW, base.SH
MIN_SCORE = float(os.environ.get("MINSCORE", 0.25))
MAX_PEOPLE = int(os.environ.get("MAXP", 8))
clf = RF()
lock = threading.Lock()
app = Flask(__name__)

def detect_all(img):
    h, w = img.shape[:2]
    scale = min(SW / w, SH / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    padx, pady = (SW - nw) // 2, (SH - nh) // 2
    canvas = np.full((SH, SW, 3), 114, np.uint8)
    canvas[pady:pady + nh, padx:padx + nw] = cv2.resize(img, (nw, nh))
    mat = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_BGR2RGB, SW, SH)
    mat.substract_mean_normalize([], [1 / 255.0] * 3)
    with base.net.create_extractor() as ex:
        ex.input(base.IN_NAME, mat)
        _, out = ex.extract(base.OUT_NAME)
        out = np.array(out)
    if out.ndim == 3:
        out = out[0]
    if out.shape[0] != 56:
        out = out.T
    scores = out[4]
    idx = np.where(scores > MIN_SCORE)[0]
    if len(idx) == 0:
        return []
    cx, cy, bw, bh = out[0, idx], out[1, idx], out[2, idx], out[3, idx]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
    keep = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores[idx].tolist(), MIN_SCORE, 0.7)).flatten()
    if keep.size == 0:
        return []
    keep = keep.astype(int)
    keep = keep[np.argsort(-scores[idx][keep])][:MAX_PEOPLE]
    people = []
    for j in keep:
        k = idx[j]
        kp = out[5:, k].reshape(17, 3)
        xy = np.stack([(kp[:, 0] - padx) / scale, (kp[:, 1] - pady) / scale], 1)
        x1 = float(np.clip((cx[j] - bw[j] / 2 - padx) / scale, 0, w))
        y1 = float(np.clip((cy[j] - bh[j] / 2 - pady) / scale, 0, h))
        x2 = float(np.clip((cx[j] + bw[j] / 2 - padx) / scale, 0, w))
        y2 = float(np.clip((cy[j] + bh[j] / 2 - pady) / scale, 0, h))
        people.append(dict(kp=xy, conf=kp[:, 2], box=[x1, y1, x2, y2]))
    return people

def raw_label(kp, conf):
    f = extract(kp, conf)
    if f is None:
        return "unknown", 0.0
    p = clf.predict_proba(f)
    return str(clf.classes_[int(np.argmax(p))]), float(p.max())

# ---- tracking: one 7-frame vote per person ----
tracks, state = {}, {"next": 1, "frame": 0}

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0

def track(people):
    state["frame"] += 1
    pairs = sorted(((iou(p["box"], t["box"]), pi, tid)
                    for pi, p in enumerate(people) for tid, t in tracks.items()),
                   reverse=True)
    used_p, used_t = set(), set()
    for v, pi, tid in pairs:
        if v < 0.2:
            break
        if pi in used_p or tid in used_t:
            continue
        people[pi]["tid"] = tid
        used_p.add(pi); used_t.add(tid)
    for p in people:
        if "tid" not in p:
            p["tid"] = state["next"]; state["next"] += 1
            tracks[p["tid"]] = dict(hist=deque(maxlen=7), box=p["box"], seen=0)
        t = tracks[p["tid"]]
        t["box"], t["seen"] = p["box"], state["frame"]
        p["raw"], p["prob"] = raw_label(p["kp"], p["conf"])
        t["hist"].append(p["raw"])
        p["label"] = Counter(t["hist"]).most_common(1)[0][0]
    for tid in [i for i, t in tracks.items() if state["frame"] - t["seen"] > 5]:
        del tracks[tid]
    people.sort(key=lambda p: (p["box"][0] + p["box"][2]) / 2)
    for n, p in enumerate(people, 1):
        p["n"] = n
    return people

# ---- LCD ----
lcd, last = None, ["", ""]
try:
    from RPLCD.i2c import CharLCD
    lcd = CharLCD('PCF8574', 0x27, cols=16, rows=2)
    lcd.clear()
except Exception as e:
    print("LCD disabled:", e)

def put(row, text):
    text = text[:16].ljust(16)
    if lcd is None or last[row] == text:
        return
    try:
        lcd.cursor_pos = (row, 0)
        lcd.write_string(text)
        last[row] = text
    except OSError:
        pass

ABBR = {"standing": "stand", "sitting": "sit", "lying": "lying",
        "bending": "bend", "unknown": "?"}

def show_lcd(people):
    if not people:
        put(0, "No person"); put(1, "")
        return
    cells = [f"{p['n']}:{ABBR.get(p['label'], p['label'][:5])}".ljust(8) for p in people[:4]]
    cells += [" " * 8] * (4 - len(cells))
    put(0, cells[0] + cells[1])
    put(1, cells[2] + cells[3])

@app.route("/pose", methods=["POST"])
def pose():
    img = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(found=False, people=[]), 400
    t0 = time.time()
    with lock:
        people = track(detect_all(img))
        show_lcd(people)
        led.update(people)
    ms = int((time.time() - t0) * 1000)
    return jsonify(found=len(people) > 0, ms=ms, people=[
        dict(n=p["n"], id=p["tid"], label=p["label"], raw=p["raw"], prob=p["prob"],
             box=p["box"], kp=p["kp"].tolist(), conf=p["conf"].tolist())
        for p in people])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
