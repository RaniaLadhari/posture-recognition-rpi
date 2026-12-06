"""
live_multi.py - laptop client: webcam capture, display and overlay

Role: laptop client for server_multi.py
Inputs : webcam frames
Outputs: window with boxes, skeletons, P<n>: label prob, pose FPS and Pi latency
Env vars (default): URL (http://raspberry.local:5000/pose), SEND_W (320), CONF_DRAW (0.5)
"""
import os, time, threading, cv2, requests, numpy as np
from collections import deque

URL = os.environ.get("URL", "http://raspberry.local:5000/pose")
SEND_W = 320
CONF_DRAW = 0.5
SKEL = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
        (5,7),(6,8),(7,9),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
COLORS = [(255,128,0),(0,200,0),(0,128,255),(255,0,200),(200,200,0),(0,200,200)]
lock = threading.Lock()
state = {"frame": None, "people": [], "ms": 0, "err": False}
stamps = deque(maxlen=30)
running = True

def worker():
    sess = requests.Session()
    while running:
        with lock:
            frame, state["frame"] = state["frame"], None
        if frame is None:
            time.sleep(0.005)
            continue
        H, W = frame.shape[:2]
        s = W / SEND_W
        small = cv2.resize(frame, (SEND_W, round(H / s)))
        _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        try:
            out = sess.post(URL, data=jpg.tobytes(), timeout=10).json()
        except (requests.RequestException, ValueError):
            with lock:
                state.update(err=True, people=[])
            time.sleep(0.5)
            continue
        people = []
        for p in out.get("people", []):
            people.append(dict(n=p["n"], id=p["id"], label=p["label"], prob=p["prob"],
                               box=np.array(p["box"]) * s,
                               kp=np.array(p["kp"]) * s, conf=np.array(p["conf"])))
        with lock:
            stamps.append(time.time())
            state.update(people=people, ms=out.get("ms", 0), err=False)

threading.Thread(target=worker, daemon=True).start()
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    with lock:
        state["frame"] = frame.copy()
        people, ms, err = state["people"], state["ms"], state["err"]
        now = time.time()
        pfps = sum(1 for t in stamps if now - t < 2.0) / 2.0
    for p in people:
        col = COLORS[p["id"] % len(COLORS)]
        x1, y1, x2, y2 = p["box"].astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        txt = f"P{p['n']}: {p['label']}" + (f" {p['prob']:.0%}" if p["prob"] > 0 else "")
        cv2.putText(frame, txt, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        for a, b in SKEL:
            if p["conf"][a] > CONF_DRAW and p["conf"][b] > CONF_DRAW:
                cv2.line(frame, tuple(p["kp"][a].astype(int)), tuple(p["kp"][b].astype(int)), col, 2)
        for (x, y), c in zip(p["kp"], p["conf"]):
            if c > CONF_DRAW:
                cv2.circle(frame, (int(x), int(y)), 4, col, -1)
    head = "server error" if err else f"people: {len(people)}"
    cv2.putText(frame, head, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
    cv2.putText(frame, f"pose FPS: {pfps:.1f}  pi: {ms} ms", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
    cv2.imshow("Posture (multi person)", frame)
    if cv2.waitKey(1) == ord("q"):
        break
running = False
cap.release()
cv2.destroyAllWindows()
