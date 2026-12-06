"""
features.py - posture features computed from the 17 COCO keypoints

Role: shared by training (train_cv.py) and the Pi server
Inputs : keypoint coordinates and confidences of one person
Outputs: feature vector, or None if shoulders (5, 6) or hips (11, 12) have confidence < CONF_MIN (0.25)
Env vars: none
"""
import numpy as np

CONF_MIN = 0.25
CORE = [5, 6, 11, 12]            # shoulders and hips must be visible

def angle(a, b, c):
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def extract(kp, conf):
    """Returns a feature vector, or None if shoulders/hips are not visible."""
    if np.any(conf[CORE] < CONF_MIN):
        return None
    vis = conf > CONF_MIN
    pts = kp[vis]
    aspect = (pts[:, 0].max() - pts[:, 0].min()) / (pts[:, 1].max() - pts[:, 1].min() + 1e-6)

    sh = (kp[5] + kp[6]) / 2
    hip = (kp[11] + kp[12]) / 2
    scale = np.linalg.norm(sh - hip) + 1e-6
    norm = (kp[5:] - hip) / scale
    mask = vis[5:]
    norm[~mask] = 0                       # missing keypoints become 0
    flags = mask.astype(float)            # tells the model which keypoints were seen

    torso = hip - sh
    torso_angle = np.degrees(np.arctan2(abs(torso[0]), abs(torso[1]) + 1e-6))

    angs = []
    for h, k, a in [(11, 13, 15), (12, 14, 16)]:
        if vis[h] and vis[k] and vis[a]:
            angs.append(angle(kp[h], kp[k], kp[a]))
    knee_angle = float(np.mean(angs)) if angs else -1.0

    knees = [kp[k][1] for k in (13, 14) if vis[k]]
    hk = abs(hip[1] - np.mean(knees)) / scale if knees else -1.0

    return np.concatenate([norm.flatten(), flags, [torso_angle, knee_angle, hk, aspect]])
