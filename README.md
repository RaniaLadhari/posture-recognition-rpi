# Real-Time Multi-Person Posture Recognition on Raspberry Pi 3B+

Recognises the posture of **every person** in a live video stream — **standing, sitting, bending, lying** — with
**YOLO11n-pose** (NCNN) and a **Random Forest** running on a **Raspberry Pi 3B+**. Results are shown on the laptop,
on a 16×2 I2C LCD and with an LED.

<p align="center">
  <img src="docs/hardware.jpg" width="70%" alt="Raspberry Pi 3B+, I2C LCD and LED">
</p>
<p align="center">
  <img src="docs/demo_two_people.jpg" width="49%" alt="Live demo with two people">
  <img src="docs/demo_three_people.jpg" width="49%" alt="Live demo with three people">
</p>

> Mini-project — Higher Institute of Computer Science, 3rd year Embedded Systems (2026–2027).
> Team: Rania Ladhari, Firas Louhichi, Zaid Hajji, Oussema Tebai — Supervisor: Ms. Sarra Ben Hlima.

## How it works

```
Laptop webcam ─► JPEG + HTTP POST ─► Raspberry Pi 3B+
                                      ├─ letterbox 320×256
                                      ├─ YOLO11n-pose (NCNN, 2 threads) → people + 17 keypoints
                                      ├─ threshold 0.25 + NMS
                                      ├─ 40 geometric features → Random Forest (pure NumPy)
                                      ├─ IoU tracker + 7-frame majority vote
                                      ├─ LCD 16×2 (I2C) + LED (GPIO17)
                                      └─ JSON ─► laptop display (boxes, skeletons, labels)
```

- **YOLO11n-pose** is pre-trained (COCO) and exported to **NCNN**: no PyTorch on the Pi.
- The **Random Forest** (100 trees, depth 10) is trained by the team and exported to NumPy arrays: no scikit-learn on the Pi.
- **LED rule:** ON if at least one person is not lying, OFF if everybody is lying or nobody is visible.

## Results

| Metric | Value |
|---|---|
| Accuracy, session-grouped 5-fold CV (3,673 images) | **85.0 %** |
| Accuracy on our own recordings | 70.1 % |
| Pi processing time per frame | ≈ 200 ms |
| End-to-end speed | 4 – 4.5 FPS |
| Pi output vs laptop reference | 100 % identical labels (149 images) |

## Hardware

| Device | Raspberry Pi pin |
|---|---|
| LCD VCC / GND | 5 V (pin 2) / GND (pin 6) |
| LCD SDA / SCL | GPIO2 (pin 3) / GPIO3 (pin 5) — I2C address `0x27` |
| LED | GPIO17 (pin 11) → 220–470 Ω → LED → GND (pin 9) |

## Installation

**Laptop**
```bash
python3 -m venv ~/posture-env && source ~/posture-env/bin/activate
pip install -r requirements-laptop.txt
```

**Raspberry Pi** (enable I2C with `sudo raspi-config` first)
```bash
sudo apt install python3-venv python3-opencv python3-numpy python3-flask i2c-tools python3-gpiozero python3-lgpio
python3 -m venv --system-site-packages ~/posture-env && source ~/posture-env/bin/activate
pip install -r requirements-pi.txt
```
Copy to the Pi: `server.py server_multi.py features.py rf_numpy.py led.py rf_arrays.npz yolo11n-pose_ncnn_model/`.

## Usage

```bash
# Raspberry Pi
NT=2 PORT=5000 python server_multi.py

# Laptop (replace PI_IP)
URL=http://PI_IP:5000/pose python live_multi.py
```

Options (environment variables): `NT` NCNN threads, `PORT`, `MINSCORE` detection threshold, `MAXP` max people,
`LEDPIN`, `NOPERSON_ON=1` (LED on when nobody is visible).

## Training your own classifier

The dataset is **not** included. Put images in `dataset/{bending,lying,sitting,standing}/`, then:
```bash
python collect.py        # optional: capture own labelled images from the webcam
python train.py          # train posture_rf.joblib
python train_cv.py       # session-grouped cross-validation
python export_rf.py      # posture_rf.joblib -> rf_arrays.npz (for the Pi)
python check_rf.py       # check NumPy and scikit-learn give the same results
```

## Files

| File | Runs on | Role |
|---|---|---|
| `live_multi.py` | laptop | webcam client and display |
| `server.py`, `server_multi.py` | Pi | NCNN inference, decoding, tracking, LCD, JSON server |
| `features.py` | both | 40 posture features from keypoints |
| `rf_numpy.py`, `rf_arrays.npz` | Pi | Random Forest in pure NumPy |
| `led.py` | Pi | LED on GPIO17 |
| `collect.py`, `train.py`, `train_cv.py`, `export_rf.py`, `check_rf.py` | laptop | data capture, training, export |
| `compare.py`, `compare_multi.py`, `check_own.py` | laptop | NCNN vs. PyTorch reference checks |
| `yolo11n-pose_ncnn_model/` | Pi | YOLO11n-pose exported to NCNN (320×256) |

## Credits

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (model weights under AGPL-3.0) · [Tencent NCNN](https://github.com/Tencent/ncnn) ·
[scikit-learn](https://scikit-learn.org) · [OpenCV](https://opencv.org) · [Flask](https://flask.palletsprojects.com)
