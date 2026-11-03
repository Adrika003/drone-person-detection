# Drone Human Detection (YOLO)

Detects people in drone images and video, and draws a box around each person.
It runs fully on your own computer: no cloud services and no paid APIs.

- **Model:** Ultralytics YOLO26n (YOLO11n kept for comparison)
- **Hardware tested:** NVIDIA RTX 3050 Laptop GPU (4 GB), Windows 11
- **Python:** 3.12

> Status: model v2 (`models\yolo26n_person_v2.pt`) is trained on drone photos (VisDrone) and ground-level photos
> (COCO), so it finds people from above and from the ground. Detection works on photos, video files, cameras and
> live streams, from the command line or the web page. Next: the drone (onboard) and ground-station programs.

---

## Setup (Windows, PowerShell)

**Quick way:** install Python 3.12, then double-click `setup.bat`. It does steps 1–4 below.
Then double-click `app\start_app.bat` to open the page. (`START_HERE.txt` has the short version.)

To do it by hand, run these from the project folder.

### 1. Create a virtual environment

A virtual environment (venv) is a private copy of Python just for this project.
Its libraries don't mix with other Python setups on the computer.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
```

### 2. Install the libraries

```powershell
.venv\Scripts\python -m pip install -r requirements.txt --resume-retries 10
```

This downloads about 3 GB, most of it PyTorch. `--resume-retries 10` lets pip resume a download that breaks
instead of starting again, which helps on unstable Wi-Fi.

**Why PyTorch comes from a different server:** the normal `pip install torch` gives a CPU-only version on Windows,
which can't use the GPU. `requirements.txt` points pip at PyTorch's own server for the GPU (CUDA 13.0) version.

**Older NVIDIA driver?** CUDA 13.0 needs a recent driver. Run `nvidia-smi` and look at "CUDA Version" in the top-right corner.
If it shows less than 13.0, change `cu130` to `cu126` in `requirements.txt`, and change the two PyTorch versions to ones
from that server.

### 3. Turn off Ultralytics usage analytics

By default, Ultralytics sends anonymous usage statistics. This keeps everything local:

```powershell
.venv\Scripts\yolo settings sync=False
```

### 4. Check everything works

```powershell
.venv\Scripts\python scripts\check_env.py
```

You should see `CUDA available: True` and your GPU's name.

---

## Usage

### Web page: live view, photos and videos

Double-click `app\start_app.bat`, or run:

```powershell
.venv\Scripts\python -I app\app.py
```

The page opens at http://127.0.0.1:7860. It runs only on this computer. To stop it, close the console window
(or press Ctrl+C in it). It has three tabs:

- **Live view:** pick a source and press **Start**. The video shows boxes around people, the people count and a
  **HUMAN DETECTED** alert. Sources:
  - *Camera on this computer:* 0 is usually the built-in camera, 1 a USB camera.
  - *Stream address:* a drone or IP camera (`rtsp://...`). A phone also works as a test camera: the Android
    "IP Webcam" app gives an address like `http://192.168.1.5:8080/video` (phone and laptop on the same Wi-Fi).
  - *Video file played as live:* plays a saved video at real speed, like a live feed. Good for demos without a drone.

  **Save frames with people** keeps a picture whenever people are seen (at most one every few seconds);
  **Save this frame now** keeps the current picture; **Record** saves the whole session as a video with CSV logs.
  Everything goes to `runs\live\<date_time>\`.
- **Photo:** upload a photo and see the people found.
- **Video file:** upload a video. You get the video with boxes, plus the two CSV logs described below.

**Model settings** (at the top) chooses the model:

| Model | Trained on | People found: drone test photos | People found: ground-level photos |
|---|---|---|---|
| Our model v2 (default) | drone + ground-level photos | 41% (mAP50 0.443) | 62% (mAP50 0.695) |
| Our model v1 | drone photos only | 42% (mAP50 0.452) | 17% (mAP50 0.148) |
| General model (Ultralytics, not ours) | everyday photos (COCO) | 19% (mAP50 0.190) | 72% (mAP50 0.823) |

Drone scores are on the VisDrone test set at 1280 px. Ground-level scores are on 525 COCO photos at 960 px
(the general model was trained on far more of these photos, which is why it scores higher there).

Only one live view runs at a time. It keeps running if you close the browser tab; press **Stop** to end it.

### Website for phones (`docs/`)

**Try it on a phone: https://adrika003.github.io/drone-person-detection/**

`docs/` is a website that runs the model **inside the browser**, on a phone or a computer: live camera with boxes,
people count and a HUMAN DETECTED alert, or a single photo. Video and photos never leave the device.
It is published with GitHub Pages (Settings → Pages → branch `main`, folder `/docs`).
It uses the graphics chip when the browser supports WebGPU, otherwise the processor (slower).

To put a newly trained model on the website:

```powershell
.venv\Scripts\python -m pip install onnx onnxslim onnxruntime
.venv\Scripts\yolo export model=models\yolo26n_person_v2.pt format=onnx imgsz=640
copy models\yolo26n_person_v2.onnx docs\model\
```

### Command line: images, videos, a webcam or a stream

```powershell
.venv\Scripts\python scripts\predict.py --source samples\demo_pan.mp4
```

`--source` can be:

| Source | Example |
|---|---|
| One image | `--source photo.jpg` |
| A folder of images | `--source data\visdrone_person\images\test` |
| A video file | `--source samples\demo_pan.mp4` |
| A video file played like a live camera | `--source samples\demo_pan.mp4 --live` |
| The laptop webcam (0 = first camera) | `--source 0` |
| A network stream (drone, IP camera) | `--source rtsp://192.168.1.10:8554/live` |

A window shows the result while it runs; press **Q** to stop. Results are saved under `runs\predict\<date_time>\`:
images with boxes, or an `.mp4` video plus a `.csv` log with the people count for every frame.

Useful options:

- `--no-show`: don't open a window, just save
- `--imgsz 960`: faster, but finds fewer small people (default 1280)
- `--conf 0.15`: finds more people, but gives more false alarms (default 0.25)
- `--track`: gives each person an ID across frames. It's slower, and IDs often change on tiny people.
- `--show-conf`: writes each detection's confidence (0–1) above its box

Video runs also save `*_boxes.csv`, with every box and its confidence. To summarise a run
(detection rate, confidence, box sizes, flicker, timeline, sample frames):
`.venv\Scripts\python scripts\analyze_video_run.py --run runs\predict\<name>`

No drone video yet? `scripts\make_demo_video.py` makes `samples\demo_pan.mp4` by slowly panning across a test photo.

Speed on an RTX 3050 Laptop GPU (1280×720 video, 1280 px detection): about 27 frames per second.

### First test with pretrained models

```powershell
.venv\Scripts\python scripts\baseline_test.py
```

This downloads two small models (about 5 MB each) into `models\`, finds people in the sample images
that come with Ultralytics, and saves copies of those images with boxes drawn to `runs\baseline\`.

---

## Project layout

```
src/human_detect/  shared detection code (model, drawing, photo and video processing)
scripts/           command-line tools (environment check, training, evaluation, predict.py)
app/               the web page (separate from the model; uses src/human_detect)
configs/           dataset settings for training
samples/           small test video
models/            model weights (not stored in git)
runs/              outputs from tests, training, the web page and live views (not stored in git)
data/              datasets and test footage (not stored in git)
```

## Tips

- **Activating the venv is optional.** These steps call `.venv\Scripts\python` directly. If you'd rather activate it
  (`.venv\Scripts\Activate.ps1`) and PowerShell says "running scripts is disabled", run this once:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **Keep this project out of OneDrive.** Datasets and training create thousands of files, which OneDrive would try to upload.
