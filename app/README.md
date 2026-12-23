# Visage Live: real-time face swap for your webcam

Visage Live is a Windows 10/11 desktop app. You give it a photo of a face, and it replaces your face in the live webcam image with that face, frame by frame. The swapped face follows your head position, rotation, blinks, smile and speech. The result can be sent to a **virtual webcam**, so OBS, Discord, Zoom, Telegram or a browser show it as if it came from your camera. Everything runs locally on your PC; no frames or photos are uploaded.

![Visage Live main window](docs/screenshot.png)

---

## 1. Requirements

| | Minimum | Recommended for 25-30+ FPS |
|---|---|---|
| OS | Windows 10 or 11, 64-bit | Windows 11 |
| Python | not needed: the installer downloads a private copy | your own 3.11, 3.12 or 3.13 (64-bit) is used if present |
| GPU | none (CPU works, but slowly) | **NVIDIA GTX 1660 / RTX 2060 or newer**, driver 525+ (**RTX 50-series: driver 580+**) |
| Other GPUs | AMD Radeon / Intel Arc via DirectML | |
| RAM | 8 GB | 16 GB |
| Disk | about 1 GB (DirectML / CPU) | NVIDIA: about 3 GB (CUDA libraries 2.3 GB + models 0.5 GB), **4 GB free while installing** |
| Webcam | any USB / built-in camera | 720p @ 30 fps |
| Streaming / calls | [OBS Studio](https://obsproject.com/download) (free), for its *OBS Virtual Camera* device | |

**What performance to expect:** the face-swap network (InsightFace *inswapper_128*) is heavy. On an NVIDIA GPU, one frame is roughly 3 ms of detection plus 4-8 ms of swapping, so the 30 FPS camera rate is the limit. On a CPU it takes 150-700 ms per frame. For CPU use, the app has a **motion-compensated mode**: head movement is still tracked at camera rate, but the face itself is regenerated only a few times per second.

## 2. Installation

1. Unzip this folder somewhere writable and **outside OneDrive**, for example `C:\VisageLive` (or `D:\VisageLive` if drive C: is nearly full). Avoid `C:\Program Files`, and avoid the Desktop or Documents when OneDrive backs them up: OneDrive would upload the 3 GB installation to the cloud and can lock files while they are installed.
2. Double-click **`install.bat`**. It will:
   - **download Python 3.12** (14 MB) if this PC has no suitable one. It is the official package from nuget.org, checked against a fixed SHA-256, and it stays in the app's `python` folder: no administrator rights, no changes to Windows. Delete the folder and it is gone.
   - create a private Python environment in `.venv`
   - **check the free disk space** before downloading anything. All files, including pip's temporary downloads, stay on the app's drive, and pip keeps no extra copy in its cache. If the CUDA libraries do not fit, the installer offers the much smaller DirectML build instead.
   - **detect your GPU** and install the matching ONNX Runtime:
     - NVIDIA with a CUDA 13 driver on a Turing or newer GPU: `onnxruntime-gpu` (CUDA 13)
     - other NVIDIA cards with driver 525+: `onnxruntime-gpu 1.26` (CUDA 12)
     - AMD, Intel, or no NVIDIA card: `onnxruntime-directml`
     - CUDA and cuDNN come as pip packages, so you do **not** need to install the CUDA Toolkit. Only the normal NVIDIA driver is needed.
   - **run a real GPU test**. If CUDA fails, it falls back to DirectML automatically.
   - show the model licences and, after you accept them, download the AI models (about 470 MB)
   - create **Desktop** and **Start-menu shortcuts**
3. Start **Visage Live** from the shortcut, or with `run.bat`.

Installer options: `install.bat --cpu`, `install.bat --directml` and `install.bat --cuda` force a backend. `install.bat --skip-models` skips the model download.

<details><summary>Manual installation (any OS)</summary>

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

Then install the requirements for your hardware, using one of these three:

```bash
pip install -r requirements-cuda.txt
```

```bash
pip install -r requirements-directml.txt
```

```bash
pip install -r requirements.txt
```

The first is for NVIDIA, the second for AMD, Intel or any DirectX 12 GPU, and the third is CPU only. Then:

```bash
python download_models.py
```

```bash
python run.py
```
</details>

## 3. AI models and licences

| File | Purpose | Source | Licence |
|---|---|---|---|
| `det_10g.onnx` | SCRFD face detector + 5 key points | official InsightFace release (`buffalo_l.zip`) | **non-commercial research only** |
| `2d106det.onnx` | 106-point landmarks (mask, mouth) | same | **non-commercial research only** |
| `w600k_r50.onnx` | ArcFace identity embedding of the reference | same | **non-commercial research only** |
| `inswapper_128_fp16.onnx` | face-swap generator (default) | FaceFusion asset mirror on GitHub | **non-commercial research only** (InsightFace) |
| `inswapper_128.onnx` | full-precision generator (optional, CPU) | FaceFusion asset mirror on GitHub | **non-commercial research only** (InsightFace) |
| `gfpgan_1.4.onnx` | face restoration (optional) | FaceFusion asset mirror on GitHub | Apache-2.0 (Tencent ARC) |

* InsightFace publishes its pretrained models for **non-commercial research purposes only**. Do not use this app commercially with these models.
* InsightFace no longer hosts `inswapper_128` itself, so the app downloads it from the public FaceFusion asset mirror.
* Every file is checked against a **SHA-256 hash** before it is used. Interrupted downloads resume where they stopped.
* Downloading happens in the app (**Models** button, which also asks you to accept the licence) or with `download_models.bat`. Files can also be copied by hand into `models\`; see `models\README.txt`.

## 4. Using the app

1. On first launch you confirm the responsible-use notice. The **Model Manager** opens if models are missing.
2. **Camera**: pick your webcam and the capture/output resolution. *Mirror image* flips the picture like a mirror.
3. **Reference face**: click the drop zone or drag in a JPG, PNG or WEBP photo. The app detects every face in it. If there are several, click the one you want. Faces you used are kept under **Used this session** for one-click switching.
4. Press **Start Camera** (or Space). The swapped face appears in real time.
5. Compare the result with the **Swapped / Original / Compare** switch. Compare has a draggable before/after slider.

| Control | What it does |
|---|---|
| Face swap on/off | Shows your camera without any processing |
| Blend strength | How strongly the reference face replaces yours |
| Skin & lighting match | Matches colour and contrast to your lighting (Lab colour transfer) |
| Sharpness / Edge softness | Detail of the pasted face / feathering of the blend boundary |
| Precise face mask | Blends along your face outline (106 landmarks) instead of an oval |
| Keep my mouth | Shows your real mouth (teeth, tongue); looks more natural while talking |
| Swap every face | Swaps all faces in view. Off: one face is swapped, and the app stays with the same person when somebody else comes closer. If they cover your face completely, the swap returns to you about half a second after you can be seen again |
| High detail (256 px) | Runs the generator on 4 sub-images: about 40% sharper on a webcam close-up, at 4× the GPU work. On by itself on NVIDIA GPUs (*auto quality*), and switched off again if the GPU can't keep the camera's frame rate. Once you set it yourself, the app leaves it alone |
| Face enhancer (GFPGAN) | Restores fine detail (skin, eyes, teeth). Since 1.3.1 it runs on its own thread beside the video, so switching it on does not lower the frame rate: between enhancer updates its detail follows your face (optical flow), and fades out where it can't (a mouth opening, a hand in front of the face). The stats line shows how many updates per second your PC manages (*Enhance n/s*). If the video falls behind the camera, the enhancer gives up GPU time first. Needs the optional model; GPU recommended |
| Compute device | NVIDIA CUDA / DirectML / CPU. Only devices that passed a real test can be selected |
| Face detection confidence | Detector threshold (0.1-0.9) |
| Detection resolution | 256-640 px detector input. Higher finds smaller or more distant faces |
| Tracking stability | Head pose (position, size, tilt) and expression are filtered separately, so the face and its blending mask move as one and the face does not slide on your head. Steady skin areas also keep the previous frame's texture (no shimmer), and colour matching is averaged over a few frames (no flicker). Higher = steadier, lower = snappier |
| Motion-compensated mode | On by default on CPU. Tracking runs at camera rate while the generator runs in the background. Between updates the last face follows your expression and small head turns (optical flow); when you turn your head further than it can follow, that face is not used, and the face shield blurs the spot until a new face is made. On a GPU it only turns on by itself when the GPU can't keep up even without *High detail*, and it goes off again by itself once the GPU keeps up |
| Low-light mode | Camera section. In a dim room most webcams lengthen the exposure and drop to 15 FPS. This asks the camera for a fixed 1/30 s exposure (30 FPS) and brightens the picture in the app without clipping highlights. The app tells you if your camera refuses the fixed exposure |
| Show tracking overlay | Draws the detected box and landmarks |
| Screenshot / Record | Saves a PNG or MP4 of the processed output, by default to `Pictures\Visage Live` |
| Virtual Cam | Sends the processed video to the *OBS Virtual Camera* device (see section 4.1) |
| Face shield | Blurs the picture instead of showing your real face whenever the swap cannot be shown. Faces that are not being swapped are blurred too; turn on *Swap every face* or turn the shield off to show a guest |
| Mirror for viewers | Off by default: viewers see you the right way round, like in any video call |
| AI-generated label | Small *"AI-generated face"* tag on screenshots, recordings and the virtual camera |

**Keyboard shortcuts:** `Space` starts or stops the camera, `Ctrl+S` saves a screenshot and `Ctrl+R` starts or stops recording, `Ctrl+B` turns the virtual camera on or off. `Ctrl+O` opens a reference photo, `1`/`2`/`3` switch the view mode, and `F11` (or double-clicking the preview) toggles full screen.

The preview shows **measured values only**: output FPS, pipeline latency from camera frame to processed frame, number of faces, and a per-stage breakdown (detect, swap, blend). It also shows camera FPS and the total time from capture to the screen. When the webcam is the bottleneck, the preview says *Limited by webcam* and the app explains why. **Camera settings** (Windows) opens the webcam driver's own window: exposure, brightness and low-light compensation.

If the camera is unplugged or taken by another app, the preview shows *Reconnecting...*. The app keeps retrying and resumes on its own when the camera is back.

### 4.1 Streaming and video calls (virtual camera)

Visage Live can act as a webcam for other programs. Viewers then see the swapped face live.

1. **Install OBS Studio once** (free): <https://obsproject.com/download>, or run `winget install OBSProject.OBSStudio`. It adds a camera device called **OBS Virtual Camera**. OBS does not need to be running afterwards. `install.bat` and `check_system.bat` tell you whether it is installed.
2. In Visage Live, add your reference photo, press **Start Camera**, then press **Virtual Cam** (or `Ctrl+B`, or the switch in the *Virtual camera* sidebar section). A **VIRTUAL CAM** badge appears on the preview and the *Virtual cam* chip turns green.
3. In the other program, choose **OBS Virtual Camera** as the camera instead of your webcam:
   * **OBS Studio** (to stream on Twitch, YouTube, Kick...): *Sources* → **+** → *Video Capture Device* → device *OBS Virtual Camera*. Do **not** press OBS's own *Start Virtual Camera* at the same time: the device accepts one sender only, and Visage Live is that sender.
   * **Discord**: *User Settings* → *Voice & Video* → *Camera*.
   * **Zoom**: *Settings* → *Video* → *Camera*.
   * **Telegram, Teams, Skype, Google Meet and other browser sites**: pick *OBS Virtual Camera* in their camera or video settings.

Good to know:

* Your real webcam can usually be used by only one program at a time. Leave it to Visage Live and select *OBS Virtual Camera* everywhere else. Visage Live refuses to use *OBS Virtual Camera* as its own input, because that would feed its output back into itself.
* The virtual camera sends the full output resolution (e.g. 1280×720) at the rate frames are processed, with no extra buffering; the hand-over takes under 1 ms.
* When you press *Stop Camera*, viewers see a *Camera paused* card. If the webcam disconnects, they see *Waiting for the camera...* until it is back. They never see a frozen face.
* **Face shield** (on by default) protects your identity on air. Whenever the swapped face cannot be shown, the picture is blurred instead of showing your real face. That happens while the models are still loading, while a new swapped face is being prepared, when your head is turned too far for the detector, when your face is covered, or when nobody is in view. Other people in the picture are blurred too, and the swap stays with the same person when somebody comes closer. If somebody covers you completely, the swap is on them for that moment; when your face can be seen again it is blurred until the app has recognised you. No automatic protection is perfect: don't make it your only safeguard.
* For a smooth stream you need a GPU. On a CPU the swapped face itself updates only about once a second (motion-compensated mode keeps it moving with your head).
* Linux: create a v4l2loopback device (`sudo modprobe v4l2loopback devices=1 exclusive_caps=1`). macOS: OBS 30 or newer provides the virtual camera.

## 5. How it works

```
camera thread ──► newest frame only (no buffering)
                     │
processing thread ── SCRFD detection ─► 106 landmarks ─► IoU tracker + One-Euro smoothing
                     │                                            │
                     │          ┌──────────── sync mode ──────────┤
                     │          ▼                                 ▼ motion-compensated mode
                     │   inswapper_128 (aligned 128/256 px)    swap thread (background)
                     │          │                                    │ latest result carried to the
                     │          │ ◄── enhancer thread (optional):    │ current frame (optical flow)
                     │          │     GFPGAN 512 px, its newest detail layer is carried onto
                     │          │     every frame with optical flow (never waits for it)
                     ▼          ▼                                    ▼
             composite in aligned face space: landmark mask, mouth cut-out,
             Lab colour match, sharpening, warp back into the face region only
                     │
                     ├─► face shield (blur when the swap cannot be shown)
                     ├─► recorder thread (constant-rate MP4)
                     ├─► virtual camera thread (OBS Virtual Camera, keep-alive cards)
                     └─► GUI (latest frame wins; pre-scaled BGRA, no paint-time conversion)
```

* **No `insightface` pip package.** It needs a C++ compiler on Windows, which is the most common install failure. Detection, alignment, ArcFace, inswapper and GFPGAN are implemented directly on ONNX Runtime + NumPy + OpenCV.
* **No MediaPipe.** InsightFace's 106-point model gives the landmarks needed for masks and runs on the same GPU provider, so one runtime covers everything.
* **Aligned-space compositing.** Masks, colour statistics and sharpening are computed on fixed-size face crops, and only the face region of the frame is warped back. Blending cost (about 2-6 ms) does not grow with resolution.
* **The GUI is separate from the AI.** `visage/engine` has no Qt dependency. `visage/ui` talks to it through a small bridge.

```
visage/engine/   providers (CUDA/DirectML/CPU probing) · models (download/verify) · detector ·
                 networks (landmarks, ArcFace, inswapper, GFPGAN) · tracking · blending ·
                 enhance (background GFPGAN) · motion (carrying a face to a later frame) · pipeline ·
                 shield · camera · recorder · virtualcam · runtime (threads)
visage/ui/       theme · icons · widgets · preview · reference_panel · dialogs · main_window
tests/           test_engine.py, test_ui.py (simulated camera; for automated testing only), test_motion.py,
                 test_regressions.py (bugs that must not come back; needs no models)
```

## 6. Troubleshooting

Run **`check_system.bat`** first. It lists packages, tests each compute device on real hardware, lists cameras and measures how many frames per second your webcam really delivers. It also checks the models and runs a short speed test.

| Problem | Fix |
|---|---|
| `No space left on device` / `Errno 28` during `install.bat` | The drive ran out of space (the NVIDIA build needs about 4 GB free while installing). Free up space (Windows Settings → System → Storage → Temporary files, Recycle Bin), or move the VisageLive folder to another drive, then run `install.bat` again. It continues where it stopped and clears pip's download cache if space is still short. `install.bat --directml` needs only about 1.4 GB. |
| Installer warns that the folder is *inside OneDrive* | Move the VisageLive folder out of OneDrive (for example to `C:\VisageLive`) and run `install.bat` there. |
| RTX 50-series (5050-5090): slow first start or *CPU* | Update the NVIDIA driver to 580 or newer, then run `install.bat` again: only the CUDA 13 build of ONNX Runtime has native RTX 50 support. |
| Device shows *CPU* although you have an NVIDIA GPU | Update the NVIDIA driver (version 525 or newer), then re-run `install.bat`. `check_system.bat` shows the exact CUDA error. |
| *Camera unavailable - is it in use by another app?* | Close Teams, Zoom, OBS, the browser and anything else using the camera, then press the rescan button. Also check Windows Settings → Privacy → Camera → *Let desktop apps access your camera*. |
| Low FPS (often 7-15) and the preview says *Limited by webcam* | The webcam itself sends that few frames, so no GPU can make it faster. Most webcams lengthen the exposure in dim light: turn on **Low-light mode** (Camera section), add light in front of you, or press **Camera settings** and turn off *Low light compensation* / automatic exposure. If the app says the camera has no compressed mode at 1280×720, choose 640×480. |
| Low FPS on a GPU | Use 1280×720, turn off *High detail*, and keep *Detection resolution* at 320. (The *Face enhancer* runs beside the video and gives up GPU time by itself when the video falls behind.) If the face model can't keep up with the camera, the app turns on *Motion-compensated mode* by itself so the video keeps the camera's frame rate. |
| Low FPS on a CPU | Keep *Motion-compensated mode* on and use 640×480. Real-time quality needs a GPU. |
| Face flickers or is lost | Improve front lighting, lower *Face detection confidence*, raise *Tracking stability*. |
| The face *floats* or lags behind your expression | Turn *Motion-compensated mode* off (Performance) if you have an NVIDIA GPU, and keep *Tracking stability* at 0.5 or less. |
| When I turn my head, a front-facing face is pasted beside it, with square edges | That was motion-compensated mode reusing a face made before the turn; fixed in 1.3.2. Update, and on an NVIDIA GPU turn *Motion-compensated mode* off under Performance if it is on. |
| A fringe or hair on the forehead turns into a dark blurry smudge | Fixed in 1.3.4: above the brows, wherever the camera shows hair rather than skin, the real picture stays. Keep *Precise face mask* on (Face swap section). |
| A person next to me is blurred | That is *Face shield* (since 1.3.5): it hides every face that is not being swapped. Turn on *Swap every face*, or turn the shield off, to show a guest. |
| Visible edge or colour mismatch | Raise *Skin & lighting match* and *Edge softness*. Use a well-lit, front-facing reference photo. |
| *No virtual camera driver found* | Install OBS Studio (free) from obsproject.com, then turn *Virtual Cam* off and on again. |
| *The OBS Virtual Camera is busy* | OBS's own *Start Virtual Camera* is on. Stop it in OBS; Visage Live reconnects on its own. |
| The other app shows the OBS logo or a black picture | Visage Live is not sending: press *Virtual Cam* and check that the *Virtual cam* chip is green. Restart the other app if it was opened before OBS was installed. |
| *OBS Virtual Camera* missing in Discord / Zoom | Restart that app after installing OBS. |
| Logs | `%LOCALAPPDATA%\VisageLive\logs\visage.log`. `run_debug.bat` shows the log live in a console. If the app closes by itself or freezes for more than 5 seconds, `crash.log` in the same folder shows where it stopped: attach both files when you report it. |

## 7. Responsible use and privacy

* Only use photos of people who have **given you consent**. Do not impersonate, deceive, harass, or create sexual or defamatory content. Depending on where you live, this can be illegal.
* Saved screenshots, recordings and the virtual camera are labelled *"AI-generated face"* by default (Output → *AI-generated label*). Keep that label when you share or stream.
* In streams and calls, tell your audience that the face is synthetic. Using it to pass yourself off as a real, identifiable person can be fraud or impersonation.
* To know who is who after somebody covered you, the app keeps a few descriptions (512 numbers each) of the face being swapped. They stay in memory, are never saved or sent, and are erased when you stop the camera.
* Camera frames and photos are processed **only on your computer**. The app makes network connections only to download models, and only when you ask it to.

## 8. Development and tests

The tests drive the real engine and GUI with a **simulated camera**: a photo animated with rotation, translation and zoom. They check swapping, view modes, settings, screenshots, recording, camera unplug/reconnect, the virtual camera (through a test backend that behaves like the OBS device) and the face shield. The simulated camera exists only in `tests/`; the application always uses a real webcam.

```bash
python tests/test_engine.py --models models --target face_photo.jpg --reference other_face.jpg
```

```bash
python tests/test_ui.py --target face_photo.jpg --reference group_photo.jpg --out test_output
```

On Linux, put `QT_QPA_PLATFORM=offscreen` in front of the GUI test.

## 9. Licence

The Visage Live code is released under the [MIT License](LICENSE). The AI models are not part of this code: the app downloads them separately and each keeps its own licence (see [section 3](#3-ai-models-and-licences)). The InsightFace models allow non-commercial use only, so the app must not be used commercially with them.
