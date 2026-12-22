<p align="center">
  <img src="docs/banner_en.jpg" alt="Visage Live — a new face, live on stream" width="100%">
</p>

<h1 align="center">Visage Live</h1>

<p align="center">
  <b>Swap your face on your webcam, in real time.</b><br>
  Streams, Discord, Telegram, Zoom — everyone sees the new face, not yours.<br>
  <b>Free. Forever. No sign-up. Runs on your own PC.</b>
</p>

<p align="center">
  <a href="https://github.com/stanwaw052010-coder/facechanger/releases/latest/download/VisageLive.zip"><img alt="Download v1.3.5" src="https://img.shields.io/badge/%E2%AC%87%20Download-v1.3.5-8f6bff?style=for-the-badge"></a>
  <a href="https://facechanger.vercel.app"><img alt="Website" src="https://img.shields.io/badge/Website-facechanger.vercel.app-4d8dff?style=for-the-badge"></a>
  <img alt="Price: $0" src="https://img.shields.io/badge/Price-%240-3fd39a?style=for-the-badge">
  <img alt="Windows 10 and 11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-1e1e28?style=for-the-badge">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-5b6170?style=for-the-badge"></a>
  <a href="https://github.com/stanwaw052010-coder/facechanger/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/stanwaw052010-coder/facechanger?style=for-the-badge&color=f5c542&label=%E2%AD%90"></a>
  <a href="https://github.com/stanwaw052010-coder/facechanger/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/stanwaw052010-coder/facechanger/total?style=for-the-badge&color=3fd39a&label=downloads"></a>
</p>

<p align="center">
  <img src="docs/demo.gif" alt="Webcam frame, 106 tracking points and the new face" width="440"><br>
  <sub>A real webcam frame → 106 tracking points → a new face. This is the app's real output.<br>The new face is synthetic: that person does not exist.</sub>
</p>

<p align="center">
  <a href="README.md">🇷🇺 Русский</a> ·
  <a href="#-install-in-3-steps">Install</a> ·
  <a href="#-streams-discord-and-telegram">Streams and calls</a> ·
  <a href="#-faq">FAQ</a> ·
  <a href="https://facechanger.vercel.app">Website</a>
</p>

---

## ⚡ In short

Drop in **one photo** → hit **Start Camera** → a couple of seconds later your webcam shows a different face. It blinks, smiles, talks and turns its head with you.

Then pick the camera called **OBS Virtual Camera** in Discord, Telegram, Zoom or OBS, and the new face is live. For streams, calls, clips, or when you just don't want to show your face.

No cloud, no subscription, no "free for 3 days". Everything runs on your computer.

## 🔥 What you get

| | |
|---|---|
| 🆓 **Actually $0** | No subscription, no trial, no account, no ads, no "PRO version". The full source code is right here in this repo. |
| 🎥 **It's just a camera** | The video goes to *OBS Virtual Camera*, which OBS, Discord, Telegram, Zoom, Google Meet, Teams and browsers all see. |
| 😉 **Real expressions** | Blinks, smiles, speech and head turns carry over to the new face. You can keep your own mouth (teeth and tongue) so speech looks fully natural. |
| 🧲 **The face stays put** | Version 1.3 smooths head motion and expressions separately. In our test, face drift dropped by 58% and jitter while talking by 71%. |
| 🌙 **Dark room? Fine** | Low-light mode holds up to 30 fps in a dim room, where a typical webcam drops to 15 (if your camera allows manual exposure). |
| 🛡️ **Face shield** | If the swap can't keep up, the picture is blurred. If somebody else is in view, their face is blurred and the swap stays on you. The shield greatly lowers the risk of showing your real face, but it is not a guarantee. |
| 🔒 **100% local** | Not a single frame leaves your PC. The internet is only needed during setup to download the models. |
| 🧠 **Auto quality** | Turns on 256 px detail on NVIDIA by itself and steps it down if the GPU can't keep up. Optional GFPGAN face enhancement runs on its own thread since 1.3.1, so the video never waits for it. |
| 🎬 **One-click recording** | MP4 and PNG straight from the app, plus a before/after slider view. Ready-made content for TikTok and Reels. |
| 🔌 **Doesn't give up** | Camera unplugged or taken by another app? Visage Live reconnects and carries on by itself. |

## 🎯 Where it works

| Where | What to do |
|---|---|
| **OBS → Twitch, YouTube, Kick** | *Sources* → **+** → *Video Capture Device* → **OBS Virtual Camera** |
| **Discord** | *User Settings* → *Voice & Video* → *Camera* → **OBS Virtual Camera** |
| **Telegram Desktop** | pick **OBS Virtual Camera** in the video call settings |
| **Zoom, Google Meet, Teams** | *Video settings* → *Camera* → **OBS Virtual Camera** |
| **TikTok, Reels, Shorts** | record a clip with the **Record** button right in the app |

## 🚀 Install in 3 steps

1. Install **Python 3.12** from [python.org](https://www.python.org/downloads/windows/) and tick *Add python.exe to PATH*. Or in one line: `winget install Python.Python.3.12`.
2. **[Download VisageLive.zip](https://github.com/stanwaw052010-coder/facechanger/releases/latest/download/VisageLive.zip)** (0.3 MB) and unzip it, for example to `C:\VisageLive`. Not inside OneDrive and not in *Program Files*.
3. Run **`install.bat`**. It will:
   - detect your graphics card and install the matching engine: CUDA for NVIDIA, DirectML for AMD and Intel, CPU otherwise;
   - test the GPU for real, and fall back to DirectML if CUDA doesn't work;
   - show the model licences and, once you accept, download the models (about 470 MB);
   - create a Desktop shortcut.

Open the shortcut → drop in a face photo → **Start Camera**. Done.

> On NVIDIA the installer also downloads about 2.3 GB of CUDA libraries. You don't need the CUDA Toolkit, just the normal driver.

## 🎥 Streams, Discord and Telegram

1. Install the free **[OBS Studio](https://obsproject.com/download)** once. It adds a camera called *OBS Virtual Camera* to the system. OBS doesn't need to be running afterwards.
2. In Visage Live, press **Virtual Cam** (or `Ctrl+B`).
3. In Discord, Telegram, Zoom or OBS, choose the **OBS Virtual Camera** camera. That's it: viewers see the new face.

> 💡 Don't press OBS's own *Start Virtual Camera* while Visage Live is running: the device accepts only one sender.

**Shortcuts:** `Space` camera, `Ctrl+B` virtual camera, `Ctrl+R` record, `Ctrl+S` screenshot, `F11` full screen.

## 💻 What you need

| | Minimum | For smooth 25–30 fps |
|---|---|---|
| System | Windows 10 or 11, 64-bit | Windows 11 |
| Graphics | optional: it runs on the CPU, but the face itself updates about once a second | **NVIDIA GTX 1660 / RTX 2060 or newer** (RTX 50: driver 580+) |
| AMD and Intel | Radeon and Arc via DirectML | |
| RAM | 8 GB | 16 GB |
| Disk | about 1 GB | about 3 GB for NVIDIA (4 GB free while installing) |
| Camera | any USB or built-in webcam | 720p, 30 fps |

## 🎬 Promo videos

Vertical 9:16 videos, 46 seconds each, for TikTok, Reels, Shorts and Telegram channels:

- [Promo in English](promo/visage_live_ad_en.mp4)
- [Russian version with voiceover](promo/visage_live_ad_ru.mp4)

## 📰 How it works

Two articles on Habr (in Russian) about what's inside:

- [Why the face “floats” in real-time face swap, and how I fixed it](https://habr.com/ru/articles/1122494/): why the face jitters, lags behind the head and “boils”, and how that was fixed.
- [I sped up a neural network exactly 1× and the video stopped lagging](https://habr.com/ru/articles/1123092/): how the GFPGAN enhancer stopped eating the frame rate.

## ❓ FAQ

<details><summary><b>Is it really free? What's the catch?</b></summary><br>
There's no catch. No paid version, no subscription, no trial and no account. All the source code is in the <code>app/</code> folder, so you can see exactly what the app does.
</details>

<details><summary><b>Is my video sent anywhere?</b></summary><br>
No. Everything is processed on your computer. The app only goes online during setup, to download its components and models.
</details>

<details><summary><b>I only get 15 fps. Why?</b></summary><br>
Usually the webcam itself is the limit: in a dim room it lengthens the exposure and drops to 15 fps. Turn on <b>Low-light mode</b> in the <i>Camera</i> section. When the camera is the bottleneck, the app tells you so and suggests a fix.
</details>

<details><summary><b>The face enhancer (GFPGAN) lowers my FPS</b></summary><br>
Update to 1.3.1. Before, every frame waited for GFPGAN. Now it runs on its own thread beside the video, and between its updates the detail it found is carried onto new frames, following your expression. On a weaker GPU the detail simply updates less often. The stats line shows how many updates per second your PC manages (<b>Enhance n/s</b>). If the video still starts falling behind the camera, the enhancer gives up GPU time by itself.
</details>

<details><summary><b>The face floats or flickers</b></summary><br>
Update to 1.3, which has the new tracker. If you still notice it, move the <b>Tracking stability</b> slider to the right and add a bit of light.
</details>

<details><summary><b>I turned my head and the face stayed beside it, with square edges</b></summary><br>
Update to 1.3.2. When the app couldn't keep up with the camera, it switched on <b>Motion-compensated mode</b> and never switched it off. In that mode it pasted a face made before you turned. Now it checks whether the old face still fits the frame: it follows small turns, and on a big one it blurs the face until a new one is ready. On a graphics card the mode also turns itself off once the card keeps up with the camera. You'll find it under <i>Performance</i>.
</details>

<details><summary><b>The app freezes or closes when I change settings</b></summary><br>
Update to 1.3.3. On graphics cards that run through DirectML (the top right corner says <b>DirectML GPU</b>), one neural network could briefly be run from two threads at once, which could hang the card. That can't happen any more. If you have NVIDIA but it says DirectML, run <code>install.bat --cuda</code>: CUDA is faster. If the app still freezes or closes, send <code>visage.log</code> and <code>crash.log</code> from <code>%LOCALAPPDATA%\VisageLive\logs</code>: <code>crash.log</code> records where it stopped.
</details>

<details><summary><b>A fringe on my forehead turns into a dark blurry smudge</b></summary><br>
Update to 1.3.4. The face mask reaches onto the forehead above the brows, and the network redraws everything inside the mask at 128 px, so hair lying on the forehead came out as a blurry smudge. Now every frame the app compares the forehead with the skin on your cheeks, and wherever there is hair rather than skin above the brows, the camera's real picture stays. A bare forehead is left alone. It works while <b>Precise face mask</b> is on (<i>Face swap</i> section, on by default).
</details>

<details><summary><b>Why is the person next to me blurred?</b></summary><br>
That is <b>Face shield</b>. Since 1.3.5 it blurs every face that is not being swapped. Before, the app swapped the largest face in view: when somebody leaned closer to the camera, the swap moved to them and your own face was left uncovered. Now the swap stays on you. To show a guest, turn on <b>Swap every face</b> or turn the shield off.
</details>

<details><summary><b>Does it work without NVIDIA?</b></summary><br>
Yes: AMD and Intel run through DirectML, and any modern CPU works in a lighter mode. For a smooth stream you do need a GPU, though: on the CPU the face itself updates about once a second.
</details>

<details><summary><b>Mac or Linux?</b></summary><br>
The app is built and tested for Windows 10 and 11. You can run it by hand on other systems (see <a href="app/README.md">app/README.md</a>), but the installer is Windows-only.
</details>

<details><summary><b>Can I use it commercially?</b></summary><br>
The code, yes: it is MIT-licensed. The InsightFace face models, however, are licensed for non-commercial use only, so you cannot make money with the app while it uses them.
</details>

## ⚖️ One rule

Use **your own face**, or the face of someone who **agreed**. Don't deceive people, don't impersonate anyone and don't use it for fraud.

The *"AI-generated face"* tag on recordings, screenshots and the virtual camera is on by default. Keep it on when you publish.

## ⭐ Like it? Leave a star

Visage Live is free and ad-free. A star takes one click, and stars are what push a project up in GitHub search and recommendations. That's how other streamers find it, and it's a reason for the project to keep growing.

<p align="center">
  <a href="https://github.com/stanwaw052010-coder/facechanger"><b>⭐ Star this repo</b></a> ·
  send it to a streamer friend ·
  drop it in your Telegram chat
</p>

## 📁 What's in this repo

| Path | Contents |
|---|---|
| [`app/`](app/) | the app's source code (Python, PySide6, ONNX Runtime) and the [full manual](app/README.md) |
| [`VisageLive.zip`](VisageLive.zip) | the ready-to-install archive |
| `index.html`, `media/` | the website [facechanger.vercel.app](https://facechanger.vercel.app) |
| `docs/`, `promo/` | README images and promo videos |
| [`LICENSE`](LICENSE) | the MIT licence for the code |

## 🙌 Built with

[InsightFace](https://github.com/deepinsight/insightface) (SCRFD, 2d106det, ArcFace, inswapper) · [GFPGAN](https://github.com/TencentARC/GFPGAN) · [ONNX Runtime](https://onnxruntime.ai) · [OpenCV](https://opencv.org) · [PySide6](https://doc.qt.io/qtforpython-6/) · [pyvirtualcam](https://github.com/letmaik/pyvirtualcam) · [OBS Studio](https://obsproject.com)

## 📄 License

The Visage Live code is released under the **[MIT License](LICENSE)**: you can use, change and share it freely, including in your own projects. Just keep the copyright notice from the `LICENSE` file.

The AI models are not covered by it: the app downloads them separately and each keeps its own licence. The InsightFace models are for **non-commercial use only**; GFPGAN is Apache-2.0. Details in [app/README.md](app/README.md#3-ai-models-and-licences).

<p align="center"><sub>Visage Live 1.3.5 · Windows 10 and 11 · made for streamers</sub></p>
