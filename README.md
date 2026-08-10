# Vision Deck — YOLO26

![Vision Deck application icon](assets/vision-deck.svg)

Vision Deck is a native macOS operator console for the YOLO26 model family. It is designed for Apple Silicon: frames
stay on the Mac, inference uses PyTorch MPS / the Apple GPU when it is available, and there is no browser, HTTP API,
cloud inference, Base64 transport, or account requirement in the live-analysis path.

The interface is intentionally focused on three sources: the built-in or USB camera, a local image, and a public
RTSP/RTSPS/HTTP(S) CCTV stream. On macOS it asks for native camera permission before opening the AVFoundation-backed
OpenCV capture device.

> The first download/build needs an internet connection. After the seven weights have been placed in the bundle or a
> local `weights/` directory, inference is fully offline. Network is only used when you explicitly choose a CCTV URL.

## What is included

| UI mode | YOLO26 weight stored locally | Input support |
| --- | --- | --- |
| Detection | `yolo26m.pt` | Camera, image, CCTV |
| Tracking (ByteTrack) | `yolo26m.pt` | Camera, CCTV |
| Instance segmentation | `yolo26m-seg.pt` | Camera, image, CCTV |
| Semantic segmentation | `yolo26m-sem.pt` | Camera, image, CCTV |
| Depth estimation | `yolo26m-depth.pt` | Camera, image, CCTV |
| Classification | `yolo26m-cls.pt` | Camera, image, CCTV |
| Pose | `yolo26m-pose.pt` | Camera, image, CCTV |
| Oriented bounding boxes (OBB) | `yolo26m-obb.pt` | Camera, image, CCTV |

Vision Deck packages the **medium** checkpoint for every supported task. It is a quality-first default: all seven
workflows improve over nano, while tracking continues to share the medium detection checkpoint. For faster live
analysis, lower the input size before choosing a smaller model family.

## Install and run from source

Requirements: macOS 13 or later, Apple Silicon recommended, Python 3.10–3.12, and a camera if you want live input.
The project works on other platforms with CPU fallback, but the checked camera packaging workflow is macOS-specific.

```zsh
git clone https://github.com/polarbear0827/vision-deck-yolo26.git
cd vision-deck-yolo26
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the complete local model set once:

```zsh
python scripts/fetch_weights.py --destination weights
export VISION_DECK_WEIGHTS_DIR="$PWD/weights"
vision-deck
```

When the app opens, choose a task in the left rail, choose an input, then press **Start live analysis**. The top badge
will say `MPS APPLE GPU` when PyTorch can use your Apple GPU. The right-side inspector reports real inference latency
and effective FPS for the selected model and input size.

## Fully offline operation

For an air-gapped Mac, prepare the `weights/` folder on a connected machine with the command above, copy it to the
offline Mac, and point the app to it:

```zsh
export VISION_DECK_WEIGHTS_DIR="/Volumes/VisionDeckModels/weights"
vision-deck
```

The desktop bundle produced by the build command below places all seven weights inside
`Vision Deck.app/Contents/Resources/weights`; it therefore needs no `VISION_DECK_WEIGHTS_DIR` and has no network
dependency for camera or local-image inference.

Weights are intentionally excluded from Git. This avoids accidental multi-gigabyte Git history and makes the repo
safe to clone. Verify an offline directory contains exactly these files before deployment:

```text
yolo26m.pt          yolo26m-cls.pt      yolo26m-seg.pt      yolo26m-sem.pt
yolo26m-depth.pt    yolo26m-pose.pt     yolo26m-obb.pt
```

## Build the Finder app

Use the same virtual environment, then install the packager dependencies and build. The script refuses to overwrite
an existing app and verifies each required checkpoint before it begins.

```zsh
source .venv/bin/activate
python -m pip install pyinstaller
export VISION_DECK_WEIGHTS_DIR="$PWD/weights"
chmod +x scripts/build_macos_app.sh
scripts/build_macos_app.sh
open "dist/Vision Deck.app"
```

The build embeds the macOS camera usage description, native AVFoundation permission bridge, custom Vision Deck icon,
and all local weights, then ad-hoc-signs the result for local use. To distribute it beyond your own Mac, sign with a
Developer ID certificate and notarize it under your Apple Developer account.

## Camera setup and troubleshooting

1. Open **System Settings → Privacy & Security → Camera** and turn on **Vision Deck**.
2. Start the app and select **Camera**. The selected camera should be visible in the camera picker.
3. Press **Start live analysis** and accept the native macOS request if it appears. The session state changes from
   `Loading` to `Live` once a model frame has completed.

If the camera is listed but the state stops, quit other apps that might have exclusive access (FaceTime, Zoom,
browser tabs), reopen Vision Deck, and start it again. If macOS remembers a declined request, turn Vision Deck off
and on again in Camera privacy settings before relaunching.

## CCTV streams

Enter a publicly reachable `rtsp://`, `rtsps://`, `http://`, or `https://` video URL and select **Start CCTV
analysis**. Vision Deck only accepts these schemes and processes the stream locally. It does not publish a local web
server.

Treat a CCTV URL as a credential: do not commit links containing user names, passwords, private IPs, or tokens. A
stream is necessarily a network source, so it is the one mode that is not air-gapped by design.

## Apple Silicon performance

MPS is an Apple GPU backend for PyTorch. It helps, but it is not a guarantee of a fixed FPS: model task, first-load
time, thermal state, camera resolution, selected input size, and drawing the result all matter. For responsive live
analysis:

- Start with **Fast · 416 px** and the medium checkpoints supplied here.
- Let the first frame finish before judging latency; it initializes the model and MPS kernels.
- Use the built-in camera rather than a browser webcam relay.
- Keep the Mac plugged in and avoid Low Power Mode for long sessions.
- Compare the displayed **effective FPS**, not a camera's advertised FPS.

Vision Deck will clearly report `CPU FALLBACK` if MPS is unavailable, rather than pretending to accelerate. A future
CoreML detection export can be placed beside the weights as `yolo26m.mlpackage`; the UI will offer it only when that
export is present.

## Architecture

```text
Camera (Qt / AVFoundation) ─┐
Local image (OpenCV) ───────┼─> VisionEngine ─> YOLO26 + MPS ─> native Qt preview
CCTV (OpenCV) ──────────────┘                    │
                                                local weights
```

For macOS camera permissions and Qt multimedia background, see Apple's [AVCaptureDevice access API](https://developer.apple.com/documentation/avfoundation/avcapturedevice/requestaccessformediatype%3Acompletionhandler%3A),
the [Qt Camera Example](https://doc.qt.io/qtforpython-6/examples/example_multimedia_camera.html), and
[Qt permissions documentation](https://doc.qt.io/qt-6/permissions.html).

## Versioning and releases

The source version is in `pyproject.toml`. Releases use semantic versioning:

- `v0.2.0` — medium YOLO26 checkpoints are the quality-first default for every task.
- `v0.1.0` — first native, offline Apple Silicon release with nano checkpoints.
- Patch releases fix the app without changing the workflow.
- Minor releases add compatible workflows or model integrations.
- Major releases may change the local model layout or supported runtime requirements.

See [GitHub Releases](https://github.com/polarbear0827/vision-deck-yolo26/releases) for versioned release notes and
source snapshots. App bundles and model files are not committed to Git; build them locally using the deterministic
script above.

## License and acknowledgements

Vision Deck is distributed under the [GNU Affero General Public License v3.0](LICENSE). It uses the
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) Python package and its YOLO26 model family. Review
Ultralytics' license and commercial licensing terms before distributing a derivative application.
