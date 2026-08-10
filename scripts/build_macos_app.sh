#!/bin/zsh
# Build a Finder-launchable, ad-hoc-signed macOS bundle with every local YOLO26 medium weight.

set -euo pipefail

script_dir="${0:A:h}"
project_root="${script_dir:h}"
python_bin="${VISION_DECK_PYTHON:-python3}"
weights_dir="${VISION_DECK_WEIGHTS_DIR:-${project_root}/weights}"
dist_dir="${VISION_DECK_DIST_DIR:-${project_root}/dist}"
build_dir="$(mktemp -d "${TMPDIR:-/tmp}/vision-deck-build.XXXXXX")"
app_path="$dist_dir/Vision Deck.app"
required_weights=(
  yolo26m.pt
  yolo26m-cls.pt
  yolo26m-seg.pt
  yolo26m-sem.pt
  yolo26m-depth.pt
  yolo26m-pose.pt
  yolo26m-obb.pt
)

if [[ ! -d "$weights_dir" ]]; then
  print -u2 "Weights directory not found: $weights_dir"
  exit 1
fi
if [[ -e "$app_path" ]]; then
  print -u2 "Refusing to overwrite existing app: $app_path"
  exit 1
fi
for weight in "${required_weights[@]}"; do
  if [[ ! -f "$weights_dir/$weight" ]]; then
    print -u2 "Missing required weight: $weights_dir/$weight"
    exit 1
  fi
done

mkdir -p "$dist_dir"
"$python_bin" -m PyInstaller \
  --noconfirm \
  --clean \
  --windowed \
  --name "Vision Deck" \
  --osx-bundle-identifier "com.visiondeck.yolo26" \
  --icon "$project_root/assets/VisionDeck.icns" \
  --paths "$project_root" \
  --add-data "$weights_dir:weights" \
  --collect-all ultralytics \
  --collect-all cv2 \
  --collect-all AVFoundation \
  --collect-all Foundation \
  --collect-all objc \
  --hidden-import PySide6.QtMultimedia \
  --distpath "$dist_dir" \
  --workpath "$build_dir/work" \
  --specpath "$build_dir/spec" \
  "$project_root/vision_deck/desktop/app.py"

app_plist="$app_path/Contents/Info.plist"
/usr/libexec/PlistBuddy -c 'Add :NSCameraUsageDescription string Vision Deck needs camera access for local YOLO26 analysis.' "$app_plist" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c 'Set :NSCameraUsageDescription Vision Deck needs camera access for local YOLO26 analysis.' "$app_plist"
/usr/libexec/PlistBuddy -c 'Set :CFBundleShortVersionString 0.2.0' "$app_plist"
/usr/libexec/PlistBuddy -c 'Add :CFBundleVersion string 2' "$app_plist" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c 'Set :CFBundleVersion 2' "$app_plist"
/usr/bin/codesign --force --deep --sign - "$app_path"

print "Built $app_path"
