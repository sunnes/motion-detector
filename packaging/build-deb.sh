#!/bin/sh
# Build the motion-detector .deb. Must run on Debian/Ubuntu (or a
# debian:stable container) - dpkg-deb isn't available on macOS.
set -e

VERSION="${1:-1.0.0}"
PKG=motion-detector
ARCH=all

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$SCRIPT_DIR/build/${PKG}_${VERSION}_${ARCH}"
DIST_DIR="$REPO_DIR/dist"

if ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "dpkg-deb not found. Build this on a Debian/Ubuntu host, e.g.:" >&2
  echo "  docker run --rm -v \"$REPO_DIR\":/src -w /src debian:stable ./packaging/build-deb.sh $VERSION" >&2
  exit 1
fi

rm -rf "$BUILD_DIR"
mkdir -p \
  "$BUILD_DIR/DEBIAN" \
  "$BUILD_DIR/opt/$PKG" \
  "$BUILD_DIR/etc/$PKG" \
  "$BUILD_DIR/lib/systemd/system"

cp "$REPO_DIR/app.py" "$BUILD_DIR/opt/$PKG/app.py"
cp "$REPO_DIR/detection.py" "$BUILD_DIR/opt/$PKG/detection.py"
cp "$REPO_DIR/requirements.txt" "$BUILD_DIR/opt/$PKG/requirements.txt"

# Read by app.py at startup to log the running version - see _read_app_version()
# there. Written here (not committed to the repo) so it always matches the
# version this .deb was actually built as.
echo "$VERSION" > "$BUILD_DIR/opt/$PKG/VERSION"
cp "$REPO_DIR/cameras.example.json" "$BUILD_DIR/etc/$PKG/cameras.example.json"
cp "$SCRIPT_DIR/motion-detector.service" "$BUILD_DIR/lib/systemd/system/motion-detector.service"

# /etc is for configuration only - the (multi-MB, binary) classification
# model doesn't belong there. The repo's own .env.example correctly uses a
# relative "models/..." path for local/manual runs (no /etc involved at
# all there); for the packaged deployment, rewrite it to the absolute path
# under /opt/motion-detector/models instead, since WorkingDirectory is
# /etc/motion-detector and a bare relative default would otherwise resolve
# into /etc.
sed \
  -e "s#^DETECTION_MODEL_PATH=.*#DETECTION_MODEL_PATH=/opt/$PKG/models/ssd_mobilenet.tflite#" \
  -e "s#^DETECTION_LABELS_PATH=.*#DETECTION_LABELS_PATH=/opt/$PKG/models/coco_labels.txt#" \
  "$REPO_DIR/.env.example" > "$BUILD_DIR/etc/$PKG/.env.example"

sed "s/__VERSION__/$VERSION/" "$SCRIPT_DIR/DEBIAN/control" > "$BUILD_DIR/DEBIAN/control"
cp "$SCRIPT_DIR/DEBIAN/postinst" "$BUILD_DIR/DEBIAN/postinst"
cp "$SCRIPT_DIR/DEBIAN/prerm" "$BUILD_DIR/DEBIAN/prerm"
cp "$SCRIPT_DIR/DEBIAN/postrm" "$BUILD_DIR/DEBIAN/postrm"

chmod 755 "$BUILD_DIR/DEBIAN/postinst" "$BUILD_DIR/DEBIAN/prerm" "$BUILD_DIR/DEBIAN/postrm"
chmod 644 "$BUILD_DIR/DEBIAN/control"
chmod 755 "$BUILD_DIR/opt/$PKG/app.py"
chmod 644 "$BUILD_DIR/opt/$PKG/detection.py"
chmod 644 "$BUILD_DIR/opt/$PKG/requirements.txt"
chmod 644 "$BUILD_DIR/opt/$PKG/VERSION"
chmod 644 "$BUILD_DIR/etc/$PKG/.env.example" "$BUILD_DIR/etc/$PKG/cameras.example.json"
chmod 644 "$BUILD_DIR/lib/systemd/system/motion-detector.service"

mkdir -p "$DIST_DIR"
OUT="$DIST_DIR/${PKG}_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$BUILD_DIR" "$OUT"

echo "Built $OUT"
