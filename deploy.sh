#!/bin/bash
# Build and deploy/update the motion-detector .deb on a remote host over SSH.
#
# Usage: ./deploy.sh <ssh-host> [version]
#   <ssh-host>  destination from ~/.ssh/config (e.g. elk1) - must connect
#               as a user capable of passwordless-or-interactive sudo
#   [version]   package version to build (default: a timestamp, so every
#               deploy is a fresh version and re-deploys upgrade cleanly)
#
# Builds happen ON the remote host (not locally) since dpkg-deb is a Debian
# tool - this script just rsyncs the source over and drives the build +
# install remotely, so it works from any machine (including macOS) that has
# ssh/rsync, regardless of whether dpkg-deb is available locally.
set -euo pipefail

usage() {
    echo "Usage: $0 <ssh-host> [version]" >&2
    echo "  <ssh-host>  SSH destination from ~/.ssh/config (e.g. elk1)" >&2
    echo "  [version]   Package version to build (default: timestamp)" >&2
    exit 1
}

HOST="${1:-}"
[ -z "$HOST" ] && usage

VERSION="${2:-$(date +%Y.%m.%d.%H%M%S)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_DIR="motion-detector-deploy"
DEB_FILE="dist/motion-detector_${VERSION}_all.deb"

echo "==> Deploying motion-detector v${VERSION} to '${HOST}'"

echo "==> Syncing source to ${HOST}:~/${REMOTE_DIR}/ ..."
# Excludes real secrets (.env) and anything not needed to build the .deb -
# there's no reason to ship the local dev .env's tokens across the network.
rsync -az --delete \
    --exclude='.git/' \
    --exclude='.env' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='dist/' \
    --exclude='packaging/build/' \
    --exclude='models/' \
    "${SCRIPT_DIR}/" "${HOST}:${REMOTE_DIR}/"

echo "==> Building .deb on ${HOST} ..."
ssh "${HOST}" "cd ${REMOTE_DIR} && chmod +x packaging/build-deb.sh && ./packaging/build-deb.sh ${VERSION}"

echo "==> Ensuring python3-venv is consistent on ${HOST} (sudo may prompt) ..."
# python3-venv's dependency on an exact-matching pythonX.Y-venv build can
# transiently fall out of lockstep with the installed pythonX.Y interpreter
# on the host (e.g. a point-release landed for one but not the other yet).
# `apt install ./local.deb` won't fix that itself - it's conservative about
# touching unrelated already-installed packages - so resolve python3-venv
# on its own first, giving apt's solver full latitude to bring the two back
# in sync using only repo packages, before the local .deb even enters the
# picture.
ssh -t "${HOST}" "sudo apt update && sudo apt install -y python3-venv"

echo "==> Installing/upgrading on ${HOST} (sudo may prompt for a password) ..."
ssh -t "${HOST}" "cd ${REMOTE_DIR} && sudo apt install -y ./${DEB_FILE}"

echo "==> Ensuring the classification model is present on ${HOST} (sudo may prompt) ..."
# The .deb only creates an empty /opt/motion-detector/models/ - it never
# populates it (the model's not part of the package, and downloading it
# unconditionally at package-install time would be a surprising side
# effect of `apt install`). Fetch the standard COCO SSD MobileNet model
# here instead, skipping if it's already present.
ssh -t "${HOST}" '
    set -e
    MODEL_DIR=/opt/motion-detector/models
    if [ -f "$MODEL_DIR/ssd_mobilenet.tflite" ] && [ -f "$MODEL_DIR/coco_labels.txt" ]; then
        echo "model already present, skipping download."
    else
        command -v unzip >/dev/null || sudo apt install -y unzip
        curl -sL -o /tmp/ssd.zip https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
        unzip -oq /tmp/ssd.zip -d /tmp/ssd
        sudo mkdir -p "$MODEL_DIR"
        sudo cp /tmp/ssd/detect.tflite "$MODEL_DIR/ssd_mobilenet.tflite"
        sudo cp /tmp/ssd/labelmap.txt "$MODEL_DIR/coco_labels.txt"
        sudo chmod 755 "$MODEL_DIR"
        sudo chmod 644 "$MODEL_DIR/ssd_mobilenet.tflite" "$MODEL_DIR/coco_labels.txt"
        rm -rf /tmp/ssd.zip /tmp/ssd
        echo "model installed."
    fi
'

echo "==> Restarting motion-detector on ${HOST} if it's active or failed (sudo may prompt) ..."
# postinst only restarts an already-active service, and does so *before*
# the model/env fixes above even run - so without this, a service that
# crashed on old/missing config would stay crashed even after everything
# above fixes it. Only acts if the service has actually been started
# before (active or failed) - a genuinely fresh install stays stopped
# until the admin has configured .env/cameras.json, same as always.
ssh -t "${HOST}" '
    if systemctl is-active --quiet motion-detector || systemctl is-failed --quiet motion-detector; then
        sudo systemctl reset-failed motion-detector || true
        sudo systemctl restart motion-detector
    else
        echo "motion-detector has never been started - leaving it stopped (run: systemctl start motion-detector once config is ready)."
    fi
'

echo "==> Service status:"
ssh "${HOST}" "systemctl status motion-detector --no-pager" || true

echo "==> Recent logs:"
ssh "${HOST}" "journalctl -u motion-detector -n 20 --no-pager" || true

echo "==> Done (v${VERSION})."
