#!/usr/bin/env python3
"""Interactive tool: draw rectangular ignore_regions on a still image with the
mouse, then print them in the exact list format cameras.json expects.

The image is resized to --downscale-width (640 by default, matching
DEFAULT_DOWNSCALE_WIDTH and detect_motion()'s own resize) before display and
before regions are drawn, since ignore_regions coordinates are applied in
that resized-frame space, not the source image's native resolution.

Examples:
  python3 tools/regions.py snapshot.png
  python3 tools/regions.py snapshot.png --downscale-width 640
  python3 tools/regions.py snapshot.png --camera cam3   # reads downscale_width from cameras.json

Controls:
  Left-drag     draw a rectangle
  u / z         undo the last rectangle
  r             clear all rectangles
  enter / p     print the current list to the console (without quitting)
  q / Esc       print the final list and quit
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from detection import build_default_detection

from tools.detector import load_camera_detection


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="Path to a still image (.png, .jpg, etc.) to draw regions on")
    p.add_argument(
        "--camera",
        help="Seed --downscale-width from this camera's block in cameras.json, "
        "instead of passing it explicitly",
    )
    p.add_argument("--cameras-config", default=os.environ.get("CAMERAS_CONFIG_PATH", "cameras.json"))
    p.add_argument("--downscale-width", type=int)
    return p.parse_args()


def normalize(p1, p2, max_w, max_h):
    """Turns two drag corners into a top-left-origin (x, y, w, h) box,
    clamped to the image bounds - mouse events can report coordinates
    slightly outside the window while dragging near an edge."""
    x1, y1 = p1
    x2, y2 = p2
    x1, x2 = sorted((max(0, min(x1, max_w)), max(0, min(x2, max_w))))
    y1, y2 = sorted((max(0, min(y1, max_h)), max(0, min(y2, max_h))))
    return x1, y1, x2 - x1, y2 - y1


def format_regions(regions):
    boxes = ", ".join(f"[{x}, {y}, {w}, {h}]" for x, y, w, h in regions)
    return f'"ignore_regions": [{boxes}]'


def main():
    args = parse_args()

    if not os.path.exists(args.image):
        raise SystemExit(f"Image not found: {args.image}")

    defaults = build_default_detection()
    downscale_width = args.downscale_width
    if downscale_width is None:
        downscale_width = (
            load_camera_detection(args.cameras_config, args.camera, defaults)["downscale_width"]
            if args.camera
            else defaults["downscale_width"]
        )

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    height, width = image.shape[:2]
    target_height = int(height * (downscale_width / width))
    base_image = cv2.resize(image, (downscale_width, target_height))
    max_w, max_h = downscale_width, target_height

    print(f"[IMAGE] {args.image} native={width}x{height} -> resized={downscale_width}x{target_height}")
    print(__doc__.split("Controls:")[1].lstrip("\n"))

    regions = []
    state = {"drawing": False, "start": None, "current": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["start"] = (x, y)
            state["current"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            state["current"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
            state["drawing"] = False
            state["current"] = (x, y)
            rx, ry, rw, rh = normalize(state["start"], state["current"], max_w, max_h)
            if rw > 0 and rh > 0:
                regions.append((rx, ry, rw, rh))
            state["start"] = None

    window = "regions"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        display = base_image.copy()
        for x, y, w, h in regions:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 2)
        if state["drawing"] and state["start"] and state["current"]:
            rx, ry, rw, rh = normalize(state["start"], state["current"], max_w, max_h)
            cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (0, 0, 255), 1)
        cv2.imshow(window, display)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("u"), ord("z")):
            if regions:
                removed = regions.pop()
                print(f"[UNDO] removed {list(removed)}")
        elif key == ord("r"):
            regions.clear()
            print("[RESET] cleared all regions")
        elif key in (13, ord("p")):
            print(format_regions(regions))
        elif key in (27, ord("q")):
            break

    cv2.destroyAllWindows()
    print()
    print(format_regions(regions))


if __name__ == "__main__":
    main()
