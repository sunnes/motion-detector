#!/usr/bin/env python3
"""Shared motion + object detection pipeline. Used by both app.py (the live
RTSP service) and tools/detector.py (offline tuning against a recorded
video) so a parameter or algorithm change made for one is automatically
picked up by the other."""
import math
import os
import sys

import cv2
import numpy as np


def load_dotenv(path=".env"):
    """Minimal .env loader (no external dependency)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def env_bool(name, default):
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def build_default_detection():
    """Fallback detection settings sourced from the DEFAULT_* env vars, used
    for any camera that doesn't override a given key in its own "detection"
    block in cameras.json."""
    return {
        "min_contour_area": int(os.environ.get("DEFAULT_MIN_CONTOUR_AREA", 2000)),
        "cooldown_seconds": int(os.environ.get("DEFAULT_COOLDOWN_SECONDS", 10)),
        "mog2_history": int(os.environ.get("DEFAULT_MOG2_HISTORY", 500)),
        "mog2_var_threshold": int(os.environ.get("DEFAULT_MOG2_VAR_THRESHOLD", 25)),
        # MOG2's own cast-shadow heuristic: a pixel that's merely darker than
        # the learned background (not a different hue) is classified as
        # "shadow" rather than foreground, and detect_motion()'s threshold
        # step discards shadow pixels entirely - by design, so an actual
        # cast shadow (a parked car's, a building's) never registers as
        # motion. But the same heuristic can misfire on a real subject
        # walking through a shaded area (a doorway alcove, a spot already in
        # shade) whose own brightness change looks like a plausible shadow
        # rather than a clearly different object - invisible to every
        # downstream setting (min_contour_area, trajectory filter) since it
        # never reaches the contour step at all. Raising this (OpenCV's
        # shadowThreshold, default 0.5) narrows what still counts as
        # "shadow" to only the lightest darkening, so a real object's
        # stronger brightness change gets classified as foreground instead;
        # validate per-camera against footage of a real miss, the same way
        # as the other MOG2 settings above.
        "mog2_shadow_threshold": float(os.environ.get("DEFAULT_MOG2_SHADOW_THRESHOLD", 0.5)),
        "downscale_width": int(os.environ.get("DEFAULT_DOWNSCALE_WIDTH", 640)),
        "blur_kernel_size": int(os.environ.get("DEFAULT_BLUR_KERNEL_SIZE", 21)),
        "frame_skip": int(os.environ.get("DEFAULT_FRAME_SKIP", 1)),
        "erode_iterations": int(os.environ.get("DEFAULT_ERODE_ITERATIONS", 1)),
        "motion_enabled": env_bool("DEFAULT_MOTION_ENABLED", True),
        "classification_enabled": env_bool("DEFAULT_CLASSIFICATION_ENABLED", False),
        "classification_confidence": float(os.environ.get("DEFAULT_CLASSIFICATION_CONFIDENCE", 0.5)),
        # [x, y, w, h] boxes (in downscale_width-space pixel coordinates) to
        # blank out of the motion mask - e.g. a camera's own burned-in
        # timestamp overlay, which otherwise reads as permanent motion since
        # it changes every second. No DEFAULT_* env var: a list of pixel
        # rects is specific to one camera's framing, so this is only ever
        # set per-camera in cameras.json.
        "ignore_regions": [],
        # See MotionTrajectoryTracker: requires a motion contour's centroid
        # to actually go somewhere over a short window, not just be present
        # - filters out in-place jitter (an IR-lit spider thread trembling
        # close to the lens, an insect vibrating in place) that a
        # single-frame contour test can't distinguish from genuine small/
        # distant motion, since both produce similarly small, sporadically-
        # appearing contours.
        "trajectory_enabled": env_bool("DEFAULT_TRAJECTORY_ENABLED", True),
        "trajectory_min_seconds": float(os.environ.get("DEFAULT_TRAJECTORY_MIN_SECONDS", 0.6)),
        "trajectory_min_displacement": float(os.environ.get("DEFAULT_TRAJECTORY_MIN_DISPLACEMENT", 18)),
        "trajectory_min_persistence": float(os.environ.get("DEFAULT_TRAJECTORY_MIN_PERSISTENCE", 0.5)),
        "trajectory_max_gap_seconds": float(os.environ.get("DEFAULT_TRAJECTORY_MAX_GAP_SECONDS", 1.0)),
        "trajectory_confirm_frames": int(os.environ.get("DEFAULT_TRAJECTORY_CONFIRM_FRAMES", 2)),
    }


def build_background_subtractor(detection):
    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=detection["mog2_history"],
        varThreshold=detection["mog2_var_threshold"],
        detectShadows=True,
    )
    back_sub.setShadowThreshold(detection["mog2_shadow_threshold"])
    return back_sub


def detect_motion(frame, detection, back_sub):
    """Downscale -> blur -> background-subtract -> erode/dilate -> largest
    contour over min_contour_area. Returns (resized_frame, contour, area) -
    contour/area are None if nothing beat the threshold."""
    blur_kernel = (detection["blur_kernel_size"], detection["blur_kernel_size"])
    downscale_width = detection["downscale_width"]
    min_contour_area = detection["min_contour_area"]
    erode_iterations = detection["erode_iterations"]

    height, width = frame.shape[:2]
    target_height = int(height * (downscale_width / width))
    resized_frame = cv2.resize(frame, (downscale_width, target_height))

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(resized_frame, blur_kernel, 0)

    # Compute frame difference mask
    fg_mask = back_sub.apply(blurred)
    _, thresh = cv2.threshold(fg_mask, 250, 255, cv2.THRESH_BINARY)

    # Blank out configured ignore regions (e.g. a burned-in timestamp
    # overlay that ticks every second) before contour-finding - this is
    # permanent, always-on "motion" that no amount of area/threshold tuning
    # can distinguish from genuine faint motion elsewhere in frame, since
    # both produce similarly small contours.
    for x, y, w, h in detection.get("ignore_regions", []):
        thresh[y : y + h, x : x + w] = 0

    # Erode away small/scattered noise (IR-lit spider webs, rain, insects)
    # before growing what's left - otherwise dilate() below inflates that
    # noise into blobs big enough to pass min_contour_area.
    if erode_iterations > 0:
        thresh = cv2.erode(thresh, None, iterations=erode_iterations)

    dilated = cv2.dilate(thresh, None, iterations=2)

    # Find the largest motion contour over the threshold
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour, largest_area = None, min_contour_area
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > largest_area:
            largest_area, largest_contour = area, contour

    if largest_contour is None:
        return resized_frame, None, None
    return resized_frame, largest_contour, largest_area


class MotionTrajectoryTracker:
    """Turns detect_motion()'s per-frame contour signal into a "confirmed"
    signal that only goes True once the contour's centroid has kept moving
    in a broadly consistent direction for a little while, rather than merely
    being present. A single frame's contour can't tell a real small/distant
    mover apart from an IR-lit spider thread trembling close to the lens or
    an insect vibrating in place - both clear min_contour_area the same way.
    Across frames the difference shows up in how the centroid moves: real
    motion accumulates displacement in roughly one direction, while in-place
    jitter wanders back and forth (or in a small loop) without ever really
    getting anywhere.

    Tracked as net_displacement (distance between the window's first and
    last centroid) and persistence (net_displacement / total path length
    the centroid actually traveled across the window, i.e. how "straight"
    the movement was - 1.0 for a dead-straight line, near 0 for back-and-
    forth or circular wandering). Both must clear their threshold once the
    track has spanned min_seconds.

    Call update(contour, now) once per processed frame - contour is that
    frame's own largest motion contour (detect_motion()'s return value), or
    None if the frame had none. now is any monotonically increasing seconds
    value (video_time in tools/detector.py, time.time() in app.py) - only
    differences between calls matter, not its absolute value. A gap longer
    than max_gap_seconds between two contour-bearing frames resets the
    track, so a real object that starts, briefly pauses, and moves again
    isn't given credit for its (unrelated) motion before the pause.

    A single stray frame - some unrelated one-off blob (a compression
    artifact, a brief specular flash) appearing far from wherever the
    tracked contour has actually been - can pass the displacement/
    persistence check on the exact frame it appears, since at that instant
    it's the single largest segment in the window and dominates both the
    net displacement and the path length. It's indistinguishable from a
    genuine sudden appearance without seeing whether the *next* frame
    continues from there or snaps back to its former spot - which is
    exactly what confirm_frames requires: the check must pass on
    confirm_frames in a row (default 2) before update() actually reports
    True, so a real, sustained move gets confirmed one frame later while an
    isolated outlier - immediately followed by a frame back near its old
    position - never accumulates a second consecutive pass."""

    def __init__(self, min_seconds, min_displacement, min_persistence, max_gap_seconds, confirm_frames=2):
        self.min_seconds = min_seconds
        self.min_displacement = min_displacement
        self.min_persistence = min_persistence
        self.max_gap_seconds = max_gap_seconds
        self.confirm_frames = confirm_frames
        self._track = []  # [(time, cx, cy), ...], oldest first
        self._last_seen = None
        self._confirm_streak = 0

    def update(self, contour, now):
        if contour is None:
            if self._last_seen is not None and now - self._last_seen > self.max_gap_seconds:
                self._track.clear()
                self._last_seen = None
            self._confirm_streak = 0
            return False

        if self._last_seen is not None and now - self._last_seen > self.max_gap_seconds:
            self._track.clear()
        self._last_seen = now

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w / 2, y + h / 2
        else:
            cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        self._track.append((now, cx, cy))

        # Retain a bit more than min_seconds of history (not just exactly
        # min_seconds) - the span check below needs at least one point
        # older than min_seconds to still be around to prove the window is
        # that long, so trimming at exactly min_seconds would evict it the
        # instant it'd become useful and the check could never pass at all.
        # The 1.5x margin still evicts a brief, already-reverted excursion
        # (a stray blob unrelated to the tracked jitter, gone again a frame
        # or two later) well before it can go on making perfectly ordinary
        # subsequent jitter look like it net-displaced away from that stale
        # point.
        cutoff = now - (self.min_seconds * 1.5)
        while len(self._track) > 2 and self._track[0][0] < cutoff:
            self._track.pop(0)

        if not self._meets_threshold():
            self._confirm_streak = 0
            return False
        self._confirm_streak += 1
        return self._confirm_streak >= self.confirm_frames

    def _meets_threshold(self):
        t0, fx, fy = self._track[0]
        t1, lx, ly = self._track[-1]
        if t1 - t0 < self.min_seconds:
            return False

        path_length = sum(
            math.hypot(x1 - x0, y1 - y0)
            for (_, x0, y0), (_, x1, y1) in zip(self._track, self._track[1:])
        )
        if path_length == 0:
            return False

        net_displacement = math.hypot(lx - fx, ly - fy)
        if net_displacement < self.min_displacement:
            return False
        if (net_displacement / path_length) < self.min_persistence:
            return False

        # Direction-consistency: net displacement and persistence alone
        # both look fine for a "there and back" round trip on the exact
        # frame it's partway through its outbound leg - indistinguishable,
        # in that instant, from a real object that just started moving. So
        # split the window at its midpoint and require the first-half and
        # second-half displacement vectors to point in a broadly similar
        # direction (positive dot product); a reversal partway through the
        # window flips the second vector against the first and fails this,
        # while continuous motion - even gently curving - keeps them
        # pointing the same general way.
        mid_time = (t0 + t1) / 2
        mid_index = min(range(len(self._track)), key=lambda i: abs(self._track[i][0] - mid_time))
        mid_index = max(1, min(mid_index, len(self._track) - 2))
        _, mx, my = self._track[mid_index]
        v1x, v1y = mx - fx, my - fy
        v2x, v2y = lx - mx, ly - my
        return (v1x * v2x + v1y * v2y) > 0


def build_trajectory_tracker(detection):
    return MotionTrajectoryTracker(
        min_seconds=detection["trajectory_min_seconds"],
        min_displacement=detection["trajectory_min_displacement"],
        min_persistence=detection["trajectory_min_persistence"],
        max_gap_seconds=detection["trajectory_max_gap_seconds"],
        confirm_frames=detection["trajectory_confirm_frames"],
    )


def crop_to_contour(resized_frame, contour):
    """Pads the contour's bounding box by 30% to give the classifier some
    surrounding context. That padding is generous enough to sometimes pull
    in a stationary object sitting right next to the real motion (e.g. an
    already-parked car beside a person walking by) - detection_overlaps_motion()
    below is what actually rules that out, by checking the classifier's own
    detection box against the unpadded contour rather than trusting
    proximity alone. Returns (crop, (x0, y0)) - the offset is needed to map
    a detection box from crop-local back to resized_frame-local coordinates."""
    x, y, w, h = cv2.boundingRect(contour)
    pad_x, pad_y = int(w * 0.3), int(h * 0.3)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1 = min(resized_frame.shape[1], x + w + pad_x)
    y1 = min(resized_frame.shape[0], y + h + pad_y)
    return resized_frame[y0:y1, x0:x1], (x0, y0)


def detection_overlaps_motion(box, crop_offset, contour, min_overlap=0.3):
    """True if a classifier's detection box actually overlaps the real
    motion contour that triggered classification - not just the padded
    crop around it (see crop_to_contour()). Checks what fraction of the
    contour's own bounding box is covered by the detection, rather than
    full IoU, since a detection box legitimately spanning more than the
    exact moving part (e.g. a person's whole body when only an arm moved)
    would otherwise read as "not overlapping" under strict IoU.

    box is (x, y, w, h) in the crop's own pixel coordinates (as returned by
    best_target_detection()/classify_frame()); crop_offset is that crop's
    (x0, y0) within the same frame the contour was found in (from
    crop_to_contour())."""
    bx, by, bw, bh = box
    ox, oy = crop_offset
    det_x0, det_y0 = bx + ox, by + oy
    det_x1, det_y1 = det_x0 + bw, det_y0 + bh

    cx, cy, cw, ch = cv2.boundingRect(contour)
    contour_area = cw * ch
    if contour_area <= 0:
        return False

    ix0, iy0 = max(det_x0, cx), max(det_y0, cy)
    ix1, iy1 = min(det_x1, cx + cw), min(det_y1, cy + ch)
    if ix1 <= ix0 or iy1 <= iy0:
        return False

    intersection = (ix1 - ix0) * (iy1 - iy0)
    return (intersection / contour_area) >= min_overlap


class ClassificationDebouncer:
    """Fixes a failure mode of gating classification behind cooldown_seconds
    directly: a fast-moving object's very first frame to cross
    min_contour_area is often a poor, partial view (e.g. just entering
    frame). If that frame's classification result is what gets used for the
    whole cooldown window, every later, better frame of the same object's
    transit (e.g. filling half the frame a second later) is silently
    skipped - and the object may well have left the scene again before the
    cooldown window reopens.

    Firing on the *first* frame whose score merely clears
    classification_confidence isn't enough either - that can still lock in
    a weak, wrong guess (e.g. "person" at 51%) moments before a much better,
    correct one (e.g. "car" at 79%) later in the same pass. So instead this
    tracks the single best classification seen across a motion streak, and
    only commits once: either when the streak ends, or - so a long/
    continuous motion streak still reports something instead of never
    resolving - whenever the caller signals a "checkpoint" (its own
    cooldown_seconds has elapsed since the last actual fire).

    Call observe(result, checkpoint) once per frame that has motion, where
    result is classify_frame()'s output (or None) and checkpoint is
    (time since the caller's last real fire) > cooldown_seconds. Call
    idle() once per frame with no motion. Both return (should_fire, best);
    best is the highest-scoring result seen since the last fire, or None if
    real motion occurred but nothing ever cleared confidence ("real motion,
    nothing recognized"). The caller still applies its own cooldown_seconds
    check before actually firing - checkpoint-triggered fires already
    satisfy it by construction, but a short streak flushed by idle() may
    not, so that check still matters for those."""

    def __init__(self):
        self._saw_motion = False
        self._best = None

    def observe(self, result, checkpoint):
        self._saw_motion = True
        if result is not None and (self._best is None or result[1] > self._best[1]):
            self._best = result
        if checkpoint:
            return self._flush()
        return False, None

    def idle(self):
        if self._saw_motion:
            return self._flush()
        return False, None

    def _flush(self):
        saw_motion, best = self._saw_motion, self._best
        self._saw_motion = False
        self._best = None
        return saw_motion, best


def load_labels(path):
    """COCO labelmap: one class name per line, index 0 is a "???"/background
    placeholder - see the +1 offset in classify_frame()."""
    if not os.path.exists(path):
        raise RuntimeError(
            f"Classification label file not found at '{path}'. See README for how "
            f"to obtain the standard COCO SSD MobileNet model + labels."
        )
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def _resolve_interpreter_class():
    """Three-tier fallback, each one only reached for if the previous isn't
    installed:

    1. `tflite_runtime` - small, but has no published wheel at all for newer
       Python versions (e.g. Debian trixie's Python 3.13; Google stopped
       publishing new builds for it years ago, so this doesn't resolve
       itself over time).
    2. `ai_edge_litert` - its official, actively-maintained successor
       (same Interpreter API, current wheels). Google's own recommended
       replacement for both of the above.
    3. `tensorflow.lite.Interpreter` - only reached for if neither
       lightweight option is installed. Much heavier, and TF itself now
       flags this specific API as deprecated/scheduled for removal in favor
       of `ai_edge_litert` - but it still works, so it's kept as a last
       resort for setups that already depend on full `tensorflow` anyway.
       Reaching into the raw internal `tensorflow.lite` submodule directly
       via `from tensorflow.lite import Interpreter` bypasses TF's lazy
       public-API aliasing and raises ImportError on some TF builds even
       though tf.lite.Interpreter itself works fine - go through the public
       alias instead.
    """
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError:
        pass
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    raise RuntimeError(
        "No TFLite runtime installed - none of tflite-runtime, ai-edge-litert, "
        "or tensorflow could be imported. Install one of them (see README's "
        "'Installing the runtime'): pip install tflite-runtime || pip install "
        "ai-edge-litert || pip install tensorflow - note that on a very new "
        f"Python version (this is {py_version}) none of the three may have a "
        "published wheel yet; if so, use an older Python (3.11-3.13) for the "
        "venv instead."
    )


def load_classifier(model_path):
    """Loads a TFLite SSD model. Each camera that enables classification
    gets its own Interpreter instance (not shared across threads - TFLite
    Interpreters aren't safe for concurrent invoke() calls)."""
    if not os.path.exists(model_path):
        raise RuntimeError(
            f"Classification model not found at '{model_path}'. See README for how "
            f"to obtain the standard COCO SSD MobileNet TFLite model."
        )
    Interpreter = _resolve_interpreter_class()
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def best_target_detection(interpreter, labels, frame_bgr, target_classes):
    """Runs a TFLite SSD (with built-in TFLite_Detection_PostProcess) model
    on a BGR image. Returns the highest-scoring detection among
    target_classes as (label, score, box) regardless of confidence, or None
    if the model didn't propose any of target_classes at all. box is
    (x, y, w, h) in frame_bgr's own pixel coordinates - see
    detection_overlaps_motion() for why callers need it. classify_frame()
    is the production entry point (it applies the real confidence
    threshold) - this is exposed separately so a tuning tool can show *how
    close* a below-threshold guess was, e.g. to help dial in
    classification_confidence."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    _, in_h, in_w, _ = input_details[0]["shape"]
    frame_h, frame_w = frame_bgr.shape[:2]

    resized = cv2.resize(frame_bgr, (in_w, in_h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    input_data = rgb[None, ...]

    if input_details[0]["dtype"] == np.float32:
        input_data = input_data.astype(np.float32) / 255.0
    else:
        input_data = input_data.astype(input_details[0]["dtype"])

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    boxes = interpreter.get_tensor(output_details[0]["index"])[0]
    classes = interpreter.get_tensor(output_details[1]["index"])[0]
    scores = interpreter.get_tensor(output_details[2]["index"])[0]

    best = None
    for box, class_id, score in zip(boxes, classes, scores):
        label_index = int(class_id) + 1  # standard TFLite SSD label offset
        if not (0 <= label_index < len(labels)):
            continue
        label = labels[label_index]
        if label not in target_classes:
            continue
        if best is None or score > best[1]:
            ymin, xmin, ymax, xmax = box  # TFLite_Detection_PostProcess order, normalized [0,1]
            pixel_box = (
                int(xmin * frame_w),
                int(ymin * frame_h),
                int((xmax - xmin) * frame_w),
                int((ymax - ymin) * frame_h),
            )
            best = (label, float(score), pixel_box)
    return best


def classify_frame(interpreter, labels, frame_bgr, target_classes, confidence_threshold):
    """Returns the highest-confidence detection among target_classes as
    (label, score, box), or None if nothing qualifies (score < confidence_threshold)."""
    best = best_target_detection(interpreter, labels, frame_bgr, target_classes)
    if best is not None and best[1] >= confidence_threshold:
        return best
    return None
