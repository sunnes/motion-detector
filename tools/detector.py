#!/usr/bin/env python3
"""Offline tuning/testing tool: runs the exact same motion + classification
pipeline app.py uses on live RTSP streams, but against a local video file,
printing each triggered event to the console instead of posting a Synology
webhook. Use it to dial in detection parameters - or try a new TFLite model
- against a recorded clip without touching a live camera or .env's webhook
config.

Examples:
  python3 tools/detector.py clip.mp4
  python3 tools/detector.py clip.mp4 --camera front-door
  python3 tools/detector.py clip.mp4 --min-contour-area 1200 --erode-iterations 2
  python3 tools/detector.py clip.mp4 --classify --model models/ssd_mobilenet.tflite
  python3 tools/detector.py clip.mp4 --display
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from detection import (
    ClassificationDebouncer,
    best_target_detection,
    build_background_subtractor,
    build_default_detection,
    build_trajectory_tracker,
    classify_frame,
    crop_to_contour,
    detect_motion,
    detection_overlaps_motion,
    load_classifier,
    load_dotenv,
    load_labels,
)


def format_duration(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class StreakDiagnostics:
    """Tracks display-only extras alongside ClassificationDebouncer's own
    (label, score) tracking: which frame's contour area produced the
    winning result, and - when nothing in the streak ever clears
    confidence - the best below-threshold guess to show as a "closest
    miss". Kept separate from ClassificationDebouncer since these are
    tuning-tool display concerns, not something app.py's production path
    needs."""

    def __init__(self):
        self._best_result = None
        self._best_result_area = None
        self._best_guess = None
        self._best_guess_area = None
        self.last_area = None  # last observed frame's area, for the rare "motion but no guess at all" fallback

    def observe(self, result, guess, area):
        self.last_area = area
        if result is not None and (self._best_result is None or result[1] > self._best_result[1]):
            self._best_result, self._best_result_area = result, area
        if guess is not None and (self._best_guess is None or guess[1] > self._best_guess[1]):
            self._best_guess, self._best_guess_area = guess, area

    def resolve(self, fired_result):
        """Call once a fire decision is made (fired_result is
        ClassificationDebouncer's returned best, or None). Returns
        (area, guess) to report, and resets for the next streak."""
        if fired_result is not None:
            area, guess = self._best_result_area, None
        else:
            area, guess = (self._best_guess_area or self.last_area), self._best_guess
        self._best_result = self._best_result_area = self._best_guess = self._best_guess_area = None
        return area, guess


def load_camera_detection(cameras_config_path, camera_name, defaults):
    """Seeds a detection dict from a named camera's "detection" block in
    cameras.json, same merge as app.py's load_cameras() - but skips the
    webhook token/rtsp_url checks, since this tool never sends webhooks or
    touches a live stream."""
    if not os.path.exists(cameras_config_path):
        raise SystemExit(f"Camera config not found at '{cameras_config_path}'")
    with open(cameras_config_path) as f:
        data = json.load(f)
    for entry in data.get("cameras", []):
        if entry.get("name") == camera_name:
            return {**defaults, **entry.get("detection", {})}
    raise SystemExit(f"No camera named '{camera_name}' in {cameras_config_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="Path to a video file (.mp4, etc.) to run detection against")
    p.add_argument(
        "--camera",
        help="Seed detection settings from this camera's block in cameras.json, "
        "before applying any of the override flags below",
    )
    p.add_argument("--cameras-config", default=os.environ.get("CAMERAS_CONFIG_PATH", "cameras.json"))

    p.add_argument("--min-contour-area", type=int)
    p.add_argument("--cooldown-seconds", type=float)
    p.add_argument("--mog2-history", type=int)
    p.add_argument("--mog2-var-threshold", type=int)
    p.add_argument("--mog2-shadow-threshold", type=float)
    p.add_argument("--downscale-width", type=int)
    p.add_argument("--blur-kernel-size", type=int)
    p.add_argument("--frame-skip", type=int)
    p.add_argument("--erode-iterations", type=int)

    trajectory_group = p.add_mutually_exclusive_group()
    trajectory_group.add_argument(
        "--trajectory", dest="trajectory_enabled", action="store_true", default=None,
        help="Require a motion contour to show real, directed movement across frames before it "
        "counts - filters in-place jitter (e.g. a spider thread trembling near the lens)",
    )
    trajectory_group.add_argument("--no-trajectory", dest="trajectory_enabled", action="store_false", default=None)
    p.add_argument("--trajectory-min-seconds", type=float)
    p.add_argument("--trajectory-min-displacement", type=float)
    p.add_argument("--trajectory-min-persistence", type=float)
    p.add_argument("--trajectory-max-gap-seconds", type=float)
    p.add_argument("--trajectory-confirm-frames", type=int)

    motion_group = p.add_mutually_exclusive_group()
    motion_group.add_argument("--motion", dest="motion_enabled", action="store_true", default=None)
    motion_group.add_argument("--no-motion", dest="motion_enabled", action="store_false", default=None)

    classify_group = p.add_mutually_exclusive_group()
    classify_group.add_argument("--classify", dest="classification_enabled", action="store_true", default=None)
    classify_group.add_argument("--no-classify", dest="classification_enabled", action="store_false", default=None)

    p.add_argument("--classification-confidence", type=float)
    p.add_argument("--model", default=os.environ.get("DETECTION_MODEL_PATH", "models/ssd_mobilenet.tflite"))
    p.add_argument("--labels", default=os.environ.get("DETECTION_LABELS_PATH", "models/coco_labels.txt"))
    p.add_argument("--classes", default=os.environ.get("DETECTION_CLASSES", "person,car,cat,dog"))

    p.add_argument("--loop", action="store_true", help="Loop the video when it ends, instead of stopping")
    p.add_argument(
        "--display", action="store_true", help="Show a window with the frame and the detected motion contour"
    )
    return p.parse_args()


def main():
    load_dotenv()
    args = parse_args()

    if not os.path.exists(args.video):
        raise SystemExit(f"Video file not found: {args.video}")

    defaults = build_default_detection()
    detection = (
        load_camera_detection(args.cameras_config, args.camera, defaults) if args.camera else dict(defaults)
    )

    overrides = {
        "min_contour_area": args.min_contour_area,
        "cooldown_seconds": args.cooldown_seconds,
        "mog2_history": args.mog2_history,
        "mog2_var_threshold": args.mog2_var_threshold,
        "mog2_shadow_threshold": args.mog2_shadow_threshold,
        "downscale_width": args.downscale_width,
        "blur_kernel_size": args.blur_kernel_size,
        "frame_skip": args.frame_skip,
        "erode_iterations": args.erode_iterations,
        "trajectory_enabled": args.trajectory_enabled,
        "trajectory_min_seconds": args.trajectory_min_seconds,
        "trajectory_min_displacement": args.trajectory_min_displacement,
        "trajectory_min_persistence": args.trajectory_min_persistence,
        "trajectory_max_gap_seconds": args.trajectory_max_gap_seconds,
        "trajectory_confirm_frames": args.trajectory_confirm_frames,
        "motion_enabled": args.motion_enabled,
        "classification_enabled": args.classification_enabled,
        "classification_confidence": args.classification_confidence,
    }
    detection.update({k: v for k, v in overrides.items() if v is not None})

    if detection["blur_kernel_size"] % 2 == 0:
        raise SystemExit(f"--blur-kernel-size must be odd, got {detection['blur_kernel_size']}")
    if detection["frame_skip"] < 1:
        raise SystemExit(f"--frame-skip must be >= 1, got {detection['frame_skip']}")
    if not detection["motion_enabled"] and not detection["classification_enabled"]:
        raise SystemExit("At least one of --motion or --classify must be enabled")

    target_classes = {c.strip() for c in args.classes.split(",") if c.strip()}

    print(f"[CONFIG] {detection}")

    back_sub = build_background_subtractor(detection) if detection["motion_enabled"] else None
    trajectory_tracker = (
        build_trajectory_tracker(detection)
        if detection["motion_enabled"] and detection["trajectory_enabled"]
        else None
    )

    classifier = labels = None
    if detection["classification_enabled"]:
        print(
            f"[MODEL] model={args.model} labels={args.labels} "
            f"classes={sorted(target_classes)} confidence>={detection['classification_confidence']}"
        )
        labels = load_labels(args.labels)
        classifier = load_classifier(args.model)
        print(f"[MODEL] Loaded classifier from {args.model} ({len(labels)} labels)")
    else:
        print("[MODEL] classification disabled (motion-only)")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = (total_frames / video_fps) if video_fps else 0
    print(
        f"[VIDEO] {args.video} ({video_width}x{video_height} @ {video_fps:.2f}fps, "
        f"{total_frames} frames, duration={format_duration(video_duration)})"
    )

    frame_counter = 0
    event_count = 0
    label_counts = Counter()
    contour_areas = []
    raw_motion_frames = 0
    confirmed_motion_frames = 0
    suppressed_motion_frames = 0
    start_time = time.perf_counter()
    # Negative seed guarantees the very first candidate frame can trigger,
    # same effect as app.py's last_trigger_time=0 vs. a real (huge) epoch
    # "now". Uses the video's own timeline, not wall-clock time, since
    # frames here are processed far faster (or slower) than real playback.
    last_trigger_video_time = -detection["cooldown_seconds"] - 1

    # Only the motion+classification combo needs debouncing - see
    # ClassificationDebouncer for why: without it, a fast-moving object's
    # very first (often poor, partial) triggering frame locks in a
    # cooldown-length blackout, so every later - and likely much better -
    # frame of its transit through the scene never gets classified at all.
    debouncer = ClassificationDebouncer() if (detection["motion_enabled"] and detection["classification_enabled"]) else None
    diagnostics = StreakDiagnostics() if debouncer is not None else None
    streak_start_time = None  # when the current motion streak began (for checkpoint), not last_trigger_video_time

    def classify(frame_bgr):
        """Returns (result, guess) - result is classify_frame()'s output;
        guess is best_target_detection()'s below-threshold fallback,
        computed only once result comes back None (not on exception - a
        crop that broke classify_frame() would likely break this too)."""
        try:
            result = classify_frame(
                classifier, labels, frame_bgr, target_classes, detection["classification_confidence"]
            )
        except Exception as e:
            print(f"[ERROR] Classification failed: {e}")
            return None, None
        if result is not None:
            return result, None
        return None, best_target_detection(classifier, labels, frame_bgr, target_classes)

    def emit(label, score, area, guess):
        nonlocal event_count
        event_count += 1
        if area is not None:
            contour_areas.append(area)
        label_counts[label if label is not None else "unclassified"] += 1
        timestamp = time.strftime("%H:%M:%S", time.gmtime(video_time))
        if label is not None:
            print(f"[{timestamp}] EVENT #{event_count}: {label} (confidence={score:.0%}, contour_area={area})")
        elif guess is not None:
            guess_label, guess_score, _guess_box = guess
            print(
                f"[{timestamp}] EVENT #{event_count}: motion (unclassified, contour_area={area}, "
                f"closest guess: {guess_label} @ {guess_score:.0%}, below confidence>={detection['classification_confidence']:.0%})"
            )
        else:
            print(f"[{timestamp}] EVENT #{event_count}: motion (unclassified, contour_area={area})")

    while True:
        ret, frame = cap.read()
        if not ret:
            if args.loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        frame_counter += 1
        if detection["frame_skip"] > 1 and frame_counter % detection["frame_skip"] != 0:
            continue

        video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        contour = None
        area = None

        if detection["motion_enabled"]:
            resized_frame, contour, area = detect_motion(frame, detection, back_sub)
            raw_motion = contour is not None
            if trajectory_tracker is not None:
                has_motion = trajectory_tracker.update(contour, video_time)
                if raw_motion:
                    raw_motion_frames += 1
                    if has_motion:
                        confirmed_motion_frames += 1
                    else:
                        suppressed_motion_frames += 1
            else:
                has_motion = raw_motion
        else:
            # No motion gate: every processed frame is a classification
            # candidate (frame_skip already controls how many reach here).
            height, width = frame.shape[:2]
            target_height = int(height * (detection["downscale_width"] / width))
            resized_frame = cv2.resize(frame, (detection["downscale_width"], target_height))
            has_motion = None  # continuous mode has no motion gate to check

        if args.display:
            display_frame = resized_frame.copy()
            for rx, ry, rw, rh in detection["ignore_regions"]:
                cv2.rectangle(display_frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 1)
            if contour is not None:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.imshow("detector", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if debouncer is not None:
            # motion+classify: classify every motion frame, ignoring
            # cooldown, so a fast-moving object is judged on the best frame
            # seen across its whole pass rather than whichever frame first
            # happened to cross min_contour_area (or first merely cleared
            # classification_confidence). cooldown_seconds still rate-limits
            # how often we actually emit an event, below.
            if has_motion:
                # streak_start_time (not last_trigger_video_time, which
                # starts pre-expired so the very first-ever event isn't
                # delayed) anchors the checkpoint - so a brand new streak
                # always gets a full cooldown_seconds to accumulate before
                # being forced to flush, rather than checkpointing on its
                # very first frame.
                if streak_start_time is None:
                    streak_start_time = video_time
                checkpoint = (video_time - streak_start_time) > detection["cooldown_seconds"]
                crop, crop_offset = crop_to_contour(resized_frame, contour)
                if crop.size == 0:
                    crop, crop_offset = resized_frame, (0, 0)
                result, guess = classify(crop)
                if result is not None and not detection_overlaps_motion(result[2], crop_offset, contour):
                    # Target class found, but its detection box doesn't
                    # actually overlap the real motion contour - e.g. a
                    # parked car sitting next to whatever's genuinely
                    # moving, caught by the crop's 30% padding. Don't
                    # credit it as "moving" for something it isn't.
                    result = None
                diagnostics.observe(result, guess, area)
                should_fire, fired_result = debouncer.observe(result, checkpoint)
                if should_fire:
                    streak_start_time = video_time  # restart the window for the still-ongoing streak
            else:
                should_fire, fired_result = debouncer.idle()
                streak_start_time = None

            if not should_fire:
                continue
            if video_time - last_trigger_video_time <= detection["cooldown_seconds"]:
                continue

            fire_area, fire_guess = diagnostics.resolve(fired_result)

            if fired_result is not None:
                # Every fired_result reaching here already passed
                # detection_overlaps_motion() above, so it's genuinely the
                # thing that moved - not just something nearby that
                # happened to be in the padded crop.
                emit(f"Moving {fired_result[0]}", fired_result[1], fire_area, None)
            else:
                emit(None, None, fire_area, fire_guess)
            last_trigger_video_time = video_time
            continue

        # motion-only or continuous classification: neither needs
        # debouncing (motion-only never classifies; continuous mode has no
        # motion gate, so there's no "streak" to wait out).
        motion_triggered = has_motion if detection["motion_enabled"] else True
        if not motion_triggered:
            continue
        if video_time - last_trigger_video_time <= detection["cooldown_seconds"]:
            continue

        label = score = None
        if detection["classification_enabled"]:
            # Continuous mode only (motion+classify took the debouncer
            # branch above).
            if resized_frame.size > 0:
                result, _guess = classify(resized_frame)
                if result is not None:
                    # No motion gate in this mode - nothing to compare a
                    # detection box against, so "moving" isn't a
                    # meaningful distinction here.
                    label, score, _box = result
            if label is None:
                # Continuous mode, nothing recognized - nothing worth logging.
                continue

        emit(label, score, area, None)
        last_trigger_video_time = video_time

    if debouncer is not None and streak_start_time is not None:
        # The clip ended mid-streak - motion was still ongoing on the very
        # last processed frame, so neither of debouncer's own flush
        # conditions (the streak ending, or a cooldown_seconds checkpoint)
        # necessarily got a chance to fire before running out of frames. A
        # live RTSP stream never has this problem (it doesn't just end -
        # the object eventually leaves frame or the checkpoint arrives), but
        # a short recorded clip trimmed while its subject is still visible
        # otherwise reports zero events despite real, classified motion
        # having been present the whole time it was recorded.
        should_fire, fired_result = debouncer.idle()
        if should_fire and video_time - last_trigger_video_time > detection["cooldown_seconds"]:
            fire_area, fire_guess = diagnostics.resolve(fired_result)
            if fired_result is not None:
                emit(f"Moving {fired_result[0]}", fired_result[1], fire_area, None)
            else:
                emit(None, None, fire_area, fire_guess)

    cap.release()
    if args.display:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    speed = f"{video_duration / elapsed:.1f}x realtime" if elapsed > 0 else "n/a"
    print("[DONE]")
    print(f"  frames processed: {frame_counter} / {total_frames or '?'} (video duration {format_duration(video_duration)})")
    print(f"  processing time: {elapsed:.1f}s ({speed})")
    print(f"  events triggered: {event_count}")
    for label, count in label_counts.most_common():
        print(f"    {label}: {count}")
    if trajectory_tracker is not None:
        print(
            f"  trajectory filter: {raw_motion_frames} raw motion frame(s), "
            f"{confirmed_motion_frames} confirmed as real movement, "
            f"{suppressed_motion_frames} suppressed as in-place jitter"
        )
    if contour_areas:
        print(
            f"  contour area at trigger: min={min(contour_areas):.0f} "
            f"max={max(contour_areas):.0f} avg={sum(contour_areas) / len(contour_areas):.0f}"
        )


if __name__ == "__main__":
    main()
