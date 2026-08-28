#!/usr/bin/env python3
import json
import logging
import os
import queue
import re
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
import cv2
import requests

from detection import (
    ClassificationDebouncer,
    build_background_subtractor,
    build_default_detection,
    build_trajectory_tracker,
    classify_frame,
    crop_to_contour,
    detect_motion,
    detection_overlaps_motion,
    env_bool,
    load_classifier,
    load_dotenv,
    load_labels,
)

load_dotenv()

# Force FFmpeg backend in OpenCV to connect to MediaMTX via TCP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# Silence libavcodec's own stderr logging, e.g. HEVC "Could not find ref
# with POC", "First slice in a frame missing" - decode noise from dropped
# or out-of-order RTSP packets. These come straight from the FFmpeg C
# library, not from this script, and don't affect detection. Set
# OPENCV_FFMPEG_LOGLEVEL yourself (AV_LOG_* values, e.g. 32=INFO) in .env
# or your shell to see them again while debugging a stream.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")  # AV_LOG_FATAL only

# The .deb package writes a VERSION file next to app.py at build time (see
# packaging/build-deb.sh) so the running app can report the version it was
# packaged as. A manual/from-source checkout has no such file - "dev" makes
# that visible in the logs rather than reporting a stale or made-up number.
def _read_app_version():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION")
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return "dev"


APP_VERSION = _read_app_version()

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
LOG_FILE = os.environ.get("LOG_FILE", "/var/log/motion-detector.log").strip()
# Per-detection-event logging (webhook triggers, delivery confirmations,
# classifier load, RTSP reconnect chatter, queue backlog warnings) - off by
# default so LOG_FILE only accumulates service start/stop and real errors,
# regardless of LOG_LEVEL. Only affects the log FILE - the console handler
# (interactive/tty runs) always shows everything, unaffected by this, since
# that's the normal way to watch live detection activity while debugging.
LOG_EVENTS = env_bool("LOG_EVENTS", False)

logger = logging.getLogger("motion-detector")


class _EventFilter(logging.Filter):
    """Attached only to the file handler - see LOG_EVENTS above."""

    def filter(self, record):
        return LOG_EVENTS or not getattr(record, "event", False)


def log_event(level, message):
    """Wraps a log call that should be suppressed from LOG_FILE unless
    LOG_EVENTS is enabled - see LOG_EVENTS/_EventFilter above."""
    logger.log(level, message, extra={"event": True})


def setup_logging():
    """Console output only when running interactively (a tty) - same
    "don't clutter systemd's journal" logic queue_status_reporter already
    uses below. In service mode (no tty), logging only happens if LOG_FILE
    is set; leaving it blank means no logging at all in that mode, rather
    than silently falling back to stdout/journald."""
    level = getattr(logging, LOG_LEVEL, None)
    if not isinstance(level, int):
        raise RuntimeError(
            f"Invalid LOG_LEVEL '{LOG_LEVEL}' - use DEBUG, INFO, WARNING, ERROR, or CRITICAL"
        )
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")

    if sys.stdout.isatty():
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if LOG_FILE:
        try:
            file_handler = RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=3)
        except OSError as e:
            raise RuntimeError(f"Cannot open LOG_FILE '{LOG_FILE}': {e}") from e
        file_handler.setFormatter(formatter)
        file_handler.addFilter(_EventFilter())
        logger.addHandler(file_handler)

    if not logger.handlers:
        logger.addHandler(logging.NullHandler())


try:
    setup_logging()
except RuntimeError as e:
    # Nothing has configured a logger yet at this point (that's the failure)
    # - stderr is the only place this can go.
    print(f"[FATAL] {e}", file=sys.stderr)
    sys.exit(1)


def fatal(message):
    """A startup config error must never be silent - logger.error() alone
    isn't enough here, since in service mode with no LOG_FILE configured
    the logger has no handler at all (by design, for ordinary runtime
    logging) and would swallow it completely, leaving a service that just
    exits with no clue why. Always printing to stderr as well means
    systemd's journal (which captures a unit's stdout/stderr regardless of
    our own logging config) still shows the reason."""
    print(f"[FATAL] {message}", file=sys.stderr)
    logger.error(message)
    sys.exit(1)


def require_env(name):
    """Fatal, actionable error for a required config value - same idea as
    load_cameras()'s validation below, instead of a raw KeyError with no
    guidance pointing at .env.example."""
    value = os.environ.get(name)
    if value:
        return value
    if os.path.exists(".env"):
        raise RuntimeError(f"Missing required environment variable '{name}' - add it to .env (see .env.example).")
    raise RuntimeError(
        f"Missing required environment variable '{name}' - no .env file found in the "
        f"current directory. Copy .env.example to .env, fill it in, and run from that directory."
    )


try:
    # Synology Surveillance Station webhook endpoint (DSM's generic API
    # gateway). See:
    # https://kb.synology.com/en-global/Surveillance/tutorial/external_event_from_third_party_systems_via_webhooks
    # Params must go in the form-urlencoded POST body - entry.cgi returns
    # error 101 (invalid parameter) if they're only on the query string.
    SYNOLOGY_WEBHOOK_URL = require_env("SYNOLOGY_WEBHOOK_URL")
    WEBHOOK_RETRY_DELAY_SECONDS = int(os.environ.get("WEBHOOK_RETRY_DELAY_SECONDS", 10))
    # Detection lags behind the real-world moment more on a slower host
    # (frame decode + the full motion/classification pipeline all take
    # longer), so the webhook "time" field can end up noticeably after the
    # event actually happened. This shifts it earlier to compensate -
    # negative by default since detection is inherently late, never early.
    WEBHOOK_TIME_SHIFT_SECONDS = int(os.environ.get("WEBHOOK_TIME_SHIFT_SECONDS", 0))
    CAMERAS_CONFIG_PATH = os.environ.get("CAMERAS_CONFIG_PATH", "cameras.json")

    # TFLite object classification (person/car/cat/dog), gated behind each
    # camera's own "classification_enabled" - these are only read/required if
    # at least one camera actually turns it on.
    DETECTION_MODEL_PATH = os.environ.get("DETECTION_MODEL_PATH", "models/ssd_mobilenet.tflite")
    DETECTION_LABELS_PATH = os.environ.get("DETECTION_LABELS_PATH", "models/coco_labels.txt")
    DETECTION_TARGET_CLASSES = {
        c.strip() for c in os.environ.get("DETECTION_CLASSES", "person,car,cat,dog").split(",") if c.strip()
    }
except (RuntimeError, ValueError) as e:
    fatal(f"Startup failed: {e}")


try:
    # Fallback detection settings, used for any camera that doesn't
    # override a given key in its own "detection" block in cameras.json.
    DEFAULT_DETECTION = build_default_detection()
except ValueError as e:
    fatal(f"Startup failed: invalid DEFAULT_* value in .env - {e}")


def token_env_var(name):
    """Derive the .env variable name holding a camera's webhook token from
    its name, e.g. 'cam1' -> 'CAM1_WEBHOOK_TOKEN', 'front-door' ->
    'FRONT_DOOR_WEBHOOK_TOKEN'."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()
    return f"{slug}_WEBHOOK_TOKEN"


def load_cameras(config_path, defaults):
    """Load camera definitions (name, rtsp_url, and optional per-camera
    detection overrides) from a JSON config file. Webhook tokens are never
    read from this file - they come from .env, keyed by token_env_var(name),
    so cameras.json holds no secrets and doesn't need to be git-ignored."""
    if not os.path.exists(config_path):
        raise RuntimeError(
            f"Camera config not found at '{config_path}'. Copy cameras.example.json "
            f"to {config_path} and fill in your cameras."
        )

    with open(config_path) as f:
        data = json.load(f)

    cameras = []
    for entry in data.get("cameras", []):
        for field in ("name", "rtsp_url"):
            if not entry.get(field):
                raise RuntimeError(f"Camera entry {entry} is missing required field '{field}'")

        token_var = token_env_var(entry["name"])
        token = os.environ.get(token_var)
        if not token:
            raise RuntimeError(
                f"Camera '{entry['name']}': missing webhook token. Set {token_var} in .env"
            )

        detection = {**defaults, **entry.get("detection", {})}
        if detection["blur_kernel_size"] % 2 == 0:
            raise RuntimeError(
                f"Camera '{entry['name']}': blur_kernel_size must be odd, "
                f"got {detection['blur_kernel_size']}"
            )
        if detection["frame_skip"] < 1:
            raise RuntimeError(
                f"Camera '{entry['name']}': frame_skip must be >= 1, "
                f"got {detection['frame_skip']}"
            )
        if detection["erode_iterations"] < 0:
            raise RuntimeError(
                f"Camera '{entry['name']}': erode_iterations must be >= 0, "
                f"got {detection['erode_iterations']}"
            )
        if not detection["motion_enabled"] and not detection["classification_enabled"]:
            log_event(
                logging.INFO,
                f"[{entry['name']}] motion_enabled and classification_enabled are both "
                f"false - this camera will be skipped entirely.",
            )
        if not (0 < detection["classification_confidence"] <= 1):
            raise RuntimeError(
                f"Camera '{entry['name']}': classification_confidence must be in (0, 1], "
                f"got {detection['classification_confidence']}"
            )
        if not (0 < detection["mog2_shadow_threshold"] < 1):
            raise RuntimeError(
                f"Camera '{entry['name']}': mog2_shadow_threshold must be in (0, 1), "
                f"got {detection['mog2_shadow_threshold']}"
            )
        if detection["trajectory_min_seconds"] < 0:
            raise RuntimeError(
                f"Camera '{entry['name']}': trajectory_min_seconds must be >= 0, "
                f"got {detection['trajectory_min_seconds']}"
            )
        if detection["trajectory_max_gap_seconds"] <= 0:
            raise RuntimeError(
                f"Camera '{entry['name']}': trajectory_max_gap_seconds must be > 0, "
                f"got {detection['trajectory_max_gap_seconds']}"
            )
        if not (0 < detection["trajectory_min_persistence"] <= 1):
            raise RuntimeError(
                f"Camera '{entry['name']}': trajectory_min_persistence must be in (0, 1], "
                f"got {detection['trajectory_min_persistence']}"
            )
        for region in detection["ignore_regions"]:
            if len(region) != 4 or any(not isinstance(v, int) for v in region) or region[2] <= 0 or region[3] <= 0:
                raise RuntimeError(
                    f"Camera '{entry['name']}': each ignore_regions entry must be "
                    f"[x, y, w, h] integers with w, h > 0, got {region}"
                )

        cameras.append({
            "name": entry["name"],
            "rtsp_url": entry["rtsp_url"],
            "token": token,
            "detection": detection,
        })

    if not cameras:
        raise RuntimeError(f"No cameras defined in '{config_path}'")

    return cameras


try:
    CAMERAS = load_cameras(CAMERAS_CONFIG_PATH, DEFAULT_DETECTION)
except (RuntimeError, ValueError, json.JSONDecodeError) as e:
    fatal(f"Startup failed: {e}")


# A stuck event's failure is re-logged at most this often while it keeps
# failing the same way (see webhook_worker) - e.g. Surveillance Station
# restarting nginx to reload certs, or being stopped/restarted outright,
# can return the same HTML error page for minutes at WEBHOOK_RETRY_DELAY_SECONDS
# cadence; without this a multi-minute outage turns into a dozen-plus
# near-identical log lines.
WEBHOOK_FAILURE_LOG_INTERVAL_SECONDS = 60

# Synology's own error pages (e.g. a 502 from nginx while Surveillance
# Station is stopped/restarting) are full HTML documents, sometimes with
# embedded base64 images - not the small JSON error body a healthy DSM
# returns. Logging one of those in full is both useless (the interesting
# part is the status code/first line) and, at retry cadence, a genuine log
# spam source - truncate any response body before it's ever logged.
RESPONSE_LOG_LIMIT = 300


def truncate_response(text):
    text = text.strip()
    if len(text) <= RESPONSE_LOG_LIMIT:
        return text
    return f"{text[:RESPONSE_LOG_LIMIT]}... [truncated, {len(text)} chars total]"


def webhook_worker(event_queue, pending_events, pending_lock, shutdown_event):
    """Sends queued webhook events one at a time, retrying a stuck event
    forever (with a fixed delay) instead of dropping it or blocking newer
    events from queuing up behind it. Checks shutdown_event throughout so a
    Ctrl+C/SIGTERM doesn't have to wait out a retry delay - an event still
    being retried when shutdown happens is abandoned (undelivered), same as
    it would be lost on a hard kill or power loss; nothing here persists
    across restarts."""
    while not shutdown_event.is_set():
        try:
            payload, camera_name, _enqueued_at = event_queue.get(timeout=1)
        except queue.Empty:
            continue
        # Reset per event: a fresh event always logs its first failure
        # immediately: only a *repeat* of the same failure on the same
        # still-stuck event gets throttled below.
        last_failure_summary = None
        last_failure_logged_at = 0
        while not shutdown_event.is_set():
            try:
                response = requests.post(
                    SYNOLOGY_WEBHOOK_URL,
                    data=payload,
                    timeout=5
                )
                if response.status_code == 200 and response.json().get("success"):
                    log_event(logging.INFO, f"[{camera_name}] Synology response: {truncate_response(response.text)}")
                    break
                failure_summary = f"HTTP {response.status_code}"
                failure_detail = f"Body: {truncate_response(response.text)}"
            except (requests.exceptions.RequestException, ValueError) as e:
                # Network/remote-service failures (timeout, connection
                # refused, DNS failure, SSL error, or a non-JSON response
                # body from response.json()) are routine and expected over
                # a network - str(e) already says what happened clearly, so
                # skip exc_info here to avoid dumping a multi-line traceback
                # into the log for something that isn't a bug in this code.
                failure_summary = f"error: {e}"
                failure_detail = None
            except Exception as e:
                # Anything else is unexpected - a real traceback earns its
                # keep here, every time, rather than being subject to the
                # same-failure throttling below - this is meant to be rare,
                # not a sustained-outage condition.
                logger.error(
                    f"[{camera_name}] Unexpected error sending webhook: {e}. "
                    f"Retrying in {WEBHOOK_RETRY_DELAY_SECONDS}s...",
                    exc_info=True,
                )
                shutdown_event.wait(WEBHOOK_RETRY_DELAY_SECONDS)
                continue

            now = time.time()
            if failure_summary != last_failure_summary or (
                now - last_failure_logged_at >= WEBHOOK_FAILURE_LOG_INTERVAL_SECONDS
            ):
                detail = f", {failure_detail}" if failure_detail else ""
                logger.error(
                    f"[{camera_name}] Synology request failed ({failure_summary}){detail}. "
                    f"Retrying in {WEBHOOK_RETRY_DELAY_SECONDS}s..."
                )
                last_failure_summary = failure_summary
                last_failure_logged_at = now
            shutdown_event.wait(WEBHOOK_RETRY_DELAY_SECONDS)
        with pending_lock:
            pending_events.pop(0)
        event_queue.task_done()
    logger.info("Webhook worker stopped.")


def queue_status_reporter(pending_events, pending_lock, shutdown_event, check_interval=60, heartbeat_interval=300):
    """Console-only diagnostic (see note at startup): warns when more than
    one queued webhook event has been waiting over a minute, and prints a
    full queue status line every heartbeat_interval - but only when there's
    an actual backlog (depth >= 2); an empty/near-empty queue is the normal
    steady state and isn't worth a recurring log line."""
    elapsed_since_heartbeat = 0
    while not shutdown_event.wait(check_interval):
        elapsed_since_heartbeat += check_interval

        now = time.time()
        with pending_lock:
            ages = [now - enqueued_at for enqueued_at in pending_events]

        depth = len(ages)
        delayed = sum(1 for age in ages if age > 60)
        oldest = max(ages) if ages else 0

        if delayed > 1:
            log_event(
                logging.WARNING,
                f"[QUEUE] {delayed} webhook event(s) delayed more than 60s "
                f"(queue depth={depth}, oldest={oldest:.0f}s)",
            )

        if elapsed_since_heartbeat >= heartbeat_interval:
            elapsed_since_heartbeat = 0
            if depth >= 2:
                log_event(logging.DEBUG, f"[QUEUE] status: depth={depth}, oldest_pending={oldest:.0f}s")


def camera_worker(name, rtsp_url, token, detection, event_queue, pending_events, pending_lock, shutdown_event):
    motion_enabled = detection["motion_enabled"]
    classification_enabled = detection["classification_enabled"]
    classification_confidence = detection["classification_confidence"]

    if not motion_enabled and not classification_enabled:
        # Already logged at config-load time; nothing to do for this camera.
        return

    back_sub = build_background_subtractor(detection) if motion_enabled else None
    trajectory_tracker = (
        build_trajectory_tracker(detection) if motion_enabled and detection["trajectory_enabled"] else None
    )

    classifier = None
    labels = None
    if classification_enabled:
        labels = load_labels(DETECTION_LABELS_PATH)
        classifier = load_classifier(DETECTION_MODEL_PATH)
        log_event(logging.INFO, f"[{name}] Loaded classifier from {DETECTION_MODEL_PATH}")

    downscale_width = detection["downscale_width"]
    min_contour_area = detection["min_contour_area"]
    cooldown_seconds = detection["cooldown_seconds"]
    frame_skip = detection["frame_skip"]

    # Only the motion+classification combo needs debouncing - see
    # ClassificationDebouncer. Motion-only never classifies, and continuous
    # classification (no motion gate) has no "streak" to wait out.
    debouncer = ClassificationDebouncer() if (motion_enabled and classification_enabled) else None
    streak_start_time = None  # when the current motion streak began (for checkpoint), not last_trigger_time

    def fire(text1, text2, text3, current_time):
        # Queue the webhook event. Queuing (rather than sending inline) means
        # a slow/retrying delivery for this camera never blocks frame capture
        # or drops another camera's event. Logging all three text fields
        # (not just text1) here means the exact payload sent to Synology is
        # always in the log, regardless of what DSM's UI does with them.
        #
        # "time": DSM validates this against its own event timestamp. Testing
        # showed even a byte-exact YYYY-MM-DDThh:mm:ss string - the same
        # form DSM's own error message lists as valid - still gets rejected
        # with HTTP 200 + {"error":{"code":401,"errors":"Wrong timestamp
        # format..."}}; a plain Unix epoch integer is the unambiguous option
        # DSM's own error also lists, so that's what's actually sent. This
        # lets DSM record *this app's* detection time, which can lag
        # noticeably behind whenever the retry-queued POST actually lands
        # (see queue_status_reporter) if we let DSM's own receipt time stand
        # in for it instead.
        #
        # WEBHOOK_TIME_SHIFT_SECONDS (default 0) is added on top of that:
        # frame decode plus the full motion/classification pipeline both
        # take longer on a slower host, so by the time this code actually
        # runs, the real-world moment the event happened may already be a
        # little in the past - a negative value shifts the sent time
        # earlier to compensate.
        human_time = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(current_time))
        sent_time = int(current_time) + WEBHOOK_TIME_SHIFT_SECONDS
        log_event(
            logging.INFO,
            f"[{name}] Triggered at {human_time} (webhook time={sent_time}): "
            f"text1={text1!r} text2={text2!r} text3={text3!r}. Queuing webhook...",
        )
        payload = {
            "api": "SYNO.SurveillanceStation.Webhook",
            "method": "Incoming",
            "version": 1,
            "token": token,
            "text1": text1,
            "text2": text2,
            "text3": text3,
            "time": sent_time,
        }
        with pending_lock:
            pending_events.append(current_time)
        event_queue.put((payload, name, current_time))

    def safe_classify(frame_bgr):
        # A single bad/corrupt frame shouldn't crash this camera's whole
        # thread - log and treat it as "nothing recognized" instead.
        try:
            return classify_frame(classifier, labels, frame_bgr, DETECTION_TARGET_CLASSES, classification_confidence)
        except Exception as e:
            logger.error(f"[{name}] Classification failed: {e}", exc_info=True)
            return None

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    last_trigger_time = 0
    frame_counter = 0

    mode = "motion+classification" if (motion_enabled and classification_enabled) else \
        "motion-only" if motion_enabled else "continuous classification"
    logger.info(f"[{name}] Starting {mode} detector on {rtsp_url} (detection={detection})")

    while not shutdown_event.is_set():
        if not cap.isOpened():
            log_event(logging.WARNING, f"[{name}] RTSP stream not open. Retrying in 5 seconds...")
            if shutdown_event.wait(5):
                break
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            continue

        frame_counter += 1
        if frame_skip > 1 and frame_counter % frame_skip != 0:
            # Cheaper than read(): postpones/skips decode of frames we're not
            # going to process, instead of decoding them and throwing them away.
            if not cap.grab():
                log_event(logging.WARNING, f"[{name}] RTSP stream disconnected. Retrying in 5 seconds...")
                if shutdown_event.wait(5):
                    break
                cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            continue

        ret, frame = cap.read()
        if not ret:
            log_event(logging.WARNING, f"[{name}] RTSP stream disconnected. Retrying in 5 seconds...")
            if shutdown_event.wait(5):
                break
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            continue

        if motion_enabled:
            resized_frame, largest_contour, largest_area = detect_motion(frame, detection, back_sub)
            raw_motion = largest_contour is not None
            if trajectory_tracker is not None:
                has_motion = trajectory_tracker.update(largest_contour, time.time())
                if raw_motion and not has_motion:
                    log_event(
                        logging.DEBUG,
                        f"[{name}] Motion contour area={largest_area:.0f} suppressed - not yet "
                        f"confirmed as real, directed movement (trajectory filter)",
                    )
            else:
                has_motion = raw_motion
            if has_motion:
                log_event(logging.DEBUG, f"[{name}] Motion contour area={largest_area:.0f} (min={min_contour_area})")
        else:
            # No motion gate: every processed frame is a candidate (frame_skip
            # already controls how many frames reach this point at all).
            # Much more CPU-costly than motion-gated classification - pair
            # with a higher frame_skip.
            height, width = frame.shape[:2]
            target_height = int(height * (downscale_width / width))
            resized_frame = cv2.resize(frame, (downscale_width, target_height))
            has_motion = None  # continuous mode has no motion gate to check

        if debouncer is not None:
            # motion+classification: classify every motion frame, ignoring
            # cooldown, so a fast-moving object is judged on the best frame
            # seen across its whole pass rather than whichever frame first
            # happened to cross min_contour_area (or first merely cleared
            # classification_confidence). cooldown_seconds still rate-limits
            # how often we actually fire, below.
            current_time = time.time()
            if has_motion:
                # streak_start_time (not last_trigger_time, which starts
                # pre-expired so the very first-ever alert isn't delayed)
                # anchors the checkpoint - so a brand new streak always gets
                # a full cooldown_seconds to accumulate before being forced
                # to flush, rather than checkpointing on its very first frame.
                if streak_start_time is None:
                    streak_start_time = current_time
                checkpoint = (current_time - streak_start_time) > cooldown_seconds
                crop, crop_offset = crop_to_contour(resized_frame, largest_contour)
                if crop.size == 0:
                    crop, crop_offset = resized_frame, (0, 0)
                result = safe_classify(crop)
                if result is not None and not detection_overlaps_motion(result[2], crop_offset, largest_contour):
                    # The classifier found a target class in the crop, but
                    # its detection box doesn't actually overlap the real
                    # motion contour - e.g. a parked car sitting next to
                    # whatever's genuinely moving, caught by the crop's 30%
                    # padding. Don't credit it as "moving" for something
                    # it isn't.
                    result = None
                should_fire, fired_result = debouncer.observe(result, checkpoint)
                if should_fire:
                    streak_start_time = current_time  # restart the window for the still-ongoing streak
            else:
                should_fire, fired_result = debouncer.idle()
                streak_start_time = None

            if not should_fire:
                continue
            if (current_time - last_trigger_time) <= cooldown_seconds:
                continue

            if fired_result is not None:
                # Every fired_result reaching here already passed
                # detection_overlaps_motion() above, so it's genuinely the
                # thing that moved - not just something nearby that
                # happened to be in the padded crop.
                label, score, _box = fired_result
                text1 = f"Moving {label.capitalize()} detected ({name})"
                text2 = f"confidence: {score:.0%}"
            else:
                # Real motion throughout the streak, just nothing we
                # recognize - still alert (as before classification
                # existed), labeled as unclassified.
                text1 = f"Motion detected ({name})"
                text2 = "unclassified"
            fire(text1, text2, "motion", current_time)
            last_trigger_time = current_time
            continue

        triggered = has_motion if motion_enabled else True
        if not triggered:
            continue

        current_time = time.time()
        if (current_time - last_trigger_time) <= cooldown_seconds:
            continue

        text1 = f"Motion detected ({name})"
        text2 = ""
        text3 = "motion" if motion_enabled else "continuous"

        if classification_enabled:
            # Continuous mode (motion_enabled is False here - the
            # motion+classification combo took the debouncer branch above).
            result = safe_classify(resized_frame) if resized_frame.size > 0 else None

            if result is not None:
                # No motion gate in this mode - nothing to compare a
                # detection box against, so "moving" isn't a meaningful
                # distinction here the way it is in the motion+
                # classification combo above.
                label, score, _box = result
                text1 = f"{label.capitalize()} detected ({name})"
                text2 = f"confidence: {score:.0%}"
            else:
                # Continuous mode with nothing found: no motion gate to fall
                # back on, so there's nothing worth alerting about.
                continue

        fire(text1, text2, text3, current_time)
        last_trigger_time = current_time

    cap.release()
    logger.info(f"[{name}] Stopped.")


def main():
    logger.info(f"Starting motion-detector v{APP_VERSION}")

    event_queue = queue.Queue()
    pending_events = []
    pending_lock = threading.Lock()
    shutdown_event = threading.Event()

    def handle_shutdown_signal(signum, _frame):
        logger.info(f"Received signal {signal.Signals(signum).name}, shutting down...")
        shutdown_event.set()

    # SIGTERM is what `systemctl stop`/a service restart sends; SIGINT is Ctrl+C.
    # Without this, only the main thread (blocked in join()) ever saw the
    # interrupt - daemon camera threads got OS-killed mid cv2/FFmpeg call
    # instead of releasing their capture, which is what crashed with
    # "terminate called without an active exception" / Aborted.
    signal.signal(signal.SIGINT, handle_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)

    threading.Thread(
        target=webhook_worker, args=(event_queue, pending_events, pending_lock, shutdown_event), daemon=True
    ).start()

    # Queue status/backlog reporting is console-only: it's a manual-run
    # debugging aid, not something we want cluttering the systemd journal in
    # production, so it's skipped when stdout isn't an interactive terminal
    # (i.e. when running as the motion-detector service).
    if sys.stdout.isatty():
        threading.Thread(
            target=queue_status_reporter, args=(pending_events, pending_lock, shutdown_event), daemon=True
        ).start()

    camera_threads = [
        threading.Thread(
            target=camera_worker,
            args=(cam["name"], cam["rtsp_url"], cam["token"], cam["detection"], event_queue, pending_events, pending_lock, shutdown_event),
            daemon=True,
        )
        for cam in CAMERAS
    ]
    for t in camera_threads:
        t.start()

    shutdown_event.wait()
    logger.info("Waiting for camera threads to stop (up to 10s each)...")
    for t in camera_threads:
        t.join(timeout=10)
    logger.info(f"Shutdown complete (motion-detector v{APP_VERSION}).")


if __name__ == "__main__":
    main()
