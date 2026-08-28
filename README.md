# motion-detector

Watches one or more RTSP streams for motion and triggers a Synology
Surveillance Station webhook (`SYNO.SurveillanceStation.Webhook`) per camera
when motion is detected.

## Table of contents

- [This setup's topology](#this-setups-topology)
- [Setup](#setup)
  - [Lowering CPU load](#lowering-cpu-load)
  - [Reducing false triggers (IR-lit spider webs, rain, insects at night)](#reducing-false-triggers-ir-lit-spider-webs-rain-insects-at-night)
  - [Filtering in-place jitter (a thread trembling near the lens)](#filtering-in-place-jitter-a-thread-trembling-near-the-lens)
  - [Ignoring fixed regions (on-screen timestamps, logos)](#ignoring-fixed-regions-on-screen-timestamps-logos)
  - [Object classification (person/car/cat/dog) and per-camera modes](#object-classification-personcarcatdog-and-per-camera-modes)
- [Deploying as a systemd service via .deb](#deploying-as-a-systemd-service-via-deb)
  - [Deploying with deploy.sh](#deploying-with-deploysh)
- [Running in console mode for debugging](#running-in-console-mode-for-debugging)
- [Testing a webhook with curl](#testing-a-webhook-with-curl)

## This setup's topology

Each camera's RTSP stream is consumed by [MediaMTX](https://github.com/bluenviron/mediamtx),
which republishes it as two separate paths: the full-resolution main stream
and a low-resolution substream (e.g. `cam1` and `cam1_low`). `motion-detector`
only ever consumes the **low** substream, pointed at via each camera's
`rtsp_url` in `cameras.json` — decoding is the dominant CPU cost, so
running detection against the low-res feed instead of the main one is the
single biggest lever on resource usage (see "Lowering CPU load" below). The
full-resolution main stream isn't used by this app at all; it's presumably
still consumed elsewhere (e.g. Synology Surveillance Station itself, for
actual recording/live view) directly from MediaMTX.

```mermaid
flowchart LR
    DVR["External DVR / cameras<br/>(RTSP sources)"]
    MTX["MediaMTX<br/>rtsp://127.0.0.1:8554"]
    MD["motion-detector<br/>(this app)"]
    SYNO["Synology<br/>Surveillance Station"]

    DVR -- "RTSP, per camera" --> MTX
    MTX -- "main stream<br/>(full resolution)" --> SYNO
    MTX -- "low substream<br/>(*_low)" --> MD
    MD -- "webhook on detection<br/>(SYNO.SurveillanceStation.Webhook)" --> SYNO
```

So there are two independent RTSP consumers of MediaMTX's output (Surveillance
Station on the main stream, `motion-detector` on the low substream) and one
webhook feeding back the other way — `motion-detector` never talks to the
DVR/cameras directly, and Surveillance Station never talks to
`motion-detector` directly either; MediaMTX and the webhook are the only two
links between them.

Each camera runs its own capture/detection thread. Triggered events are
pushed onto a shared queue and delivered by a single background sender that
retries a failed/unreachable delivery forever (fixed delay) before moving on
to the next queued event — so a NAS blip (e.g. Surveillance Station
restarting nginx to reload certs, or being stopped/restarted outright) never
drops an event, it just delays it, and other cameras' events keep queuing up
behind it instead of being lost.

A failed delivery's response body is logged (truncated to 300 characters) so
a NAS-side error page — Surveillance Station being stopped can mean nginx
serves a full HTML error document, sometimes with embedded images, in place
of DSM's usual small JSON error — never gets dumped into the log wholesale.
The same failure repeating on every retry of a still-stuck event is also
only re-logged at most once a minute rather than every single retry attempt,
so a multi-minute outage produces a handful of log lines instead of one per
`WEBHOOK_RETRY_DELAY_SECONDS`; a failure that actually changes (a different
HTTP status, a different exception) always logs immediately regardless.

When run interactively (`python3 app.py` from a terminal, not as the
systemd service) it also prints queue backlog diagnostics: a `[QUEUE]
WARNING` line whenever more than one event has been waiting over 60
seconds for delivery, and a `[QUEUE] status` line every 5 minutes
regardless. This is gated on `sys.stdout.isatty()` so it doesn't clutter
`journalctl` in production — the underlying retry/queue behavior is
identical either way, this only affects whether these two extra log lines
are printed.

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy the example env file and fill in your values:

   ```bash
   cp .env.example .env
   ```

   `.env` variables:

   | Variable | Description |
   |---|---|
   | `SYNOLOGY_WEBHOOK_URL` | Synology `entry.cgi` base URL, e.g. `https://NAS_IP:PORT/webapi/entry.cgi` — shared by all cameras |
   | `WEBHOOK_RETRY_DELAY_SECONDS` | Delay between delivery retries for a stuck webhook event |
   | `WEBHOOK_TIME_SHIFT_SECONDS` | Seconds added to the webhook `time` field's real detection timestamp (default `0`) — set negative to compensate for detection latency on a slower host, where the pipeline finishes noticeably after the event actually happened |
   | `CAMERAS_CONFIG_PATH` | Path to the camera config JSON file (default `cameras.json`) |
   | `<NAME>_WEBHOOK_TOKEN` | Webhook token for the camera named `<NAME>` in `cameras.json` (see below) |
   | `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` (default `INFO`); `DEBUG` also logs each detected motion contour's area |
   | `LOG_FILE` | Where logs are written when *not* running in an interactive terminal, i.e. as the systemd service (default `/var/log/motion-detector.log`). Interactive runs always log to the console regardless of this. Leave blank to disable logging entirely in service mode |
   | `LOG_EVENTS` | Whether per-detection-event logging (webhook triggers, delivery confirmations, classifier load, RTSP reconnect chatter, queue backlog warnings) is written to `LOG_FILE` (default `false`) — service start/stop and real errors always log regardless. Only affects `LOG_FILE`: an interactive run always shows everything |
   | `DEFAULT_MIN_CONTOUR_AREA` | Fallback: minimum contour pixel area to count as motion |
   | `DEFAULT_COOLDOWN_SECONDS` | Fallback: minimum seconds between consecutive triggers |
   | `DEFAULT_MOG2_HISTORY` | Fallback: MOG2 background subtractor history length |
   | `DEFAULT_MOG2_VAR_THRESHOLD` | Fallback: MOG2 variance threshold (lower = more sensitive) |
   | `DEFAULT_MOG2_SHADOW_THRESHOLD` | Fallback: MOG2's cast-shadow cutoff (0-1, default `0.5`); raise it (e.g. `0.9`) if a real subject walking through a shaded area is missed entirely - see "Filtering in-place jitter" below |
   | `DEFAULT_DOWNSCALE_WIDTH` | Fallback: frame width (px) frames are resized to before processing |
   | `DEFAULT_BLUR_KERNEL_SIZE` | Fallback: Gaussian blur kernel size (must be odd) |
   | `DEFAULT_FRAME_SKIP` | Fallback: only run detection on 1 out of every N captured frames |
   | `DEFAULT_ERODE_ITERATIONS` | Fallback: erosion passes applied to filter out small/scattered noise before motion is measured |
   | `DEFAULT_TRAJECTORY_ENABLED` | Fallback: whether a motion contour must show real, directed movement across frames - not just be present - before it counts (default `true`); see "Filtering in-place jitter" below |
   | `DEFAULT_TRAJECTORY_MIN_SECONDS` | Fallback: how long a contour's centroid must keep moving before it's confirmed as real motion |
   | `DEFAULT_TRAJECTORY_MIN_DISPLACEMENT` | Fallback: minimum net centroid displacement (px, in `downscale_width`-space) required over that window |
   | `DEFAULT_TRAJECTORY_MIN_PERSISTENCE` | Fallback: minimum net-displacement/total-path-length ratio required (1.0 = perfectly straight, near 0 = wandering/back-and-forth) |
   | `DEFAULT_TRAJECTORY_MAX_GAP_SECONDS` | Fallback: how long a contour can go missing before its track resets |
   | `DEFAULT_TRAJECTORY_CONFIRM_FRAMES` | Fallback: consecutive passing frames required before motion is actually confirmed (guards against a single stray frame) |
   | `DEFAULT_MOTION_ENABLED` | Fallback: whether motion detection runs for a camera (default `true`) |
   | `DEFAULT_CLASSIFICATION_ENABLED` | Fallback: whether TFLite object classification runs for a camera (default `false`) |
   | `DEFAULT_CLASSIFICATION_CONFIDENCE` | Fallback: minimum confidence (0-1] for a classification to count |
   | `DETECTION_MODEL_PATH` | Path to the TFLite model file (only needed if any camera enables classification) |
   | `DETECTION_LABELS_PATH` | Path to the model's label file |
   | `DETECTION_CLASSES` | Comma-separated class names to alert on, e.g. `person,car,cat,dog` |
   | `OPENCV_FFMPEG_LOGLEVEL` | FFmpeg's own log verbosity (`AV_LOG_*` values); defaults to `8` (fatal only), which suppresses noisy but harmless decode warnings like HEVC "Could not find ref with POC" |

   The `DEFAULT_*` values are only used for detection settings a camera
   doesn't override in its own entry in `cameras.json`.

3. Copy the example camera config and declare your cameras:

   ```bash
   cp cameras.example.json cameras.json
   ```

   `cameras.json` shape — `cameras.example.json` demonstrates all four
   `motion_enabled`/`classification_enabled` combinations (see "Object
   classification" below for what each actually does), plus a fifth entry
   listing every tunable `detection` key at once:

   ```json
   {
     "cameras": [
       {
         "name": "cam1",
         "rtsp_url": "rtsp://127.0.0.1:8554/cam1_low",
         "detection": {
           "motion_enabled": true,
           "classification_enabled": false,
           "min_contour_area": 2000,
           "cooldown_seconds": 10
         }
       },
       {
         "name": "cam2",
         "rtsp_url": "rtsp://127.0.0.1:8554/cam2_low",
         "detection": {
           "motion_enabled": true,
           "classification_enabled": true,
           "min_contour_area": 3500,
           "cooldown_seconds": 15,
           "mog2_var_threshold": 40,
           "frame_skip": 3,
           "classification_confidence": 0.6
         }
       },
       {
         "name": "cam3",
         "rtsp_url": "rtsp://127.0.0.1:8554/cam3_low",
         "detection": {
           "motion_enabled": false,
           "classification_enabled": true,
           "frame_skip": 10,
           "classification_confidence": 0.6
         }
       },
       {
         "name": "cam4",
         "rtsp_url": "rtsp://127.0.0.1:8554/cam4_low",
         "detection": {
           "motion_enabled": false,
           "classification_enabled": false
         }
       },
       {
         "name": "cam5",
         "rtsp_url": "rtsp://127.0.0.1:8554/cam5_low",
         "detection": {
           "motion_enabled": true,
           "classification_enabled": true,
           "min_contour_area": 250,
           "cooldown_seconds": 10,
           "mog2_history": 500,
           "mog2_var_threshold": 40,
           "mog2_shadow_threshold": 0.9,
           "downscale_width": 640,
           "blur_kernel_size": 25,
           "frame_skip": 1,
           "erode_iterations": 0,
           "classification_confidence": 0.6,
           "ignore_regions": [[24, 18, 192, 18], [500, 340, 140, 20]],
           "trajectory_enabled": true,
           "trajectory_min_seconds": 1.2,
           "trajectory_min_displacement": 10,
           "trajectory_min_persistence": 0.5,
           "trajectory_max_gap_seconds": 1.0,
           "trajectory_confirm_frames": 2
         }
       }
     ]
   }
   ```

   - **cam1** — motion-only (today's classic behavior), with a couple of
     detection knobs tuned.
   - **cam2** — motion-gated classification: only classifies the cropped
     motion region, enriching the webhook when something's recognized.
   - **cam3** — classification-only, no motion gate: classifies every
     processed frame (paired with a higher `frame_skip` to bound the cost)
     and only alerts when something's actually found.
   - **cam4** — both disabled: the camera is skipped entirely (its thread
     never starts, the stream is never opened) — an easy way to temporarily
     turn a camera off without deleting its config.
   - **cam5** — not a meaningful mode of its own (motion-gated
     classification, like cam2); its values are `cam3`'s own settings
     from tracking down a real missed-detection (see "Filtering in-place
     jitter" below) — a working reference for every key at once, not just
     the two or three each of cam1-cam3 happens to touch. `ignore_regions`
     has a second box added on top of `cam3`'s real one specifically to
     show the list holding more than one entry - e.g. a timestamp overlay
     (`[24, 18, 192, 18]`, top-left) and a logo/watermark elsewhere in frame
     (`[500, 340, 140, 20]`) blanked out together.

   **Tokens never go in `cameras.json`.** `app.py` derives the token's `.env`
   variable name from each camera's `name`: uppercase it and replace any
   non-alphanumeric character with `_`, then append `_WEBHOOK_TOKEN` — so
   `"cam1"` needs `CAM1_WEBHOOK_TOKEN` and `"front-door"` needs
   `FRONT_DOOR_WEBHOOK_TOKEN` in `.env`. This keeps `cameras.json` free of
   secrets entirely — it only describes structure and detection tuning, so
   unlike `.env` it's safe to commit, share, or back up in plaintext.

   Add as many camera entries as you need — there's no fixed limit. `name`
   and `rtsp_url` are required per camera; `detection` is optional and any
   key you omit falls back to the matching `DEFAULT_*` value from `.env`.
   Tunable `detection` keys: `min_contour_area`, `cooldown_seconds`,
   `mog2_history`, `mog2_var_threshold`, `mog2_shadow_threshold`,
   `downscale_width`, `blur_kernel_size`, `frame_skip`, `erode_iterations`, `motion_enabled`,
   `classification_enabled`, `classification_confidence`, `ignore_regions`
   (see "Ignoring fixed regions" below), `trajectory_enabled`,
   `trajectory_min_seconds`, `trajectory_min_displacement`,
   `trajectory_min_persistence`, `trajectory_max_gap_seconds`,
   `trajectory_confirm_frames` (see "Filtering in-place jitter" below).

   ### Lowering CPU load

   Roughly in order of impact:

   - **Point `rtsp_url` at each camera's low-resolution substream** instead
     of its main stream, if your cameras/NVR expose one. Decoding is
     usually the dominant cost, so this matters more than anything below.
     In MediaMTX, add the substream as its own `path` (keep the main-stream
     path for recording/live view) and point `rtsp_url` at
     `rtsp://127.0.0.1:8554/<that-path>`.
   - **`frame_skip`**: only run detection on 1 out of every N captured
     frames (default 1 = every frame). Frames that are skipped use
     `cap.grab()` instead of `cap.read()`, which is cheaper since it
     avoids decoding/copying a frame that would just be thrown away. A
     cooldown-gated detector doesn't need every frame — `frame_skip: 3-5`
     often cuts CPU noticeably with only a small increase in worst-case
     detection latency.
   - **`downscale_width`** and **`blur_kernel_size`**: lowering either
     reduces per-frame work directly, at the cost of missing smaller or
     more distant motion.

   ### Reducing false triggers (IR-lit spider webs, rain, insects at night)

   The detector's pipeline is: background-subtract → threshold → **erode**
   → dilate → find contours over `min_contour_area`. Wind-shaken webs lit
   by IR and rain/storm motion both show up as lots of small, scattered
   bright specks. Without erosion, `dilate` (which exists to merge a real
   moving object's fragmented parts into one solid blob) also merges those
   scattered specks into false blobs large enough to pass
   `min_contour_area` — that's what was happening here.

   - **`erode_iterations`** (default 1): shrinks away small/thin noise
     *before* it gets a chance to be merged by `dilate`, while a real
     motion blob (much larger to start with) survives and still gets
     reconnected afterward. Raise it (e.g. `2-3`) for cameras with heavy
     web/rain/insect noise; each step chips a few pixels off every blob's
     edges, so raising it too far can start eating real distant/small
     motion too.
   - **`mog2_var_threshold`** (default 25): how much a pixel has to change
     to count as foreground at all. Raising it (e.g. `40`) makes the
     detector less reactive to the fainter flicker rain/webs tend to
     produce, vs. a solid moving object.
   - **`blur_kernel_size`** (default 21): a larger odd kernel smooths out
     fine high-frequency detail (thin web strands, individual rain streaks)
     before background subtraction even sees them.
   - **`min_contour_area`**: a modest raise adds margin on top of the above,
     but treat it as a last resort — pushed too high, it'll also start
     missing genuinely small or distant real motion.

   All three `cameras.json` cameras currently use `mog2_var_threshold: 40`
   and `blur_kernel_size: 25` as a starting point for the reported
   night/storm false-trigger issue - treat these as a first pass to
   validate against real footage, not a final answer; adjust up or down per
   camera as you see how each behaves.

   **Distant/small subjects vs. `erode_iterations`.** These three cameras'
   substreams are a fixed 640px wide (there's no more real detail to gain
   from raising `downscale_width`), and at that resolution a person walking
   at typical distance for these views produces a contour of only
   ~150-500px - an order of magnitude below a naively "safe-looking"
   `min_contour_area` like `2000-3000`. Worse, `erode_iterations` chips
   away a few pixels of *every* blob's edges to fight web/rain noise (see
   above), which disproportionately shrinks blobs that were already small -
   testing against recorded footage of missed people found `erode_iterations: 2`
   was eating real motion almost entirely, while `erode_iterations: 0`
   reliably caught every pass in the same clip at 50-75% classification
   confidence. All three cameras now use `erode_iterations: 0` for this
   reason, with `min_contour_area` correspondingly low - `200` on `cam1`/
   `cam2`, `250` on `cam3` - rather than a naively "safe-looking"
   `2000-3000`; treat these as a starting point to validate against your own
   footage, not a value that generalizes to a different camera/distance.

   This trades away some of `erode_iterations`' web/rain resistance -
   `mog2_var_threshold: 40` and `blur_kernel_size: 25` still provide some,
   but validate against actual night/rain footage if you have it, the same
   way the [recorded-clip tool](#tuning-against-a-recorded-clip) below was
   used here. If false triggers reappear, prefer raising `min_contour_area`
   a bit (e.g. `250-400`) over raising `erode_iterations` again - it costs
   less of the small/distant recall this change was for.

   ### Filtering in-place jitter (a thread trembling near the lens)

   A camera mounted somewhere a thread, spider silk, or thin branch can
   hang close to the lens has a false-trigger mode `erode_iterations`/
   `mog2_var_threshold`/`min_contour_area` can't fix: something a few
   centimeters from the lens, out of focus and lit at a grazing angle,
   trembling in the wind. On any single frame that produces a contour
   exactly like a real small/distant mover would - similarly sized, clears
   `min_contour_area` the same way - so tightening area or variance
   thresholds enough to silence it costs the genuine small/distant recall
   those settings exist to protect (see above).

   The two look different across frames, though: real motion - even a
   person or car far enough away to produce a small contour - keeps
   accumulating displacement in a broadly consistent direction, while
   in-place jitter (an object trembling, or bobbing back and forth) never
   actually gets anywhere. `MotionTrajectoryTracker` in `detection.py`
   tracks each frame's motion contour centroid and only lets a camera's
   `has_motion` gate (the thing `cooldown_seconds`, classification
   cropping, and the webhook trigger itself all key off) go true once the
   centroid's recent movement clears two bars over `trajectory_min_seconds`:
   `trajectory_min_displacement` (it actually went somewhere) and
   `trajectory_min_persistence` (it went there in a roughly straight line,
   not two steps forward and two back, or round in a small loop - the
   ratio of net displacement to the total distance the centroid actually
   traveled). A `trajectory_confirm_frames`-frame consecutive-pass
   requirement (default 2) additionally guards against a single stray
   frame - some one-off blob unrelated to whatever's actually jittering -
   momentarily looking like the start of real motion.

   This is on by default (`trajectory_enabled: true`) and delays a
   trigger by `trajectory_min_seconds` or so - negligible for a security
   camera, and the same delay a real object's motion needs to accumulate
   before it's distinguishable from jitter in the first place. Tune the
   knobs (all `detection` keys, so overridable per camera in
   `cameras.json` the same as anything else here) against footage that
   reproduces the false trigger, the same way as
   [the section below](#tuning-against-a-recorded-clip) - `tools/detector.py`
   prints a `trajectory filter: N raw motion frame(s), M confirmed as real
   movement, K suppressed as in-place jitter` summary line for exactly this.
   If a camera doesn't have this problem and the added latency isn't
   wanted, set `trajectory_enabled: false` to fall back to today's
   instant, single-frame trigger.

   **`trajectory_min_seconds`/`trajectory_min_displacement` need retuning for
   a slow-moving or distant subject.** The confirmation window is capped at
   1.5x `trajectory_min_seconds` (long enough to prove the window's actual
   span, short enough to evict a brief unrelated excursion quickly) - which
   puts a floor on how slow an onscreen speed can still be confirmed at all:
   roughly `trajectory_min_displacement / (trajectory_min_seconds * 1.5)`
   px/s. A person walking mostly toward/away from the camera down a long
   corridor (rather than across it) can be genuinely this slow onscreen -
   `cam3`'s own footage showed a real, clearly-walking person moving at
   only ~10px/s in `downscale_width` space, well under the ~20px/s floor the
   original `trajectory_min_seconds: 0.6`/`trajectory_min_displacement: 18`
   defaults implied, so he was never confirmed no matter how long he kept
   walking. Raising `trajectory_min_seconds` (e.g. `1.2`) and lowering
   `trajectory_min_displacement` (e.g. `10`) - `cam3`'s current
   settings - lowers that floor to actually cover him, at the cost of a
   longer delay before a real trigger fires. Validate against footage of the
   actual miss - `tools/detector.py`'s `trajectory filter:` summary line
   distinguishes "raw motion frame(s)" (detect_motion() saw *something*)
   from "confirmed as real movement" (the trajectory filter agreed), so a
   real miss shows up as raw frames that never convert to a confirmation.

   **A real subject can also be invisible to `detect_motion()` before the
   trajectory filter ever sees a contour at all.** MOG2's own cast-shadow
   heuristic classifies a pixel that's merely darker than the learned
   background (not a different hue) as "shadow" rather than foreground, and
   `detect_motion()`'s `cv2.threshold(fg_mask, 250, 255, ...)` step discards
   shadow pixels entirely before contours are even found - by design, so an
   actual cast shadow (a parked car's, a building's) never registers as
   motion on its own. The same heuristic can misfire on a real subject
   walking through an already-shaded area (a doorway alcove, a spot in
   shade) whose own brightness change looks like a plausible shadow rather
   than a clearly different object - this is exactly what happened in
   `cam3`'s footage: the walking person registered in MOG2's raw mask at
   its shadow value (127) for their entire ~8 second pass through a shaded
   doorway, never once reaching the 255 the threshold step requires, so
   `min_contour_area` and the trajectory filter never even got a contour to
   evaluate. `mog2_shadow_threshold` (OpenCV's `shadowThreshold`, default
   `0.5`) is how dark, relative to the learned background, a pixel can get
   before it stops counting as "just a shadow" - raising it (`0.9` on
   `cam3`) narrows that band to only the very lightest darkening, so a
   real subject's stronger brightness change gets classified as genuine
   foreground instead. A tuning tool can't show this the way it shows a
   contour-area miss, since there's no contour at all to print - if
   `min_contour_area`/trajectory tuning against a missed-detection clip
   doesn't help even at generous settings, check whether the raw MOG2 mask
   is misclassifying the subject as shadow before assuming the miss is an
   area or trajectory problem.

   ### Ignoring fixed regions (on-screen timestamps, logos)

   Some cameras/NVRs burn a date/time overlay (or a logo/watermark) directly
   into the video. Text like that changes every second, so MOG2 background
   subtraction can never learn it as stable background — it reads as
   permanent, low-level motion, indistinguishable by area or variance alone
   from genuine faint/distant real motion (both produce similarly small
   contours), so tightening `min_contour_area` or `mog2_var_threshold`
   enough to silence it usually costs real detections too.

   `ignore_regions` sidesteps that: a per-camera list of `[x, y, w, h]`
   boxes (top-left origin) that get blanked out of the motion mask in
   `detect_motion()` *before* contours are found, so nothing inside them can
   ever register as motion, however it behaves:

   ```json
   "ignore_regions": [[24, 18, 192, 18]]
   ```

   Coordinates are in the **resized** frame's pixel space — i.e. after
   `downscale_width` scaling, the same space `min_contour_area` and every
   other pixel-based `detection` key already operate in — not the camera's
   native resolution. Default is `[]` (nothing ignored); there's no
   `DEFAULT_*` env var for it since a box is inherently specific to one
   camera's framing.

   **Finding the right coordinates.** `tools/regions.py` shows a still image
   resized to that same `downscale_width` space and lets you drag out
   rectangles with the mouse, then prints them ready to paste into
   `cameras.json`:

   ```bash
   python3 tools/regions.py snapshot.png --camera front-door
   ```

   `--camera` seeds `downscale_width` from that camera's `cameras.json`
   entry (falling back to the `DEFAULT_*` value if omitted); pass
   `--downscale-width` directly instead if you'd rather not depend on
   `cameras.json`. Controls: left-drag to draw a rectangle, `u`/`z` to undo,
   `r` to clear all, `p`/Enter to print the current list without quitting,
   `q`/Esc to print the final list and exit. Output matches the
   `cameras.json` field directly:

   ```text
   "ignore_regions": [[24, 18, 192, 18]]
   ```

   ### Tuning against a recorded clip

   `tools/detector.py` runs the exact same detection pipeline as the live
   service (both import it from `detection.py`), but against a local video
   file instead of an RTSP stream, printing each triggered event to the
   console instead of posting a Synology webhook. Use it to iterate on
   detection settings — or try a new classification model — against a
   clip that reproduces a missed or false motion event, without touching a
   live camera.

   **Local setup.** A venv keeps this separate from any system Python; it
   needs nothing beyond what's already in `requirements.txt` for
   motion-only tuning:

   ```bash
   python3 -m venv venv
   source venv/bin/activate    # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

   To also exercise `--classify`, additionally install the TFLite runtime
   and fetch a model — same "Getting the model" / "Installing the runtime"
   steps as [Object classification](#object-classification-personcarcatdog-and-per-camera-modes)
   below, since `tools/detector.py` reads model files from the exact same
   `DETECTION_MODEL_PATH`/`DETECTION_LABELS_PATH`-derived defaults `app.py`
   does:

   ```bash
   pip install tflite-runtime || pip install tensorflow

   mkdir -p models
   curl -L -o /tmp/ssd.zip \
     https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
   unzip -o /tmp/ssd.zip -d /tmp/ssd
   cp /tmp/ssd/detect.tflite models/ssd_mobilenet.tflite
   cp /tmp/ssd/labelmap.txt models/coco_labels.txt
   ```

   **Usage.** Run it against any recorded clip (with the venv active):

   ```bash
   # Try a camera's current cameras.json settings against a saved clip
   python3 tools/detector.py missed-motion.mp4 --camera front-door

   # Override individual settings on top of that (or of the DEFAULT_* ones,
   # if --camera is omitted) to see what would have changed the outcome
   python3 tools/detector.py missed-motion.mp4 --camera front-door \
     --min-contour-area 1200 --erode-iterations 1

   # Also run classification, and watch it live with the contour box drawn
   python3 tools/detector.py missed-motion.mp4 --classify \
     --model models/ssd_mobilenet.tflite --display
   ```

   Run `python3 tools/detector.py --help` for the full set of overridable
   flags (they mirror the `detection` keys above, plus `--model`/`--labels`/
   `--classes` for classification and `--loop`/`--display` for iterating on
   a short clip). Detection settings are resolved the same way as for a
   live camera: `DEFAULT_*` values from `.env`, optionally seeded from a
   named camera's `cameras.json` overrides with `--camera`, then any CLI
   flags on top.

   **A short clip trimmed while its subject is still visible can under-report
   events in motion+classification mode.** That combination judges a whole
   motion streak at once (see `ClassificationDebouncer` above) and only
   actually reports something once the streak ends or a `cooldown_seconds`
   checkpoint arrives - a live RTSP stream always eventually hits one of
   those (the object leaves frame, or the checkpoint fires while it's still
   there), but a recorded clip can simply run out of frames first if it was
   trimmed to just the subject's approach. `tools/detector.py` flushes any
   still-open streak once the clip ends specifically so this doesn't read as
   "nothing detected" - if a clip shows real, clearly-classified motion (high
   confidence, correct class, right up to the last frame) but reports zero
   events, that end-of-clip flush is what still catches it; the events won't
   be timestamped mid-clip the way a live trigger would be, but they won't be
   silently dropped either.

   ### Object classification (person/car/cat/dog) and per-camera modes

   Each camera has two independent toggles in its `detection` block:
   `motion_enabled` (default `true`) and `classification_enabled` (default
   `false`). The four combinations:

   | `motion_enabled` | `classification_enabled` | Behavior |
   |---|---|---|
   | `true` | `false` | Today's behavior: motion gate only, generic "Motion detected" webhook text. |
   | `true` | `true` | Motion gate finds the region that moved, then classification runs **only on that cropped region** (padded 30% for classification context). If the classifier's own detection box actually overlaps the real motion contour, the webhook reports it as moving (see below); if not — e.g. an already-parked car sitting just outside the motion but caught by the crop's padding — it's not credited with the motion, and the webhook falls back to the generic text, labeled `unclassified`. Either way, real motion never goes unreported just because nothing was confirmed moving in it. |
   | `false` | `true` | No motion gate at all: classification runs on every processed frame (still subject to `frame_skip`). A webhook only fires when a target class is actually found — there's no motion fallback to alert on otherwise, and no motion contour to compare against, so detections here are never labeled as "moving" (see below). Significantly more CPU-costly than the gated mode since inference runs continuously rather than only on rare motion events; pair with a higher `frame_skip`. |
   | `false` | `false` | Camera is skipped entirely (thread never starts, stream never opened) — effectively "disabled." |

   Webhook text fields when classification runs:
   - `text1`: `"Moving <Class> detected (<camera>)"` (e.g. `"Moving car detected (cam2)"`) in motion+classification mode, once the classifier's detection box is confirmed to overlap the real motion contour (not just the padded crop around it) — `"<Class> detected (<camera>)"` in continuous mode (no motion contour to confirm against there). Falls back to the generic `"Motion detected (<camera>)"` if nothing qualifies.
   - `text2`: `"confidence: NN%"` if found, else `"unclassified"`.
   - `text3`: `"motion"` or `"continuous"`, indicating which mode triggered it.

   **Why "moving" needs its own check.** The 30%-padded crop exists to give
   the classifier surrounding context, but that padding can pull in an
   unrelated stationary object right next to the real motion — a parked car
   beside a person walking by, say — and the classifier would happily
   report the car since it's sitting right there in the crop, even though
   it hasn't moved in a day. `detection_overlaps_motion()` in `detection.py`
   checks the classifier's own returned bounding box against the unpadded
   motion contour before crediting a detection as "moving"; if it doesn't
   overlap enough, the event falls back to the generic `unclassified`
   wording instead of naming an object that isn't actually what triggered
   the motion.

   The payload also includes a `time` field: a Unix epoch integer (seconds)
   for the moment *this app* detected the event - e.g. `1787496915`. DSM
   validates this field and rejects anything it doesn't like (HTTP 200,
   body `{"error":{"code":401,"errors":"Wrong timestamp format..."}}`) - in
   testing, DSM's own documented alternatives (`YYYYMMDDThhmmss` and
   `YYYY-MM-DDThh:mm:ss`) were both rejected even byte-for-byte matching
   its error message's own spec, so the plain integer form is what's
   actually sent. Sending it lets DSM record *this app's* detection time
   rather than whenever the retry-queued POST happens to land (see
   `queue_status_reporter` above) - the two can drift apart under a webhook
   delivery backlog.

   `WEBHOOK_TIME_SHIFT_SECONDS` (default `0`) is added on top of that
   detection timestamp before sending. Frame decode plus the full motion/
   classification pipeline both take measurably longer on a slower host, so
   by the time an event actually fires the real-world moment it captures
   may already have passed — set this negative (e.g. `-5`, `-8`) to shift
   the reported time earlier and compensate, if events show up late in
   Surveillance Station on a particularly slow machine.

   **Getting the model.** This uses a standard TFLite SSD model (with the
   built-in `TFLite_Detection_PostProcess` op) — the same interface used
   across Google's own TFLite object detection example apps. The canonical
   example model (quantized, ~4MB, COCO classes including person/car/cat/dog,
   ships with a matching label file) is a good starting point. This example
   places it next to a local/manual checkout (matching `DETECTION_MODEL_PATH`'s
   relative default) — for a `.deb`/systemd deployment, use
   `/opt/motion-detector/models/` instead (see below):

   ```bash
   mkdir -p models
   curl -L -o /tmp/ssd.zip \
     https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
   unzip -o /tmp/ssd.zip -d /tmp/ssd
   cp /tmp/ssd/detect.tflite models/ssd_mobilenet.tflite
   cp /tmp/ssd/labelmap.txt models/coco_labels.txt
   ```

   (Verify this URL still resolves — Google occasionally reorganizes model
   hosting. Any TFLite SSD model using the same 4-output-tensor interface
   — boxes/classes/scores/num_detections — and a matching label file will
   work; just point `DETECTION_MODEL_PATH`/`DETECTION_LABELS_PATH` at it.)

   **Installing the runtime.** Neither `tflite-runtime` nor `ai-edge-litert`
   is in `requirements.txt` — try them in order, and only reach for the much
   larger `tensorflow` package (several hundred MB, but has reliable wheels
   everywhere) if both fail:

   ```bash
   pip install tflite-runtime || pip install ai-edge-litert || pip install tensorflow
   ```

   - `tflite-runtime` has no published wheel at all for newer Python
     versions (e.g. Debian trixie's Python 3.13; Google stopped publishing
     new builds for it years ago, so this doesn't resolve itself over time).
   - `ai-edge-litert` is its official, actively-maintained successor — same
     Interpreter API, current wheels — and Google's recommended replacement.
   - `tensorflow.lite.Interpreter` still works as a last resort, but newer
     `tensorflow` releases print a `UserWarning` on every use flagging it as
     deprecated and scheduled for deletion (`Please use the LiteRT
     interpreter from the ai_edge_litert package`) — installing
     `ai-edge-litert` instead is both smaller and avoids that warning
     entirely.

   `detection.py`'s `load_classifier()` (shared by `app.py` and
   `tools/detector.py`) already tries all three in that order automatically
   at import time — whichever one is installed, no configuration needed to
   pick between them. The `.deb` (see below) runs this same try-then-fallback
   in postinst — so seeing pip print `ERROR: Could not find a version that
   satisfies the requirement tflite-runtime` during a `.deb` install/upgrade
   is expected and harmless on a Python version tflite-runtime doesn't
   support; it's the first (intentionally-allowed-to-fail) attempt. The
   install only actually failed if that's followed by a real error, e.g.
   `dpkg: error processing package motion-detector (--configure)`.

   **Note on `cameras.json` in this repo:** all three real cameras have
   `classification_enabled: true` — this requires the model files above to
   actually be present on the target host (this repo can't ship them for
   you) and a working classification runtime installed per above.

4. Lock down the token file's permissions (it's the only file with secrets
   now):

   ```bash
   chmod 600 .env
   ```

5. Run:

   ```bash
   python3 app.py
   ```

## Deploying as a systemd service via .deb

`packaging/` builds a `.deb` that installs the app to `/opt/motion-detector`,
config to `/etc/motion-detector`, and a `motion-detector` systemd service
running as a dedicated unprivileged `motion-detector` user.

Dependencies are installed into a dedicated virtualenv
(`/opt/motion-detector/venv`) via `pip` on first install, **not** from apt's
`python3-opencv` — Debian's apt build of OpenCV has historically shipped
without FFmpeg/RTSP support (licensing), which would silently break RTSP
capture. This app is already validated against PyPI's `opencv-python`
(the same package `requirements.txt` installs for manual runs), so the
`.deb` uses that same source instead of gambling on apt's build. This does
mean the target host needs network access during install/upgrade.

`packaging/build-deb.sh` also writes the version it's building
(`VERSION`, argument 1, default `1.0.0`) into a `VERSION` file installed
next to `app.py`. `app.py` reads it at startup and logs it in both its
startup and shutdown lines:

```text
Starting motion-detector v1.0.0
...
Shutdown complete (motion-detector v1.0.0).
```

so `journalctl`/`LOG_FILE` always show which build is actually running. A
manual/from-source checkout has no `VERSION` file and logs `dev` instead.

**Prerequisite:** before installing, make sure `python3-venv` is actually
installable/consistent on the target host:

```bash
sudo apt update && sudo apt install -y python3-venv
```

`python3-venv` depends on an *exact*-matching `pythonX.Y-venv` build for
whatever Python is installed (e.g. `python3.13-venv (= 3.13.5-2+deb13u3)`).
These two can transiently fall out of lockstep on a host — a point-release
landing for the interpreter package before its matching `-venv` package (or
vice versa) — which then surfaces as `apt install ./motion-detector...deb`
failing with something like:

```text
Unsatisfied dependencies:
 python3.13-venv : Depends: python3.13 (= 3.13.5-2+deb13u3) but 3.13.5-2+deb13u4 is to be installed
Error: Unable to correct problems, you have held broken packages.
```

This isn't a problem with the `.deb` itself — `apt install ./local-file.deb`
is conservative about touching unrelated already-installed packages, so it
won't pull in the matching interpreter upgrade on its own. Running the
`python3-venv` install above as its own transaction first gives apt's
solver full latitude to bring the interpreter and its `-venv` package back
in sync using only repo packages, before the local `.deb` enters the
picture at all. If that still doesn't resolve it, the host's package
mirror itself is inconsistent (rare, usually transient) — try
`sudo apt update && sudo apt full-upgrade -y` instead, then retry.

`deploy.sh` (see below) runs this `python3-venv` step automatically before
every install, so this is only something to think about if you're running
the manual steps below yourself instead.

1. Build the package (needs `dpkg-deb`, i.e. a Debian/Ubuntu host or
   container — this won't run on macOS):

   ```bash
   ./packaging/build-deb.sh 1.0.0
   # or, from a non-Debian machine, via Docker:
   docker run --rm -v "$PWD":/src -w /src debian:stable ./packaging/build-deb.sh 1.0.0
   ```

   This produces `dist/motion-detector_1.0.0_all.deb`.

2. Install it on the target Debian host:

   ```bash
   sudo apt install ./dist/motion-detector_1.0.0_all.deb
   ```

   On first install this creates the `motion-detector` system user/group,
   builds the venv, and seeds `/etc/motion-detector/.env` and
   `/etc/motion-detector/cameras.json` from the example files (only if they
   don't already exist — an upgrade never touches config you've already
   edited). The service is enabled but **not started yet**.

3. Edit the seeded config, then start the service:

   ```bash
   sudo nano /etc/motion-detector/.env
   sudo nano /etc/motion-detector/cameras.json
   sudo systemctl start motion-detector
   ```

   If you're enabling object classification for any camera, place the model
   files under `/opt/motion-detector/models/` first (postinst creates this
   directory for you). `/etc` is configuration-only — the packaged
   `.env`'s `DETECTION_MODEL_PATH`/`DETECTION_LABELS_PATH` are set to the
   absolute `/opt/motion-detector/models/...` paths for exactly this
   reason, unlike the relative `models/...` default used for local/manual
   runs (see the classification section above for how to obtain the
   files).

4. Check on it:

   ```bash
   systemctl status motion-detector
   journalctl -u motion-detector -f
   ```

   If the service started before `.env`/`cameras.json` were filled in
   (e.g. it auto-restarted with placeholder tokens still in place), it can
   end up in a `failed` state after exhausting its restart budget. Fix the
   config, then:

   ```bash
   sudo systemctl reset-failed motion-detector
   sudo systemctl restart motion-detector
   ```

Re-running `apt install ./dist/motion-detector_<new-version>_all.deb` for a
later version upgrades the code in place, reinstalls dependencies from the
(possibly updated) `requirements.txt`, leaves your edited config alone, and
restarts the service automatically if it was already running.

To fully remove it, including config and the dedicated user:

```bash
sudo apt purge motion-detector
```

### Deploying with deploy.sh

`./deploy.sh <ssh-host> [version]` automates the build-and-install steps
above end to end, over SSH, for both first deploys and re-deploys:

```bash
./deploy.sh elk1
```

`<ssh-host>` is any destination from `~/.ssh/config` that connects as a
user capable of `sudo` (e.g. `elk1`). It rsyncs the source to
`~/motion-detector-deploy/` on that host (excluding `.env` and other
build-irrelevant files — your local secrets never leave this machine),
builds the `.deb` *there* (so it works from any machine with just
`ssh`/`rsync`, regardless of whether `dpkg-deb` is available locally, e.g.
macOS), ensures `python3-venv` is consistent first (see the prerequisite
note above), installs/upgrades the package via `sudo apt install`,
downloads and places the classification model into
`/opt/motion-detector/models/` if it isn't already there (skips this
entirely on repeat runs once it's present), then prints the service
status and recent logs. Defaults to a timestamp-based version so every
run is a "new" version and upgrades cleanly.

Note this only *provisions* the model file — it doesn't enable
classification for you. A camera still needs `classification_enabled:
true` in `cameras.json`, and `/etc/motion-detector/.env`'s
`DETECTION_MODEL_PATH`/`DETECTION_LABELS_PATH` still need to actually
point at `/opt/motion-detector/models/...` (true by default on a fresh
install; an `.env` predating this fix needs that edited by hand once —
postinst never overwrites an existing `.env`).

## Running in console mode for debugging

To watch live output (frame-by-frame motion/classification decisions, the
`[QUEUE]` backlog diagnostics from "When run interactively..." above)
instead of digging through `journalctl`, stop the service first — so it
isn't also connected to the same RTSP streams and firing its own webhooks
at the same time — then run `app.py` directly in the foreground as the
same user and working directory the service itself uses:

```bash
sudo systemctl stop motion-detector

cd /etc/motion-detector
sudo -u motion-detector /opt/motion-detector/venv/bin/python3 /opt/motion-detector/app.py
```

Running it this way reuses the exact same config (`cameras.json`, `.env`),
model files (`/opt/motion-detector/models/`), and the unprivileged
`motion-detector` user's permissions, so what you see matches production
— the only difference is stdout is a real
terminal, which is what turns on the `[QUEUE]` diagnostics. Stop the debug
session with `Ctrl+C` when you're done — this shuts down cleanly (each
camera releases its RTSP capture before exiting), the same way
`systemctl stop` does; you'll see `[INFO] [camN] Stopped.` for each camera
and `[INFO] Shutdown complete (motion-detector vX.Y.Z).` at the end, not a
stack trace.

Bring the service back afterward:

```bash
sudo systemctl start motion-detector
systemctl status motion-detector
```

## Testing a webhook with curl

Synology reads the webhook call as `application/x-www-form-urlencoded` POST
body params on DSM's generic `entry.cgi` gateway — not a JSON body, and not
query-string params (a POST with the params only on the query string gets
back `{"error":{"code":101},"success":false}`, DSM's "invalid parameter").
See the
[official KB article](https://kb.synology.com/en-global/Surveillance/tutorial/external_event_from_third_party_systems_via_webhooks)
for the full spec. The expected shape is:

```text
https://{NAS_IP:PORT}/webapi/entry.cgi?api=SYNO.SurveillanceStation.Webhook&method=Incoming&version=1&token={TOKEN}&text1=...
```

Load everything from `.env` into your shell so secrets never appear
literally in your command or shell history, then fire a test request for a
given camera (swap `CAM1_WEBHOOK_TOKEN` for another camera's `<NAME>_WEBHOOK_TOKEN`
to test a different one):

```bash
set -a; source .env; set +a

curl -s -X POST "$SYNOLOGY_WEBHOOK_URL" \
  --data-urlencode "api=SYNO.SurveillanceStation.Webhook" \
  --data-urlencode "method=Incoming" \
  --data-urlencode "version=1" \
  --data-urlencode "token=$CAM1_WEBHOOK_TOKEN" \
  --data-urlencode "text1=Motion detected (cam1 test)" \
  --data-urlencode "text2=confidence: 99%" \
  --data-urlencode "text3=motion" \
  --data-urlencode "time=$(date '+%s')"
```

Notes:
- `app.py` uses `requests.post(..., timeout=5)` with certificate verification
  on (no `verify=False`), since the NAS has a valid SSL certificate. If you
  ever move to a self-signed certificate, add `-k` here and `verify=False`
  back in `app.py`.
- `set -a` / `set +a` auto-exports the sourced variables for this shell
  session only, and unsets auto-export again afterward.
- `--data-urlencode` on a plain `curl -X POST` sends these as a
  `application/x-www-form-urlencoded` body, which is what DSM's `entry.cgi`
  actually parses. A `401` almost always means the token doesn't match the
  one configured on that camera's webhook action rule in Surveillance
  Station, or the URL/path is wrong (it must be `/webapi/entry.cgi`, not a
  custom REST path).
- A connection-refused error (e.g. while Surveillance Station is restarting
  nginx to reload certificates) is exactly what `app.py`'s retry queue is
  built to ride out — a one-off `curl` won't retry on its own, so a failure
  here during a NAS restart doesn't necessarily mean anything is misconfigured.
