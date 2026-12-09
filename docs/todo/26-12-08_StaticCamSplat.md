# Static-Camera Splat: Freely Moving Object, Fixed Camera — Plan

Reconstruct a rigid object as 3DGS from a **stationary** event camera under **stationary**
lighting, while the object is moved by hand in irregular rotations and translations
(side to side, toward and away). No turntable, no known poses.

## Status

| Step (§3) | State | Where |
|---|---|---|
| 1. Capture | **done** 2026-12-08: calib, silence, flower_01–03 | §7.1 |
| 1b. evt3 → `events.h5` | **done** for silence, flower_01–03 | `recordings/<take>/events.h5` |
| 2. E2VID frames | **done** for flower_02 (677 frames) | `work/static_flower02/e2vid/frames/` |
| 3. Masks | **done** for flower_02: `pipeline/event_masks.py` | `work/static_flower02/masks/` |
| 4. COLMAP exhaustive + masks | **failed**: SIFT does not repeat on E2VID frames (§7.4) | `work/static_flower02/scene/` |
| 5. LK tracking path | **works in segments**: 9 models, 5 large covering 3.8–78.9 s (§7.5) | `work/static_flower02/lk_dense/` |
| 5b. Merge fragments | **v1 not good enough**: one model, but alignment wrong (§7.6) | `work/static_flower02/lk_dense/merged/` |
| 5c. Loop closure | LoFTR finds genuine revisits (§7.11), but the incremental mapper **still fragments**; global SfM (GLOMAP) joins everything but is **wrong** (41° rotation error) | `work/static_flower02/loops/`, `lk_loops/` |
| 7. Event-3DGS | stage 1 **done**: `--gray` on fragment 0, recognisable but blurry (§7.7); tone normalisation no help (§7.8); 100-frame window fits well (§7.9) | `work/static_flower02/out_f0_gray/` |
| 7b. Own trainer | **working**: `pipeline/splat_posopt.py`, silhouette loss + per-frame tone (+ optional pose correction). Fragment 0: 25.4 dB held-out, novel views hold to ±90° (§7.12). Revises §7.9: the Event-3DGS setup, not drift, was the main limit | `work/static_flower02/po_f0_posopt/` |
| 5–8 | not started | — |

Progress and findings: §7. Keep this table current.

---

## 0. Why this can work at all

An event pixel fires only when log brightness changes by the contrast threshold C. A
fixed camera, fixed light and still scene give no events. Here the **object** supplies
the change.

**Relative motion.** For a rigid object, moving the object by transform T gives the same
images as moving the camera by T⁻¹ around a still object. An irregularly handled object
is therefore equivalent to an **arbitrary, unknown camera trajectory**, which is the
problem pose-free pipelines (COLMAP on E2VID, IncEventGS) already address.

**Free segmentation.** The static background produces no events. In the virtual-camera
view, the camera flies around the object in an empty black void.

**Static, not 4D.** The object is rigid, so each frame is one 6-DoF pose of one static
3D model. Do **not** use dynamic or 4D Gaussian methods. They give every Gaussian its own
motion, and with one fixed camera that is badly under-constrained.

## 1. Differences from the orbit captures

| | Camera orbit (current) | This setup |
|---|---|---|
| Source of events | camera motion | object motion only |
| Background | produces events | silent (good) |
| Poses | estimated (COLMAP / IncEventGS) | estimated: virtual camera = inverse object pose |
| Lighting vs. object | fixed: radiance field is static | **light moves relative to the object**: shading changes with nothing in the geometry to explain it |
| Trajectory | smooth orbit | jerky, reversing, revisiting |

## 2. Capture procedure

This adapts [CaptureGuide.md](../../wiki/CaptureGuide.md) to a static camera. The
recorder, controls and file format are the same; what changes is the setup, the
motion, and what "healthy" looks like on the dashboard.

**The rule behind every item below:** the camera is fixed, so every event should come
from the object's surface moving. Anything else that changes brightness (flicker,
shadows, the hand, you) is an event the pipeline will try to explain as part of the
object.

### 2.1 What to have ready

| Item | Why |
|---|---|
| Tripod or clamp for the camera, **rigidly** fixed | any camera wobble fires events across the whole frame, including the background |
| Black backdrop, matte (velvet/felt/flocked paper is best), ≥ 1 m behind the object | absorbs light, and keeps the object's moving shadow off it |
| Black glove, or a thin black rod/skewer to hold the object | a bare hand is a second, non-rigid object |
| Dark clothing for you | you are in the light path even if not in frame; reflections and stray light count |
| Lighting that does **not flicker** (see 2.2) | mains-flicker fires events on every lit surface, 100–120 times a second |
| 2–3 candidate objects: rigid, matte, textured, fist-sized or larger | texture = trackable features; matte = less view-dependent shading |
| Checkerboard / AprilGrid | calibration take |

Good objects: a painted figurine, a textured mug, a shoe, a cardboard box with print on
it. Bad: glossy plastic, metal, glass, uniform single-colour objects, anything floppy.

### 2.2 Set up the scene

1. **Fix the camera** on the tripod. Don't touch it again for the session.
2. **Place the backdrop** well behind the working area.
3. **Lighting:**
   - Use two or three large, soft sources from different directions, e.g. LED panels
     through diffusers or bounced off a white wall/ceiling. Daylight from a window is
     also fine if it's steady.
   - Avoid cheap LED bulbs and dimmers: they flicker (PWM) even when it isn't visible.
     The silence test in 2.4 will catch them.
   - Keep the lights out of frame, and don't put them directly behind the camera (that
     gives a flat look with hard specular highlights straight back into the lens).
4. **Work volume:** decide where the object will move. Roughly a cube in front of the
   camera, with the object filling **~40–60 % of the frame height** at the middle of
   the volume. It must **never leave the frame**: half-cropped frames confuse both the
   masks and COLMAP.

### 2.3 Lens: focus and depth of field

Back-and-forth motion moves the object through depth, so it must stay in focus over the
whole volume.

1. Focus on the object held at the **middle** of the work volume.
2. **Stop the aperture down** (higher f-number) until the object stays sharp at both the
   near and far ends of the planned motion. This costs light, so add light rather than
   opening the aperture back up.
3. **Lock focus and aperture.** Per the CaptureGuide, intrinsics belong to this lens
   setting; changing it invalidates the calibration.
4. Limit the toward/away motion to the range where the object stays sharp.

### 2.4 Launch and run the silence test

```bash
cd /home/ubuntu/Documents/Development/Projects/ThinkCam
./scripts/run_evs.sh
```

Wait for the live event preview. Then, **with nothing moving** (object out of frame or
held perfectly still, you standing still):

- The preview should be **almost black**: a sparse sprinkle of noise, nothing
  structured.
- Read **event rate** on the dashboard and **Events:** in the status bar. Note this
  number as the noise floor for the session.

If it's not quiet:

| You see | Cause | Fix |
|---|---|---|
| The whole lit scene shimmering, especially edges and highlights | light flicker | change the light source; don't rely on "Suppress flashes" (it only affects the preview, not the recording) |
| Events everywhere in bursts | camera or tripod vibrating | stiffer mount; don't touch the table |
| Events in one region | something moving there: a fan, a screen, a reflection of you | remove or cover it |

**Optional: record the silence.** Label `objfree_silence`, press **R**, wait 5 s, press
**R**. A take of pure noise is cheap and lets you pick the masking threshold in pipeline
step 3 from data rather than by guessing.

### 2.5 Biases

The **Biases** box in the sidebar sets the sensor's contrast thresholds live. They can't
change during a take; the box locks while recording, and the values in effect are
written to `metadata.json`.

- Start at the defaults: **threshold + 10, threshold − 10, refractory 10, burst filter
  on**.
- Move the object at your planned speed and watch **ev/lit-px @ 2s**. Phase 1b set a
  target of **≥ 5** (Phase1b-Results §9.1). Real captures so far reached about 2, and too
  few events per edge was the bottleneck.
- If you're below target, **lower both thresholds** one or two steps (lower = more
  sensitive = more events per edge). After each change, **repeat the silence test**:
  lower thresholds also raise the noise floor. Stop lowering when the still scene stops
  looking quiet.
- Change + and − together. Leave refractory alone unless you're testing it
  specifically.
- Write down the final values in your session notes. They're also saved in each take's
  `metadata.json`.

Notes on reading the dashboard in this setup:

- **lit coverage** will be low, because only the object fires. That's expected, not a
  problem.
- **camera speed** estimates one global motion over the whole frame. With an object
  rotating, it's only a rough speed gauge. The 500–2200 px/s band it shows came from
  hand-held orbits, so treat it as a loose guide.

### 2.6 Calibration take

As in CaptureGuide §3: label `calib`, press **R**, and move the checkerboard slowly so
it reaches all parts of the frame at several angles and distances for 20–30 s. Press
**R** to stop. Also hold it **at the near and far ends of the work volume**.

### 2.7 Object takes: the motion

Label `objfree_<object>_01`, press **R**. Each take follows a loose script: a few
structured passes for coverage, then free movement, then a return to the start.

| Phase | ~Time | What to do | Why |
|---|---|---|---|
| A. Start pose | 2 s | hold the object front-on in the middle of the volume, then start moving | gives a reference view to come back to |
| B. Spin | 10–15 s | slow full turn around the vertical axis, like a turntable but by hand | every side faces the camera at least once |
| C. Tilt | 10 s | tip it forward and back to show top and bottom, then a turn at that tilt | covers the poles that a vertical spin misses |
| D. Free | 15–30 s | mix rotation with side-to-side and some toward/away, irregularly | the target case; side-to-side adds parallax |
| E. Revisit | 5–10 s | come back to several earlier views, ending at the start pose from A | gives COLMAP loop closures that correct drift |

Throughout:

- **Speed:** slow to moderate, about how fast you'd turn an object to look at it. Fast
  flicks spike the event rate and smear what E2VID reconstructs.
- **Keep moving.** Short pauses are harmless, but long ones are dead time.
- **Keep it in frame**, and keep it within the in-focus depth range (2.3).
- **Grip:** hold it in one place for the whole take, at a part you care least about.
  If you have to regrip, pause first and regrip quickly.
- **Rotation matters more than translation.** Translation alone never shows a new side.
- **Watch the status bar:** `● REC … drop 0`. If `drop` is ever non-zero, discard the
  take (see 2.8).

Press **R** to stop. Shoot **2–3 takes per object**, varying the free phase. Expect the
first take to be practice.

### 2.8 Check each take before moving on

1. **Lossless:** `recordings/<timestamp>_objfree_<object>_NN/metadata.json` must have
   `"lossless": true`. Otherwise delete the take and reshoot.
2. **Density over time:** run the CaptureGuide §6 snippet. Events should span the
   whole take with no long dead stretches.
3. **Probe (optional):** press **D** (Run Probe) for a quick LK + COLMAP verdict on the
   take. It wasn't designed for this setup (no masks, tuned on orbits), so treat a pass
   as a good sign and a fail as inconclusive.

### 2.9 Session checklist

- [ ] Camera rigid; not touched after setup
- [ ] Black matte backdrop, ≥ 1 m behind; black glove/rod; dark clothes
- [ ] Silence test passes (preview nearly black when still); noise-floor rate noted
- [ ] Optional `objfree_silence` take recorded
- [ ] Focus at mid-volume, aperture stopped down, both **locked**
- [ ] Biases chosen (ev/lit-px @ 2s checked vs. ≥ 5; silence re-checked); values noted
- [ ] `calib` take, including near and far ends of the work volume
- [ ] 2–3 `objfree_<object>_NN` takes per object, following A–E
- [ ] Every take `lossless: true`, events span the whole take

## 3. Pipeline

```
events.h5
  → E2VID frames                       (existing: pipeline/export_e2vid_input.py + rpg_e2vid)
  → object masks                       (new: pixels with recent events, dilated + hole-filled)
  → COLMAP, exhaustive matcher, masks  (poses = virtual camera around a static object)
  → Event-3DGS                         (E2VID intensity + integrated events, warm start)
```

### Steps

1. **Capture** 1 calibration take + 2–3 object takes per §2.
2. **E2VID frames.** Same settings as the lego / Phase 1b runs.
3. **Masks.** For each frame, count events per pixel in a window around the
   frame's timestamp, **blur the count image and threshold it** (a density test, not
   "any event": the 2026-12-08 noise floor fires ~2 % of background pixels per 50 ms,
   §7.2), then keep the largest blob, dilate and fill holes. Optionally compare against
   E2VID intensity. Purpose: stop COLMAP from matching on E2VID's hallucinated
   background and let 3DGS ignore it. The same masks should also gate the events used
   for `images_event` in step 7, or noise integrates into grey static.
4. **Poses (primary): COLMAP exhaustive matching with masks.** Exhaustive matching
   compares every frame with every other, regardless of order. The out-of-order
   revisits that random handling produces become loop closures. Keep sequential
   matching only as a comparison. **Fix the intrinsics from the calib take** (§7.2:
   16 mm lens, ~12° vertical FOV, weak perspective) rather than letting COLMAP refine
   the focal length. Subsample to ~200–300 frames: exhaustive matching is quadratic and
   CPU-only here (~13 min per scene at 238 frames, 01_CaptureDashboard.md §2).
5. **Poses (comparison): LK tracking path** (`pipeline/track_frames.py`), the best path
   so far on real orbit data.
6. **Poses (fallback): IncEventGS.** Expect it to do poorly: its sliding-window tracker
   assumes smooth motion, and it already drifted 72 cm on the smooth lego orbit
   ([26-10-26_Event3DGS_Findings.md](../../wiki/26-10-26_Event3DGS_Findings.md) §7.5).
7. **Reconstruction.** Event-3DGS on the recommended real-capture config (E2VID
   intensity, integrated events as `images_event`, warm start from an intensity-only
   model). Use a black background colour so the void is consistent.
8. **Evaluation.** There is no ground truth for real captures:
   - held-out-view PSNR against E2VID frames, and against integrated frames
   - visual check of novel views, especially sides seen only briefly
   - COLMAP stats: registered / total frames, number of models, mean track length

## 4. Risks and how to tell

| Risk | Symptom | Response |
|---|---|---|
| COLMAP fragments into many models (as in Phase 1b, see [01_CaptureDashboard.md](../log/01_CaptureDashboard.md) §0) | > 1 model, few registered frames | more texture on the object; slower motion; LK path; more revisits |
| Shading changes read as geometry | floaters, colour flicker across views, view-dependent blotches | more diffuse light; matte object; lower SH degree / grayscale (`--gray`) |
| Holder leaks into events | hand/rod in masks and models | black glove/rod; tighten masks |
| Too little rotation | good front, blank back | recapture with deliberate full-coverage rotation |
| Event rate spikes on fast flicks | dropped events | slow down; lower `ERC_RATE_LIMIT_MEV` / raise biases |

## 5. Decision points

- **After step 4:** if exhaustive COLMAP registers most frames into **one** model,
  continue. If not, try steps 5/6 before recapturing.
- **After step 7:** if shading artefacts dominate, run one control take with the light
  **mounted to the object/holder**. If that fixes it, lighting is the limiting factor
  rather than poses.

## 6. Research angle

There is no published event-only method for a rigid object moving freely in front of a
static camera with unknown pose. EventSplat explicitly excludes moving objects. EF-3DGS
needs frames. The closest frame-based analogue is BundleSDF (CVPR 2023, RGB-D handheld
object tracking + reconstruction). If the pipeline above works, the gap is a contribution
in its own right. If it fails on poses, a joint object-pose + 3DGS optimisation (in the
style of IncEventGS, but with a rigid object model and loop closure) is the follow-up.

### References

- IncEventGS — https://arxiv.org/abs/2410.08107
- EventSplat — https://arxiv.org/abs/2412.07293
- EF-3DGS — https://arxiv.org/abs/2410.15392
- Dynamic event Gaussian survey (FastEventDGS, E2EGS) — https://arxiv.org/abs/2611.29920
- Alternatives considered, not chosen:
  - turntable with known poses
  - event photometric stereo: EventPS (CVPR 2024), EventUPS (ICCV 2025)
  - event structured light: ESL (3DV 2021)

## 7. Progress log

### 7.1 Session 2026-12-08: captures

| Take | Length | Events | Mean rate | Biases (±thr, burst) | Notes |
|---|---|---|---|---|---|
| `20261208_180925_calib` | 57 s | 473 M | 8.3 Mev/s | ±5, off | blinking checkerboard on a laptop screen; **pinned at the 10 Mev/s ERC cap** most of the take (on-sensor drops; `lossless` only covers USB). Calibration fine: RMS 0.62 px, 39 views |
| `20261208_181822_flower_01` | 85 s | 200 M | 2.35 Mev/s | ±10, on | |
| `20261208_183150_flower_02` | 81 s | 218 M | 2.70 Mev/s | ±10, on | most events; used first |
| `20261208_183349_flower_03` | 73 s | 167 M | 2.30 Mev/s | ±10, on | |
| `20261208_183609_silence` | 6 s | 2.4 M | 0.40 Mev/s | ±10, on | |

All `lossless: true`, no dropped buffers, no timestamp backsteps. Object: a crocheted
yarn flower on a fuzzy pipe-cleaner stem, held by the stem with a **bare hand**.

Metadata defects (recorder, not data): only flower_01 got the intrinsics written in;
flower_02/03 and silence say `calibrated: false`. `take_label` is empty except on
calib. Use `recordings/20261208_180925_calib/intrinsics.json` as the single source of
intrinsics.

### 7.2 Findings from the raw events

- **Silence: no flicker, no structure.** The rate spectrum (0.5 ms bins) has no peak
  above ~4× median; the count map is uniform. Noise floor **0.43 ev/px/s**: 15–17 % of
  all events in the flower takes. This is what forces the density mask in step 3.
- **Tremor.** All flower takes carry a 10.5 Hz (+21 Hz) rate oscillation, absent from
  silence: physiological hand tremor through the stem. Harmless.
- **Lens: fx ≈ 3365 px ≈ 16 mm**, 21.5° × 12° FOV; the flower is ~80–90 cm away.
  Weak perspective, so structure must come from rotation, and COLMAP must not refine
  the focal length. cy = 308 vs 360 centre: check the calib views covered the bottom
  of the frame.

### 7.3 Step 2–3 on flower_02

E2VID (`E2VID_lightweight`, `--auto_hdr`, default window N = 0.35 × W × H = 322 560
events): **677 frames in 41 s on GPU**, `work/static_flower02/e2vid/frames/`. Frames
are named by the **cumulative event index** at the window's end, so frame
`frame_<end>.png` is exactly `events.h5[end − 322560 : end]` (the export keeps every
event in order).

What the frames show:
- Texture is excellent (yarn loops). E2VID hallucinates a grey background with bright
  ghost blobs where the object just was: masks are needed, as planned.
- **The bare hand is visible** at the stem in many frames (§4 "holder leaks").
- **Scale varies a lot**: some frames the flower fills the whole height and is cropped;
  toward/away motion was larger than §2.3 intends.
- First and last frames are empty (before/after the object).

Mask method, prototyped on 12 frames and **verified visually**: per frame, bincount
events → Gaussian blur σ = 6 px → threshold at **8 × noise**, where noise =
0.43 ev/px/s × window duration → largest connected component → dilate 15 px →
fill holes. Hole fill must **pad by 1 px first**: unpadded, a mask touching the corner
fills the whole frame. Results: tight silhouettes, stem included, hand partly included
where fingers touch the stem, empty frames give empty masks.

`pipeline/event_masks.py` written (by Claude, at your request) and run on all 677
frames in 11 s:

```bash
~/envs/phase1/bin/python -m pipeline.event_masks --input recordings/20261208_183150_flower_02 \
    --frames work/static_flower02/e2vid/frames --out work/static_flower02/masks
```

Result: 6 empty (frames 0, 1, 5 and the last 3), 4 tiny specks (< 2 % area, frames 2–7,
before the object enters), median area 30 % (p5 21 %, p95 45 %), 7 frames > 50 %
(object too close). 619 / 677 touch the border, almost all because the stem leaves the
frame. Per-frame numbers: `masks/mask_stats.json`.

Frame selection rule for step 4: drop area < 0.02, then subsample evenly to ~250.

Next: step 4, COLMAP exhaustive + masks + fixed calib intrinsics.

### 7.4 Step 4: COLMAP on flower_02

New tools:
- `pipeline/prep_static_scene.py`: drops frames with mask area < 0.02, subsamples evenly
  to `--n`, copies frames to `<scene>/images/` and masks to `<scene>/masks/`
  (`<frame>.png.png`), writes `frames.json` (event index, E2VID timestamp, mask area).
- `scripts/run_colmap_static.sh <scene> <intrinsics.json> [exhaustive|sequential]`:
  OPENCV camera, **intrinsics fixed from the calib take** (no focal / principal-point /
  distortion refinement in BA), masks on, guided matching, mapper thresholds as in
  `work/phase1b/run_colmap.sh`. Outputs `db_<matcher>.db`, `sparse_<matcher>/N/`, and
  prints `model_analyzer` stats per model. CPU-only COLMAP (3.12.6 without CUDA).

```bash
~/envs/phase1/bin/python -m pipeline.prep_static_scene --frames work/static_flower02/e2vid/frames \
    --masks work/static_flower02/masks --out work/static_flower02/scene
scripts/run_colmap_static.sh work/static_flower02/scene \
    recordings/20261208_180925_calib/intrinsics.json exhaustive
```

Scene: 677 frames → 667 usable → **250 kept over 77.4 s** (~3.2 fps).

**Result: no model.** Extraction 12 s, matching 2 min, mapper: "No good initial image
pair found". ~2000 SIFT keypoints per frame, but **0 raw matches for the median pair at
every frame gap, adjacent frames included**; 4 of 31 125 pairs reach 15 verified
inliers. Not a COLMAP setting: an OpenCV SIFT control (contrastThreshold 0.01, ~1600
keypoints) on the same pairs gives 15–35 ratio matches and 8–11 RANSAC inliers, which
is chance level, at full and half resolution.

Why: between consecutive E2VID frames (~150 ms) the flower turns ~15°, and E2VID
re-synthesises the fine yarn texture differently each window; only the coarse petal
shapes persist. Same diagnosis as Phase1b-Results §7: descriptors don't repeat across
event windows. Decision point §5 → go to step 5.

### 7.5 Step 5: LK tracking path on flower_02

`pipeline/track_frames.py` gained `--masks <dir>`: seeds corners only inside the object
mask and drops tracks that leave it. Without it, E2VID's static hallucinated
background seeds tracks that all say "nothing moved". `run_colmap_static.sh` gained an
`lk` mode (feature_importer + matches_importer, intrinsics fixed). For `lk`, link the
frames as `<scene>/images`.

| Frames | E2VID window | tracks kept (≥ 3) | mean track len | matches/pair (median) | COLMAP |
|---|---|---|---|---|---|
| 677 | 0.35 ev/px (322 560 ev, ~120 ms) | 5.6 % | 3.65 | 21 | **31 fragments**, largest 86 / 677, track 3.1, reproj 1.19 px |
| 2367 | 0.10 ev/px (92 160 ev, ~35 ms) | 33 % | 7.8 (max 133) | 765 | **9 models**, largest 909, reproj 1.3–1.5 px (below) |

Denser frames are the lever: smaller per-step rotation keeps LK locked on. Lifetime in
*seconds* did not grow (~0.32 s → ~0.23 s mean); what grew is observations per track,
surviving tracks and matches per pair. COLMAP took 36 min (import + verification
4.3 min, mapper ~32 min, CPU).

The 5 large models are **consecutive time segments** that overlap at their ends:

| Model | Frames | Time span | View-direction spread (max) | Track len | Reproj |
|---|---|---|---|---|---|
| 1 | 518 | 3.8–25.5 s | 166° | 6.6 | 1.33 px |
| 0 | 909 | 25.1–56.3 s | 144° | 6.7 | 1.35 px |
| 3 | 168 | 56.3–59.9 s | 26° | 6.8 | 1.46 px |
| 2 | 450 | 59.6–70.2 s | 31° | 8.6 | 1.50 px |
| 4 | 305 | 69.8–78.9 s | 165° | 5.0 | 1.33 px |

(+ four of 10–23 frames.) Shared frames at the seams: 1↔0 20, 0↔3 **3**, 3↔2 17, 2↔4 20.

Internal sanity, per model: camera distance ≈ 10–12 object radii (model 2: 6.7),
rotation step median ~2° per 35 ms frame (≈ 60°/s, plausible hand speed), p95 ≤ 6°,
no points behind cameras. The models look physically right.

### 7.6 Merging the fragments

`colmap model_merger` **fails on every pair**, even with 20 shared frames and the
default 64 px tolerance. Diagnosis:
- Rotations **agree**: per shared frame, R_b^T R_a is constant to median 1–4° (max
  10°). No depth-reversal (bas-relief) ambiguity between fragments. (A first check
  that fitted a similarity to shared camera *centres* reported 60–140° errors; that
  was the fit being ill-conditioned, not the models.)
- Shared cameras form a tight cluster (object-centred capture), so a similarity from
  centres is ill-conditioned; and few points are triangulated in both fragments
  (LK tracks are cut at the seam: 1↔0 has 1038 3D-3D pairs but 22 % inliers, others
  5–37 pairs).

`pipeline/merge_static_models.py` merges with physical constraints instead: rotation
from the shared frames' orientations; scale by normalising every fragment to median
camera-to-object distance 1 (the real camera never moves); translation from the shared
centres. Then `point_triangulator` + `bundle_adjuster` with intrinsics fixed.

```bash
W=work/static_flower02/lk_dense
~/envs/phase1/bin/python -m pipeline.merge_static_models --models $W/sparse_lk/{0,1,2,3,4,5,6,7,8} \
    --database $W/db_lk.db --images $W/images --out $W/merged
```


```bash
W=work/static_flower02
# dense E2VID (run from external/rpg_e2vid)
python run_reconstruction.py -c pretrained/E2VID_lightweight.pth.tar -i $W/events.txt \
    --auto_hdr --use_gpu --num_events_per_pixel 0.1 -o $W/e2vid_dense --dataset_name frames
~/envs/phase1/bin/python -m pipeline.event_masks --input recordings/20261208_183150_flower_02 \
    --frames $W/e2vid_dense/frames --out $W/masks_dense --window 92160
~/envs/phase1/bin/python -m pipeline.track_frames --frames $W/e2vid_dense/frames \
    --masks $W/masks_dense --out $W/lk_dense
ln -sfn ../e2vid_dense/frames $W/lk_dense/images
scripts/run_colmap_static.sh $W/lk_dense recordings/20261208_180925_calib/intrinsics.json lk
```

**Result of v1 (2296 / 2367 frames in one model, 518 k points, track 6.1, reproj
1.45 px).** Seam alignment as logged: rotation deviation median 1–4°, centre residual
2–5 % of camera distance; fragment 8 rejected (17.5°), fragment 7 shares no frames.
Triangulator 12 min + global BA 13 min (101 iterations, cost 0.867 → 0.862 px, cap
reached). **The statistics look fine, but the model is not.**

Test that caught it: project the point cloud into frames across the take and count
the fraction landing inside that frame's object mask (chance = mask area).

| | 3.8–25 s | 25–56 s | 56–60 s | 60–70 s | 70–79 s |
|---|---|---|---|---|---|
| merged model | 43 % | 55 % | 39 % | 30 % | 33 % |
| chance | 24 % | 28 % | 38 % | 37 % | 30 % |
| **fragment alone** (own points, own poses) | **89 %** (frag 1) | **83 %** (frag 0) | | | **89 %** (frag 4) |

So **each fragment is good on its own** (83–89 % vs ~28 % chance) and **the merge
degraded them**: everything after the weak 0↔3 seam (3 shared frames) sits at chance,
and joint re-triangulation smeared even the reference segment. Likely cause: scale.
"Same camera distance in every fragment" is not a safe constraint here: fragment 2's
camera-distance/object-radius ratio is 6.7 against ~11 for the others, i.e. depth is
weakly determined under the 12° FOV and fragments disagree on it.

Lesson: **reprojection error and track length do not detect a bad merge; the
cloud-in-mask test does.** Use it as the gate for any pose result in this setup.

Options for a v2 merge (not done):
1. Fix why tracking breaks at the seams (look at frames around 25.3, 56.3, 59.7, 70 s).
2. Align on 2D evidence: register seam frames of fragment B into fragment A with
   `image_registrator` / PnP on A's 3D points, then fit the similarity from those.
3. Loop closure: match non-adjacent views (revisits) with something more robust than
   SIFT on E2VID, e.g. a learned matcher, to tie the segments together.

Decision for now: continue to step 7 on **fragment 0 alone** (909 frames, 25.1–56.3 s,
144° view spread, cloud-in-mask 83 %) to get the rest of the pipeline working end to end.

### 7.7 Step 7: Event-3DGS on fragment 0

`pipeline/build_splat_scene.py` builds the Event-3DGS scene from a COLMAP model: masks
each E2VID frame (background → black), runs `image_undistorter` (OPENCV → PINHOLE,
1285 × 719), and links `images/`, `sparse/0`, plus `images_event/` and `renders/` →
`images/` (the loader always reads both; for `--gray` without `--event` they're unused).

Stage 1 (intensity only, the warm-start source), lego recipe from
26-10-26_Event3DGS_Findings.md §9, plus `-r 2` and `--data_device cpu` (909 frames ×
3 image sets would crowd the 16 GB GPU):

```bash
W=work/static_flower02
~/envs/phase1/bin/python -m pipeline.build_splat_scene --model $W/lk_dense/sparse_lk/0 \
    --frames $W/e2vid_dense/frames --masks $W/masks_dense --out $W/splat_f0
# from external/Event-3DGS
python train.py -s $W/splat_f0 -m $W/out_f0_gray --gray --holdout 8 -r 2 --data_device cpu \
    --iterations 30000 --save_iterations 7000 30000 --checkpoint_iterations 30000 \
    --test_iterations 7000 15000 30000
```

**Result (4.5 min, 30 k iterations, 197 k init points → 117 k Gaussians).** Training's
own test log: 12.8 / 13.3 / 14.5 dB at 7 k / 15 k / 30 k. Scored separately at -r 2,
114 held-out vs 795 training views (sorted idx % 8 == 0, as `--holdout 8`):

| | full frame | object only (GT > 0) | object only, per-view gain+bias fitted |
|---|---|---|---|
| held-out | 17.89 dB | 14.10 dB | **19.30 dB** |
| train | 18.22 dB | 14.34 dB | 19.36 dB |

Scoring script: scratch `eval_f0.py` (Event-3DGS loader + renderer, `-r 2 --data_device
cpu`, dedups cameras: Event-3DGS lists every camera in both train and test lists, so
naive concatenation double-counts). Not in the repo yet.

What it says:
- **Held-out ≈ train.** The model does not overfit; it can't even fit its training
  views. The limit is inconsistency across the inputs, not lack of views.
- ~~**~5 dB is tone.**~~ **Wrong, see §7.8.** The +5 dB from the per-view gain+bias
  fit is regression dilution (a median fitted gain of 0.28 shrinks a poorly correlated
  render), not a tone mismatch.
- Renders: silhouette and coarse petal folds are right and in the right place in held-out
  views; fine yarn texture is gone (blur), a few dark floaters/streaks, and one extreme
  view renders as a featureless blob. Remaining blur is consistent with pose error
  (~1.3 px reproj on 1280 px) plus E2VID texture not repeating (§7.4).

Next candidates:
1. Stage 2: warm-started `--event` with integrated events (plan §3 step 7). Needs a
   real-data event integrator (leaky integration from `events.h5` at each frame's
   timestamp, masked, undistorted like the frames).
2. Cheaper probe of the tone hypothesis: per-frame gain normalisation of the E2VID
   inputs (e.g. match the object region's mean/std across frames) and retrain stage 1.
3. Pose refinement inside 3DGS (optimise camera poses jointly), if blur persists.

### 7.8 Tone normalisation probe (option 1): rejected

`build_splat_scene.py --normalize`: per frame, gain+bias so the object region has the
median mean (192.1) and std (27.1) over all frames. Per-frame gain p5–p95 was
0.78–1.88, so the inputs did vary. Same stage-1 recipe → `out_f0_norm_gray`.

| Object-only, tone-fitted, held-out | |
|---|---|
| original model vs original GT | 19.30 dB |
| normalised model vs original GT | 19.23 dB |
| normalised model vs normalised GT | 19.06 dB |

No gain. Diagnosis on every 8th view of the original model (scratch `diag_f0.py`):
silhouette IoU 0.86, 6 % of GT object pixels rendered dark; on the overlap, render-GT
**correlation 0.58**, GT std 30.6 vs render std 36.7. The render is not a washed-out
blur (its contrast is higher); its brightness pattern simply doesn't line up with each
frame's. The gain of 0.46 is the correlation: 0.58 × 30.6 / 36.7 ≈ 0.48.

So the limit is **detail that doesn't agree between views**: either pose error or
E2VID re-synthesising texture differently per frame (§7.4). Per-frame tone is not it.

Proposed next probe to separate the two: train on a short run of consecutive frames
(e.g. 100 frames ≈ 3.5 s). Locally the poses are very consistent (tracks are dense
there). If training views still fit poorly → E2VID inconsistency. If they fit well →
global pose error over the 31 s fragment.

### 7.9 100-frame window test: inputs are consistent locally, poses drift globally

`build_splat_scene.py --start 400 --count 100` keeps 100 consecutive images of
fragment 0 (`frame_0088565760` .. `frame_0097689600`, **38.3–42.5 s**) and the 24 204
points seen ≥ 2 times among them. The window is not near-static: view-direction
spread up to 81° from the mean, up to 180° rotation from the first frame (mostly spin
about the stem). Same stage-1 recipe → `out_f0_s100_gray` (training's own test PSNR
21.1 dB vs 14.5 for the full fragment).

Same 100 frames, two models:

| | 100-frame model | full-fragment model |
|---|---|---|
| object-only PSNR, train views (87) | **22.22 dB** | 11.34 dB |
| object-only PSNR, held-out views (13) | **19.64 dB** | 11.38 dB |
| … tone-fitted, held-out | 21.57 dB (gain 0.72) | 17.57 dB (gain 0.18) |
| silhouette IoU | **0.96** | 0.80 |
| render–GT correlation on overlap | **0.85** | 0.57 |
| GT std / render std on overlap | 34.3 / 34.4 | 32.6 / 43.3 |

Reading:
- Over 4 s and up to ~80–180° of rotation, E2VID frames + LK poses are **consistent
  enough to fit**: correlation 0.85, matched contrast, IoU 0.96, and a reasonable fit
  on held-out frames. So E2VID's per-frame texture synthesis is **not** the main limit,
  and neither is lighting moving relative to the object (it changes within this
  window too).
- The full-fragment model fails on exactly these frames (0.57). The inconsistency
  shows up only across the 31 s, so **pose error that accumulates over time (drift)**
  is the main limit. LK tracks live ~0.25 s; there is no long-range constraint
  (loop closure) to stop drift.
- Caveat: held-out frames here sit 35 ms from training neighbours, so held-out is an
  easy interpolation test; the train/held-out gap (22.2 vs 19.6) shows some overfit.

Next options:
1. **Long-range constraints**: match frames that revisit similar views far apart in
   time (the A–E capture script's revisits) and add them to the bundle adjustment as
   loop closures. Needs a matcher that works on E2VID frames (SIFT doesn't, §7.4);
   candidates: a learned matcher, or LK seeded from the 3D model's predicted positions.
2. **Joint pose refinement in 3DGS**: optimise camera poses with the Gaussians. Event-3DGS
   doesn't support it; would need a 3DGS codebase with camera optimisation.
3. **Chunked model**: train on overlapping windows and stitch. Avoids drift but doesn't
   give one consistent object.

### 7.10 Figures for presentation

`docs/figures/26-12-08_StaticCamSplat/`, regenerated by
`work/static_flower02/figures/make_figures.py` (any Python with matplotlib, numpy, opencv,
h5py; not `~/envs/phase1`, which lacks matplotlib) and
`work/static_flower02/figures/render_splats.py` (`~/envs/phase1`, for the splat renders).

| File | Shows |
|---|---|
| `01_pipeline.png` | pipeline diagram with outcomes and dead ends |
| `02_raw_events.png` | raw event snapshots of flower_02 at six times |
| `03_event_rate.png` | event rate of the three flower takes vs the silence noise floor |
| `04_e2vid_and_masks.png` | E2VID frames and their event-density masks |
| `05_sift_vs_lk.png` | correspondences per pair and largest-model size: SIFT vs LK (sparse, dense) |
| `06_fragment_timeline.png` | the five large COLMAP models over time, with shared frames at seams |
| `07_poses_fragment0.png` | fragment 0's 909 virtual-camera poses around the sparse cloud (3D) |
| `08_cloud_in_mask.png` | cloud-in-mask: fragment alone vs merged vs chance |
| `09_reprojection_fragment_vs_merged.png` | sparse points projected with fragment-only vs merged poses |
| `10_splat_renders.png` | held-out E2VID frame vs 909-frame model vs 100-frame model |
| `10b_splat_novel_views.png` | 100-frame model from a camera swung −60°…+60° |
| `11_splat_psnr.png` | object-region PSNR summary of the stage-1 runs |

**New finding from `10b`:** the 100-frame model is plausible only to about ±20° from
a training view; beyond that it breaks into shards, and at −60° almost nothing renders.
It fits its views well (§7.9) but its 3D shape is weak, as expected when depth is
poorly constrained (12° FOV, short baselines). Loop closure should help both drift and
depth, because revisits add wide-baseline constraints.

### 7.11 Loop closure (2026-12-08)

**Finding revisits.** `pipeline/loop_candidates.py` runs LoFTR (kornia, `outdoor` weights,
half resolution, confidence > 0.5, matches inside both masks) on every pair of every
10th dense frame that are ≥ 2 s apart (233 frames, 25 632 pairs), then RANSAC on the
essential matrix (undistorted, 1.5 px). Chance level (unrelated views): 90th percentile
9 inliers, 99th 29.
- 185 pairs ≥ 40 inliers, 54 ≥ 100, max 407. Most are 2–10 s apart.
- 29 pairs are ≥ 10 s apart with ≥ 60 inliers, and they link fragments (f0–f2 14,
  f1–f2 7, f0–f4 5, …). Best long one: 34.2 s ↔ 72.1 s, 183 inliers. Checked by eye:
  the lines land on the same rope strands (`12_loop_closure.png`).

`pipeline/add_loop_matches.py` appends the 115 pairs with ≥ 60 inliers to the LK
features/matches (+27 459 keypoints on 120 frames) → `work/static_flower02/lk_loops/`,
then `scripts/run_colmap_static.sh … lk` (incremental mapper, as before).

**Global SfM tried and rejected.** COLMAP 3.12 has no global mapper; pycolmap 4.2.1
(scratch venv) has GLOMAP (`pycolmap.global_mapping`), intrinsics held fixed. On the
baseline LK database it puts all 2302 frames into **one** model in 7.7 min, but:

| | 3.8–25 s | 25–56 s | 56–60 s | 60–70 s | 70–79 s |
|---|---|---|---|---|---|
| global SfM, cloud-in-mask | 31 % | 32 % | 16 % | 15 % | 20 % |
| chance | 26 % | 27 % | 35 % | 38 % | 28 % |

and its rotations disagree with fragment 0 by a median **41°**. Global SfM first
averages *pairwise* relative rotations; with a 12° FOV (near-orthographic) a two-view
relative pose is ambiguous up to a mirror flip (Necker reversal), and with ~1° between
neighbouring frames the pairwise signal is tiny. Incremental SfM places each new frame
by PnP against 3D points many frames agree on, which avoids that. **Use incremental.**
(`13_global_vs_incremental.png`)

**Result: the incremental mapper with loop matches still fragments** (37 min, 10
models). Cloud-in-mask per model (every 5th frame):

| model | frames | time | in-mask | chance | vs baseline (§7.6) |
|---|---|---|---|---|---|
| 0 | 1040 | 24.4–58.4 s | 76 % (25–56 s: 80 %, 56–60 s: 58 %) | 28 % | f0 had 909 frames, 82 % |
| 1 | 415 | 6.1–24.5 s | 67 % | 27 % | f1 had 89 % |
| 2 | 443 | 59.9–70.4 s | 84 % | 38 % | |
| 4 | 291 | 70.0–78.9 s | 89 % | 29 % | f4 had 89 % |
| 3, 5–9 | 13–90 each | short pieces | 62–98 % | | |

The loop links did not bridge the seams. Model 0 grew past 56 s, but the added frames
are weaker, and the 6–25 s model got worse. 115 loop pairs are too few against
~2 M LK matches for the incremental mapper to merge across seams. **The baseline
fragment 0 remains the best single model**, and it is what §7.12 trains on.
Not tried: registering one fragment's frames into another with `image_registrator`
(§7.6 option 2), or joining fragments at the splat level.

### 7.12 New splat trainer: `pipeline/splat_posopt.py` (2026-12-08)

Own trainer on the installed 3DGS rasterizer (`diff_gaussian_rasterization` in
`~/envs/phase1`; `/external` untouched). Trains directly on undistorted E2VID frames at
640×360, grayscale, SH degree 0. Differences from the Event-3DGS runs:
1. **Silhouette loss**: rendered alpha must be 0 outside the event mask and 1 inside
   its eroded core (12 px); the ring between is free, since masks are dilated. With
   ~144° of views this carves the shape like a visual hull, the depth constraint the
   12° lens doesn't give.
2. **Photometric loss only inside the mask** (0.8 L1 + 0.2 D-SSIM).
3. **Per-frame gain/bias** (learned) for E2VID tone flicker.
4. **Per-frame pose correction** (optional): a small SE(3) per frame, applied by moving
   the Gaussians into the corrected camera frame (the rasterizer has no camera
   gradients, but it has Gaussian-mean/rotation gradients). Smoothness prior between
   neighbouring frames. Held-out frames use the mean correction of their neighbours.
5. Standard densify/prune/opacity reset; 30k iterations ≈ 5 min on the 5080.

Results on fragment 0 (909 frames, held-out every 8th):

| | held-out object PSNR | correlation | silhouette IoU |
|---|---|---|---|
| Event-3DGS full fragment (§7.9) | 11.4 dB | 0.57 | 0.80 |
| Event-3DGS 100-frame window (§7.9) | 19.6 dB | 0.85 | 0.96 |
| **new trainer, no pose correction** | **25.2 dB** | **0.82** | 0.76 |
| **new trainer, + pose correction** | **25.4 dB** | **0.83** | 0.81 |

(IoU definitions differ slightly: here alpha > 0.5 vs the dilated mask.)

Reading:
- **This revises §7.9.** With the same COLMAP poses, the new trainer fits all 909
  frames about as well as Event-3DGS fitted 100. So the full-fragment failure was
  mostly the Event-3DGS training setup, not pose drift. Which part of it (event-based
  loss, its tone handling, no masking of the loss) is not isolated.
- Pose correction helps only a little (+0.2 dB, +0.05 IoU). Learned corrections reach
  3°, so there is some drift, but it is not the limit.
- **Novel views now hold to ±90°** (`15_splat_novel_views.png`): a coherent ball with
  stem that foreshortens correctly; §7.10 had ±20°. The silhouette loss is the likely
  reason (not isolated by an ablation yet).
- Same caveat as §7.9: held-out frames are 35 ms from training neighbours, so held-out
  PSNR measures interpolation; the novel-view renders are the real 3D test.

Outputs: `work/static_flower02/po_f0_posopt/` (`splats.ply` is a standard 3DGS PLY,
opens in any splat viewer; `novel/spin.gif`; `heldout_gt_vs_render.png`),
`po_f0_noposopt/`. Novel views: `python -m pipeline.render_posopt --run <dir>`.

Figures added. `make_figures2.py` makes 12–16; `viz_model.py` (COLMAP model → poses
figure, sparse cloud, turntable, PLY) makes 17–18; `splat_cloud.py` (splat PLY →
Gaussian-centre cloud) makes 19. All are in `work/static_flower02/figures/` and need
a Python with matplotlib + pycolmap (scratch `pcenv`: `uv venv` + `uv pip install
pycolmap numpy opencv-python-headless matplotlib scipy`). Also there: `cim.py`
(cloud-in-mask for any model), `run_global.py` (GLOMAP), `cmp_rot.py`
(rotation/centre agreement between two models).

| File | Shows |
|---|---|
| `12_loop_closure.png` | all 25 632 tested pairs by time, verified revisits; a 38 s-apart LoFTR match |
| `13_global_vs_incremental.png` | cloud-in-mask: incremental fragment vs global SfM vs chance |
| `14_splat_heldout.png` | held-out frames, real vs new-trainer render |
| `15_splat_novel_views.png` | new-trainer splat turned ±90° in yaw and pitch |
| `16_splat_psnr_progression.png` | held-out object PSNR: Event-3DGS runs vs new trainer |
| `17_colmap_poses_fragment0.png` | fragment 0's 909 virtual-camera poses (colour = time) around the sparse cloud |
| `18_colmap_sparse_cloud.png`, `18b_…turntable.gif` | COLMAP sparse cloud (117 k points, track ≥ 4, error < 2 px) |
| `19_splat_gaussian_cloud.png`, `19b_…turntable.gif` | Gaussian centres of the trained splat (opacity > 0.2): a hollow surface shell |
| `20_splat_spin.gif` | the trained splat rendered through a full 360° yaw |

`20_splat_spin.gif` goes all the way round. Checked at 0/120/180/240°: the ball stays
closed and plausible, and the stem swings to the correct side. Only the stem's far end
goes ragged, probably the fingers holding it, which are inside the event masks.
Fragment 0's virtual cameras loop over the object on several axes (`17_…png`): its
widest pair of views is 179° apart and it sees ~36 % of the view sphere (§7.13; the
144° in §7.5 is a different spread measure).

### 7.13 Every fragment trained: view coverage decides 3D quality (2026-12-08)

Same trainer and settings (`splat_posopt.py`, pose correction on, 30k iterations) on
each large COLMAP model. For 59.9–70.4 s the loop-closure model 2 is used (84 %
cloud-in-mask, against 78 % for the baseline model).

View coverage is measured from each run's object-frame viewing directions: the widest
angle between any two views, and the share of a 400-cell Fibonacci sphere that any
view falls in.

| fragment | frames | held-out PSNR | corr | IoU | widest view pair | sphere seen | novel views |
|---|---|---|---|---|---|---|---|
| 3.8–25.5 s (baseline 1) | 518 | 26.3 dB | 0.78 | 0.84 | 180° | 19 % | solid |
| 25.1–56.3 s (baseline 0) | 909 | 25.4 dB | 0.83 | 0.81 | 179° | 36 % | solid |
| 56.3–59.9 s (baseline 3) | 168 | **27.2 dB** | 0.93 | 0.83 | 38° | 2.5 % | **broken** |
| 59.9–70.4 s (loops 2) | 443 | 25.3 dB | 0.88 | 0.87 | 80° | 5 % | **broken** |
| 69.8–78.9 s (baseline 4) | 305 | 27.1 dB | 0.91 | 0.85 | 180° | 21 % | fair |

(`21_all_fragments.png`)

Reading:
- **Held-out PSNR does not measure 3D quality.** The narrow fragments score as high
  as or higher than the good ones, but they turn into streaks and flat cards as soon
  as the object turns away from the training views. With little viewpoint change,
  depth is unconstrained and a "billboard" reproduces every training view, and the
  held-out frames (35 ms from a training frame) can't tell the difference. **Use
  novel views plus view coverage as the gate**, not held-out PSNR.
- Below ~80° of spread / ~5 % of the sphere it breaks. At ≥ 180° and ≥ 19 % it holds.
- For capture: rotate the object over as many axes as possible within each
  continuous stretch; a long stretch of small wobbles is worth little.

