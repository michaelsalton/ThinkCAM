# Static-Camera Splat: Freely Moving Object, Fixed Camera — Plan

Reconstruct a rigid object as 3DGS from a **stationary** event camera under **stationary**
lighting, while the object is moved by hand in irregular rotations and translations
(side to side, toward and away). No turntable, no known poses.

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
3. **Masks.** For each frame, mark pixels that had events in a window around the
   frame's timestamp, then dilate and fill holes. Optionally compare against E2VID
   intensity. Purpose: stop COLMAP from matching on E2VID's hallucinated background and
   let 3DGS ignore it.
4. **Poses (primary): COLMAP exhaustive matching with masks.** Exhaustive matching
   compares every frame with every other, regardless of order. The out-of-order
   revisits that random handling produces become loop closures. Keep sequential
   matching only as a comparison.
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
