# Vision & Plain-Language Control Plan (Local VLM + SO-101)

Plan for controlling the SO-101 follower arm using an overhead camera and plain-language instructions, running **100% locally** on this host with no external API calls.

## Implementation Status

| Phase | Deliverable | Status |
|---|---|---|
| 0.5 | `scripts/run-vlm.sh` + `scripts/test_vlm.py` (`llama-server` Vulkan `Qwen3-VL-8B-Q6_K` + `BF16 mmproj`) | Implemented & verified |
| 1 | `scripts/camera.py` (1:1 Letter/Legal ArUco mat PDF/PNG, homography calibration, `/dev/video*` auto-discovery) | Implemented & calibrated on `/dev/video10` |
| 2 | `scripts/kinematics.py` + `scripts/primitives.py` (exact URDF 4×4 FK + DLS IK, `Home`-before-release) | Implemented & verified |
| 3 | `scripts/vlm_agent.py` (stateless VLM planner, IK pre-validation, overlays, `--dry-run` / `--execute`) | Implemented & verified |
| 4 | `scripts/vlm_agent.py` (`verify_step`, `execute_closed_loop` / `run_closed_loop`, verification from the observe pose, empty-grasp sensing, bounded retries) | Implemented & verified (dry-run + live arm/camera; live pick-and-place loop pending) |
| 4.5 | Per-step arm-status monitoring (`ArmPrimitives._check_achieved` + `vlm_agent.monitor_step`; wrist-flex limit / pitch analysis in the Vision tab execution history) | Implemented & verified (dry-run) |
| 4.6 | Hover re-perception grasp (`vlm_agent.run_regrasp`, `bbox_to_table_mm`, `localize_object`); wrist roll fixed at `wrist_roll_deg` | Implemented & verified (dry-run + live) |
| 5 | **Vision** tab in `scripts/arm_webapp.py`; `scripts/tracker.py` (`FastObjectTracker`) exists standalone but is not wired into the tab or agent | Tab implemented; tracker not integrated |

### Current Hardware & Calibration State (Resume Here)

- **Camera:** `PhoneCam` via `v4l2loopback` at `/dev/video10` (`1920×1080`, `YU12`), auto-discovered by `CameraService` in `scripts/camera.py` (falls back to synthetic frames when stream is paused/offline).
- **Mat & Homography:** 1:1 Letter Landscape ArUco mat (`aruco_mat_letter.pdf` / `aruco_mat_legal.pdf` generated via `scripts/camera.py --generate-mat --paper letter|legal`), calibrated into `config/camera.json` (`reproj_error_mm: 0.0`).
- **Kinematics & Grasp Tuning (`config/arm.json` `kinematics` block):**
  - `base_offset_mm: [-91.7, -8.1, 0.0]` with `joint_zero_deg: {shoulder_pan: 0.5, shoulder_lift: 1.5, elbow_flex: -0.3}` (2026-12-23: fitted to 11 fingertip positions seen overhead, 1.3 mm rms, before the elbow gears were replaced; the elbow value was then carried over by matching its two end stops, about ±0.5°; the values follow the 2026-12-23 recalibration, with 0° set at hand-held center positions). LeRobot's elbow zero is not the URDF's ([SO-ARM100 #199](https://github.com/TheRobotStudio/SO-ARM100/issues/199)); the earlier offsets `[-68, -29, 0]` and `[-44, -22, 0]` were partly compensating for that. `arm_registration` in `config/camera.json` maps the mat to the arm's frame: fitted 2026-12-23, after the elbow gear swap, to fin tips seen overhead at 8 spots (45° pitch, x 170–260, y ±70 mm), each approached from both sides; checked on 3 spots left out of the fit it is 0.7 mm off on average, 1.5 mm at most. Refit it if the mat moves; **Calibrate ArUco** is enough when only the camera moves. After `_descend`'s correction the arm lands about 2 mm from the target sideways (4.4 at most) and 2 mm in height (5.1 at most); without it 7 and 9 mm. 
  - `limit_margin_deg: 5.0`: planned moves stay 5° inside every calibrated stop, and `Home` sits 9–12° away from the shoulder and elbow stops.
  - `z_floor_mm: -5.0`, `grasp_z_mm: 2.0` and `drop_z_mm: 3.0` (lowest-fingertip heights), `hover_z_mm: 105.0`, `grasp_pitch_deg: -90.0`, `gripper_open: 92.0`, `gripper_close: 7.0`.
  - Tilt: `plan_approach` (`scripts/kinematics.py`) decides for the plan check, `pick`, `place` and placement corrections alike. Beyond `TILT_BEYOND_MM` from the base's turning axis the gripper leans by a fixed 30° or 40° and aims slightly farther out, so the fins hold the object at its middle. A pick and its set-down use the same lean (`min_tilt_deg`): a held object leans with the gripper, and a box picked up from above and set down leaning touched the mat with one edge and tipped over 1 cm too far out.
  - Tall objects: `find_tall` (`scripts/tall_objects.py`) looks for a round rim, its base and the sides between them in the overhead picture; how much larger the rim is drawn gives the height. `plan_front` / `carry_front` (`scripts/front_grip.py`) carry such an object at pitch -30°. `_deepest` drives the TCP as far past the object's centre as palm and gripper camera allow (20 mm for a 37 mm bottle): at 8 mm only the thin fin tips held the bottle and it slipped out forwards during the lift (2026-12-26). It can also swing between the two fins, so it is held above its middle (`HOLD_SHARE`): held too low, it swung 30° over and fell when it was let go. The wide fins turn the bottle square to them, so it leans about 25° outwards when the jaws close; during the first 5 mm of lift the wrist turns to `LEVEL_PITCH_DEG`, which brings it upright. `lean_deg` then measures what is left, and the wrist tilts and rolls to take that out (`_levelled`) before the lean is checked. Live 2026-12-26: a 16 cm bottle carried 6 cm at `SLOW_SCALE` 0.75 and set down 3 mm from its target, lean 4–7° (limit 8°); with the correction 1–4°, and set down 6 mm from its target. `lean_deg` compares where the rim shows with where it would be upright, at 5, 15 and 30 mm of lift, after the carry and before the jaws open.
  - Route: from a folded pose the gripper is raised, turned and opened over the base before the arm reaches out, and folds back the same way (`_unfold`, `home`). An object closer than x = 185 mm lies where the gripper parks at Home. Live 2026-12-23: 5 of 5 stapler picks held at jaw angles 2–92°, x ≈ 207, y −62…+27, set down 2–6 mm from where they were.
- **Web Console Vision Tab (`scripts/arm_webapp.py`):**
  - Two-column layout (`Camera` + `Command` textarea with quick chips) + full-width `Plan` card (ordered step list, targets, execution history, collapsed `Raw JSON` with no scrollbox).
- **Remaining Live Validation:**
  - Re-test live pick-and-place on the blue box with the tuned `grasp_z_mm: 2.0`, `grasp_pitch_deg: -97.0`, and `gripper_close: 0.0` once PhoneCam is streaming on `/dev/video10`, and tune `grasp_z_mm` / `wrist_roll` if needed.
  - **Wrist-flex finding (2026-12-15):** at `grasp_z_mm: 2.0` with `grasp_pitch_deg: -102.0`, IK drove `wrist_flex` to ~104.2° — near its calibrated `+104.7°` limit. A manual grab of the box showed the correct pose: `wrist_flex 73.9°`, `shoulder_lift 34.5°`, `elbow_flex -11.3°`, `pitch -97.2°`. Re-running IK with `pitch -97°` reproduces that pose (`wrist_flex 75.8°`), leaving ~29° of headroom. `grasp_pitch_deg` is now `-97.0`, and the `wrist_flex_offset_deg` workaround is removed.

### Quickstart

1. Generate the 1:1 printable ArUco mat (Letter or Legal, print at 100% / Actual Size):
   ```bash
   .venv/bin/python scripts/camera.py --generate-mat --paper letter
   ```
2. Start the local VLM server and the web console in two terminals:
   ```bash
   scripts/run-vlm.sh
   scripts/run-console.sh
   ```
3. Open **http://127.0.0.1:8765**, switch to the **Vision** tab, click **Calibrate ArUco** (if mat moved), verify `(X, Y)` mm by clicking known table points, then enter a plain-language command (`Ctrl/Cmd+Enter` to plan), inspect the overlay and step list, and use **Dry-run** or **Execute on arm**.

## Hardware & Environment Baseline

- **Arm:** Single SO-101 follower arm (Feetech STS3215 bus servos), calibrated in `config/calibration/follower.json`, driven through `scripts/arm_webapp.py`.
- **GPU:** AMD Radeon RX 9070 XT (Navi 48 / RDNA 4, `gfx1201`), **16 GB VRAM**, 30 GB system RAM, Linux.
- **Camera:** `PhoneCam` (`v4l2loopback` `/dev/video10`, `1920×1080`), mounted overhead over the ArUco mat.

---

## Architecture: Two-Speed Local Stack

```text
[Overhead Camera (640x480 / 720p)] + [Plain-Language Prompt]
                        │
                        ▼
    Slow Brain: Qwen3-VL-8B (Q6_K + BF16 mmproj via llama-server / Vulkan)
    • Stateless per command (fresh context; no KV bloat)
    • Outputs 2D grounded pixel points/boxes + structured JSON step plan
                        │
                        ▼
    Human-in-the-Loop UI Overlay (arm_webapp.py Vision tab)
    • Draws predicted (u, v) crosshairs & step plan on live frame
    • Dry-Run / Approve & Execute / Stop
                        │
                        ▼
    Geometry: ArUco Homography (u, v -> X, Y mm on table plane)
    • Workspace bounds & table-Z safety floor
                        │
                        ▼
    Kinematics: SO-101 URDF FK/IK (so101_new_calib.urdf)
    • Clamped to config/calibration/follower.json & config/arm.json signs
                        │
                        ▼
    Execution: Existing Web Console API (/api/go, /api/home, /api/stop, /api/replays/play)
    • Keeps overload monitor, contact guard, and Home-before-release guarantees
                        │
                        ▼
    Verification: Capture post-action frame -> Qwen3-VL checks success / retries (max 2)
```

### Model & VRAM Budget (16 GB)

Use **`Qwen3-VL-8B-Instruct` at `Q6_K`** paired with an **unquantized `BF16` (or `F16`) `mmproj`** vision encoder:

- **Why `Q6_K` + `BF16 mmproj`:** 4-bit quantization (and quantized vision projectors) degrades 2D pixel grounding and strict JSON output first — even small coordinate drift causes a desktop gripper to miss by centimeters.
- **Runtime:** **`llama-server` (`llama.cpp` with Vulkan)** on the RX 9070 (`gfx1201`). Vulkan works cleanly on RDNA 4 without ROCm kernel issues, exposes a local OpenAI-compatible `/v1/chat/completions` endpoint, and lets us explicitly select both `-m ...Q6_K.gguf` and `--mmproj ...BF16.gguf` with a capped context (`-c 4096`).

| Component | Est. VRAM |
|---|---|
| Qwen3-VL-8B (`Q6_K`) | ~6.7 GB |
| Vision encoder (`mmproj` BF16) | ~1.2 GB |
| KV cache & overhead (stateless, `-c 4096`) | ~1.5–2.0 GB |
| **Total (Brain)** | **~9.5–10.0 GB** |
| **Free headroom** (optional fast tracker / CV) | **~6.0 GB** |

### Two-Speed Principle

1. **Slow Brain (on-demand, ~0.5–2 s/call):** Qwen3-VL runs only when a command is given or to verify a completed step. Frames are capped at **640×480 or 720p**, and conversation history is cleared between commands so image tokens never pile up in KV cache.
2. **Fast State & Reflexes (30+ FPS, deterministic):**
   - **Arm pose:** Read live joint angles from the SO-101 servos and compute gripper `(X, Y, Z)` in milliseconds via Forward Kinematics (FK) — never burn VLM calls to track the arm.
   - **Moving objects (optional later):** Let Qwen3-VL locate an object once, then hand its bounding box to a lightweight tracker (OpenCV CSRT on CPU, or YOLO / SAM 2 tiny in the remaining ~6 GB VRAM).

### Safety Invariants (Non-Negotiable)

- All arm motion goes through `scripts/arm_webapp.py` so joint clamping, overload protection, and contact guard remain active.
- Follow `AGENTS.md`: always move to `Home` and wait for `moving: false` before any torque release; emergency/contact/overload stops remain immediate.
- Keep `elbow_flex` near safe mid-range before lowering `shoulder_lift` (per `README.md` design rule).
- Enforce a hard table-Z floor and workspace cylinder check in the IK/primitive layer before sending `/api/go`.
- Prompt Qwen to target the **base/grasp point** of objects (especially tall items) to reduce single-camera parallax error.

---

## Phased Implementation & Testing Loop

### Phase 0: Hardware & Workspace Prep
- **Deliverables:**
  - Mount 1 fixed overhead USB webcam over the arm's reachable table zone (disable autofocus/auto-exposure drift if supported).
  - Print 4 ArUco markers (`DICT_4X4_50`, IDs `0..3`), tape them to the 4 workspace corners, and measure their `(X, Y)` coordinates in mm relative to the arm base.
  - Verify `/dev/video*` access (`video` group).
- **Test loop:**
  - Grab a 720p test frame with OpenCV.
  - Confirm all 4 markers are sharply detected and unoccluded when the arm is at `Home`.

### Phase 0.5: Local VLM Smoke Test (No Arm Connected)
- **Deliverables:**
  - Set up `llama-server` (`llama.cpp` built with Vulkan) and download `Qwen3-VL-8B-Instruct` (`Q6_K`) + `mmproj` (`BF16`).
  - Add a small CLI test script (`scripts/test_vlm.py`) that sends a 720p desk image to `http://127.0.0.1:8081/v1/chat/completions` and requests strict JSON bounding boxes / `[x, y]` points for named objects.
- **Test loop:**
  - Run against 5–10 desk photos with varied objects.
  - Verify GPU offload (Vulkan active), VRAM ≤ 10.5 GB, latency ~1–3 s, valid JSON parsing, and visually inspect plotted bounding boxes/points on the saved debug images.

### Phase 1: Camera Service & Pixel-to-Table Calibration (No Arm Motion)
- **Deliverables:**
  - `scripts/camera.py`: camera capture, optional lens undistortion, ArUco detection, and homography `H` (`cv2.findHomography`), persisted in `config/camera.json`.
  - Vision tab in `scripts/arm_webapp.py` with live MJPEG/snapshot stream, metric grid overlay, and click-to-read `(X, Y)` mm readout.
- **Test loop:**
  - Place a ruler or 5 known reference marks across the table.
  - Click each mark in the UI and compare predicted `(X, Y)` against measured mm.
  - **Exit criteria:** Error **≤ 5 mm** across the workspace. (If larger, refine marker coordinates or add chessboard intrinsic undistortion.)

### Phase 2: SO-101 FK/IK & Safe Motion Primitives (Click-to-Move, No AI Yet)
- **Deliverables:**
  - `scripts/kinematics.py`: FK and IK using `so101_new_calib.urdf` (`lerobot[kinematics]`/`placo` or `ikpy`), aligned with `config/arm.json` `signs` and `config/calibration/follower.json`.
  - Deterministic primitives calling `arm_webapp.py`:
    - `move_ee(x, y, z, pitch, roll)` (workspace & Z-floor guarded)
    - `hover(x, y, z=70)`
    - `pick(x, y, z_grasp)` (approach high → open → descend → close → lift)
    - `place(x, y, z_drop)`
    - `home()` and `run_replay(name)` (reusing `config/replays.json`)
- **Test loop (graduated safety):**
  1. **Dry-run:** Click a pixel → solve IK → inspect joint targets without moving servos.
  2. **High-hover test:** Click all 4 ArUco corners → arm hovers at `z = +70 mm` → measure/tune base `(X0, Y0, Z0)` offset until gripper tip aligns within ~10 mm.
  3. **Soft-object pick test:** Click a foam block/crumpled paper → run `pick` + `place` → verify clean grasp/release with zero table collision.

### Phase 3: Plain-Language VLM Planner (Human-in-the-Loop)
- **Deliverables:**
  - `scripts/vlm_agent.py`: builds a stateless prompt containing the current 640×480/720p snapshot, current joint state, available primitive schemas (including DUM-E replays), and the user's plain-language command.
  - Prompt box in the Vision tab that renders the VLM's predicted `(u, v)` crosshairs and ordered step plan with **Dry-Run**, **Approve & Execute**, and **Stop** controls.
- **Test loop:**
  - Run a **10–15 prompt dry-run benchmark** (pointing, pick-and-place, relative placement like *"left of the cup"*, expressive gestures like *"wave hello"*) and score pixel grounding + JSON validity before executing on hardware.
  - Execute approved plans on soft tabletop objects; save run artifacts (`frame_before.jpg`, prompt, raw VLM JSON, solved joint targets, pass/fail) to a local log folder for repeatable tuning.

### Phase 4: Closed-Loop Verification & Recovery
- **Deliverables:**
  - Post-action check: after `pick` or `place`, the arm moves through `Home` to the observe pose (`kinematics.observe_pose` in `config/arm.json`: Home's shoulder, forearm raised, tip at FK `(97, -21, 111)` mm, pitch -44°, clear of the mat and the table), a fresh frame goes to Qwen3-VL, which returns `{status: "done" | "retry", reason, adjusted_point?}`, and the arm returns to `Home`. The jaws keep their state throughout, so a held object is not crushed by the `Home` preset's closed gripper. The pose is entered from `Home`, never straight from a table pose, so the arm does not swing up under the camera.
  - Grasp sensing: `close_gripper_force_limited` reports `holding`; jaws that close to within `gripper_empty_max_pct` (3) of `gripper_close` without loading up hold nothing, and the pick is retried whatever the VLM answers (measured in free air: live position 1.1, load 5%).
  - Place check: the VLM only locates the object; the place is done when it lies within `place_tolerance_mm` (25) of the commanded target in table mm. (Asking the VLM whether the object is "at the destination" accepted a stapler 67 mm off target because the instruction's wording loosely fit.)
  - Release: `place` opens the jaws only `gripper_release_pct` (20) past the holding position, over 1 s, instead of snapping to `gripper_open`. Not yet validated live.
  - Clear view for re-localization: when `run_regrasp` looks again, it takes the frame from the observe pose; before, a plan's `hover` step left the gripper over the object and the "clear-view" localization failed.
  - Retries: a failed `pick` is retried at the point where the object was seen (or the same point). A failed `place` re-picks the object where it was seen and places it at the original target; if the object is not seen, the run aborts.
  - The web console executes the plan the user approved (`execute_closed_loop`); it does not re-plan from a new frame. Live runs refuse plans made from the synthetic fallback frame and never localize or verify on it (`CameraService.grab_frame(require_live=True)`).
  - Guardrails: max 2 retries per step; **Stop**, Release, Hold or a jog cancels the running plan before its next move, and an active safety release or contact block refuses further moves (`ArmPrimitives._guard`, `MotionAborted`); the arm returns to `Home` when the task ends (success or verification abort), but not after a stop.
  - **Live check (2026-12-19, PhoneCam):** at `Home` the gripper reaches into the frame up to the mat's near edge; at the observe pose the arm is entirely out of the frame. On the observe frame the pick verifier located the stapler at `(205.7, -37.6)` mm and `localize_object` at `(208.5, -36.8)` mm.
  - **Live pick-and-place (2026-12-19, stapler 41 × 80 mm):** run 1 succeeded end to end (pick at `(203.8, -38.7)`, one place retry with re-pick at `(190.2, 48.4)`), but the stapler finished ~67 mm from the place target, which the old wording-based place check accepted. Runs 2–3 aborted after 3 failed picks each (5 empty closes, 1 hold that dropped the stapler on the lift); grasp sensing flagged every empty close (live position 1.11) and every hold (11.7–12.8 after loosening). Clear-view localization from the observe pose was usable in all 6 attempts.
  - **Open problem — grasp misses:** holds happened at x ≥ 190 mm, empties at x ≤ 178 mm, and a grasp at `(173.9, 36.9)` held but dropped the stapler on the lift. Each miss shoved the stapler 5–31 mm.
  - **SO-101 jaw geometry (from `Simulation/SO101/so101_new_calib.urdf` and its STL meshes in TheRobotStudio/SO-ARM100):** the arm chain in `kinematics.URDF_CHAIN` matches the URDF exactly; the offsets are all in the gripper.
    - The IK tip (`gripper_frame`) is the **fixed jaw's inner face**, not the middle of the jaw gap. The jaws close along `gripper_link` +X (tip-frame −X); `jaw_closing_angle_deg` gives that direction on the table.
    - The fixed fingertip's lowest point is 6.3 mm below the tip. A partly open moving jaw reaches up to ~9.6 mm below the tip at roll 0. So the old `grasp_z_mm: 2` (a tip height) drove the fingers 4–8 mm into the table, which stalled `shoulder_lift` 3° short. `grasp_z_mm` / `drop_z_mm` now set the height of the lowest fingertip (`tip_z_for_fingertip`).
    - The moving jaw pivots 75 mm above the fingertips and 28 mm from the fixed face, so the gap is a V that narrows with height. When closing, it touches an object's **top edge first**.
    - Each finger is ~13 mm wide. The jaws touch at a `gripper` joint angle of −11.5°, and the calibration spans 134.6° over 0–100 %.
  - **Grasp aim since then:** `plan_grasp` puts the fixed jaw `width/2 + grasp_clearance_mm` (6) beside the object's centre. It rolls the wrist so the jaws close across the short axis, and `pick` opens only to `width + 2 × clearance`, which centres the gap on the object. `measure_footprint` takes the object's size and axis from a segmentation of the overhead frame (minimum-area rectangle in table mm), not from the VLM quad. Descending around the stapler no longer moves it.
  - **Arm-to-camera offset (2026-12-19):** a pick pushes the object against the fixed jaw, so the in-grip offset is known. A place error is therefore the arm's own position error. Four radial pick-and-place trials missed by a near-constant (−24, −7) mm. `base_offset_mm` changed from `[-44, -22, 0]` to `[-68, -29, 0]`. Before that, the fixed finger landed on the stapler's edge for some wrist rolls, and those grasps failed.
  - **Results after the offset fix (stapler, 40 mm tall, ~30 × 76 mm):** 16 of 16 picks held, across wrist rolls from −89° to +85°. That covers closing straight toward the base, across it (tangential), and at ±45°. A firmer re-grip (`gripper_regrasp_reverse_pct` 2.5, leaving 14–15% load) did not improve places, so it is back at 1. Places landed within 2–24 mm and 0.5–20° of target. The large misses (17–24 mm, up to 20°) followed wrist-roll changes of about 85–95° between pick and place. The cause is not isolated: it could be the stapler slipping in the grip, or a wrist-roll geometry offset. One end-to-end console run (plan → pick → verify → place → verify) succeeded, with the place verified at 13.9 mm.
  - **Arm pressing on the table on the way back (2026-12-19):** before a large `shoulder_lift` change, `move_joints` centres `elbow_flex` (README design rule). From a hover over the mat, unfolding the elbow on its own drove the fingertips to z ≈ −28 mm, into the table. That centring step now raises `shoulder_lift` together with the elbow, so the fingertips stay ≥ 40 mm up. The `Home` preset leaves the fingertips ~4 mm above the table, so `home(keep_gripper=True)` with an object in the gripper keeps the elbow raised (fingertips ≥ 60 mm).
  - **Load guard and slow mode:** every move polls each joint's `load_pct` (not the gripper's). Three reads in a row above `contact_load_pct` (40) stop the arm. `motion_duration_scale` in `config/arm.json` (0.5: double speed) multiplies the duration of every move; set it to 2 to run at half speed while checking new paths. `LOADED_SPEED_LIMITS` and `MIN_LIFT_SCALE` in `scripts/primitives.py` keep the elbow, shoulder and jaws slower than that. Picks peak at about 35% on the shoulder and elbow, also from the far spot (25 cm).
  - **Placement accuracy:** the arm lands a constant `aim_offset_mm` (`config/arm.json`) beside where it is sent; pick and place subtract it. Refit it after changing `base_offset_mm` or remounting the camera, using low objects: the camera sees a tall one too far from the point below it (4.7% for the 5 cm stapler). After a run with one place step, `scripts/placement.py` looks at the object from above, ignores what its height can explain, and moves it again when it is still more than `place_precision_mm` (2.5) off.
  - **Smooth motion (2026-12-23):** the way down and up is one continuous path (`/api/path`, `scripts/smooth_motion.py`). Droop is corrected while the arm moves, by up to 9° per lifting joint upwards and 3° downwards; beyond that the arm lifts again and the run stops. Live, the path ends within about 3 mm of its target height. Other moves speed up and slow down gently.
  - **Grip (2026-12-23):** the jaws close in one motion and stop at `gripper_load_threshold_pct` (40). The soft fins bend around the stapler, so the jaws reach the end of their travel at about 22% load instead; jaws closing on nothing read about 4%.
  - **One picture per pick (2026-12-23):** the pick uses the outline measured in the picture the plan was made from. In nine runs a second picture agreed with it to 1 mm and 2.5°. The arm takes a new picture only when that outline could not be measured, or when it retries a failed pick. A plan with a pick runs once; after that the console asks for a new plan.
  - **Final run at 1× speed (2026-12-19):** 7 of 7 picks held, with wrist roll from −79° to +82°. Places landed 5–20 mm and 0.3–12.7° from target, and no joint load went above 30%. One console task (plan → pick → verify → place → verify) placed the stapler 5.9 mm from target on the first attempt.
- **Test loop:**
  - Deliberate perturbation tests: nudge target 3 cm before grasp, test empty-grasp detection, give out-of-workspace and ambiguous commands (verify the agent refuses or asks for clarification).
  - Track end-to-end success rate over 10–20 trials; tune grasp Z-offset, camera lighting, and system prompt until reliable.

### Phase 4.5: Per-Step Arm-Status Monitoring & Adjustment Analysis
- **Why:** A live pick-and-place test showed the wrist flexing to its mechanical limit at grasp rather than reaching the requested pitch. Post-step monitoring makes this kind of problem observable instead of guessing from the final pose.
- **Deliverables:**
  - `ArmPrimitives._check_achieved` in `scripts/primitives.py`: after every `/api/go` settles (`wait_idle`), read live joint angles and compare against the commanded targets. Emits per-joint deltas plus warnings when a joint misses its target by > 3° or sits within 3° of a calibrated limit (e.g. `wrist_flex` saturating at `+104.7°`).
  - `vlm_agent.monitor_step` in `scripts/vlm_agent.py`: aggregates the per-move warnings for one plan step, computes the final live FK pose, and appends a `monitor` history entry with `needs_adjustment`, `warnings`, and a plain-language `suggestion` (e.g. "reduce `grasp_pitch_deg`").
  - Vision tab (`scripts/arm_webapp.py`): execution history renders `monitor` entries and per-`go` warnings, color-highlighting steps that need adjustment; the same JSON is persisted in `.vlm_logs/run_*/plan.json`.
- **Deterministic, no VLM cost:** the check is a single `/api/state` read + FK per move — it never burns a VLM call.
- **Test loop:**
  - Dry-run: `monitor` entries appear after every step with `needs_adjustment: false`.
  - Live: run the blue-box pick and confirm the grasp `go` entry flags `wrist_flex near limit` and the `pick` monitor suggests reducing `grasp_pitch_deg`.
  - Tune `grasp_pitch_deg` until the grasp monitor reports "pose reached as commanded" with no wrist-flex warning, then re-run Phase 3/4 benchmarks.

### Phase 4.6: Boundary-Based Edge Grasp & Hover Re-Perception
- **Why:** grabbing at the object's center ignores its geometry. A parallel-jaw gripper is most reliable when it closes across the object's narrow axis ("along the edges"), with the jaws opened before lowering and the target re-observed once the gripper is directly above it.
- **Deliverables:**
  - `vlm_agent.bbox_to_table_mm`: converts the VLM's normalized `[x1,y1,x2,y2]` bounding box through the homography into table-mm corners, then PCA-derives the object's length (long axis), span (narrow axis = its "depth"), refined center, and long/short axis angles.
  - `kinematics.wrist_roll_for_jaw_direction`: maps a desired in-plane jaw-closing direction to `wrist_roll` from the exact URDF tip frame (`Y(r) = cos(r)·Y0 + sin(r)·X0`). **Currently unused:** grasps run at the fixed `wrist_roll_deg` (0), which proved the reliable pick-up orientation; the measured axis is only recorded in the `localize` history entry.
  - `vlm_agent.localize_object`: a stateless VLM call that re-observes one object and returns its tight bbox + center, fired while the gripper hovers above it.
  - `vlm_agent.run_regrasp`: open jaws → hover above the plan center → re-observe → replan (recenter on the measured bbox, validate the span against `gripper_max_span_mm`) → lower with open jaws at `wrist_roll_deg` → force-limited close → lift.
  - `pick` steps dispatch to `run_regrasp` when a camera context is supplied (`execute_plan(cam=...)`, `execute_closed_loop(regrasp=True)`); the web console's execute path always supplies one. Without a camera (CLI dry-run, benchmarks), pick falls back to the center-point primitive.
- **Test loop:**
  - Dry-run: `run_regrasp` with a mocked `localize_object` records `regrasp` → `localize` → `grasp_plan` and descends at `wrist_roll_deg`.
  - Live: hover over a box, confirm the captured hover frame localizes it, then tune `gripper_max_span_mm` (`config/arm.json`) to the real jaw span.
  - Caveat: an overhead camera may see the gripper occlude the object at hover; if localization fails the step falls back to the plan center with roll 0 (recorded as `regrasp_fallback`).
- **Live result (2026-12-15, staples box):** full edge-grasp succeeded end to end. The VLM quad traced the tilted box (long axis ~56° in mm frame), `wrist_roll_for_jaw_direction` commanded `-111.99°`, and the servo tracked it to **0.08°** error. Post-grasp verification returned `done` (box lifted). Two fixes were required along the way:
  - **Settle:** a `MAX_JOINT_SPEED_DEG_S=40` ramp cap plus `SETTLE_S=0.3` in `ArmPrimitives` cut the wrist settle lag from ~5.4° to ~0.08°.
  - **Occlusion:** an overhead camera cannot see the box once the gripper is directly above it (the VLM traced the whole mat). `run_regrasp` now localizes from the clear view *before* hovering and treats the hover-time result as a validated refinement only (`MAX_PLAUSIBLE_SPAN_MM=80`, `MAX_RECENTER_MM=25`), falling back to the clear view when the hover view is implausible.
  - Residual (non-blocking): `shoulder_lift` tracks ~3° off on the raise. The `wrist_flex` saturation is resolved by `grasp_pitch_deg=-97` (see wrist-flex finding above).
- **Orientation fix (2026-12-15):** the VLM's 4-corner quad over-rotates a nearly-axis-aligned object (~56° mm vs the true ~71°). Orientation is now measured deterministically via `detect_long_axis_deg` (Canny + Hough lines inside the bbox, histogrammed, mapped through the homography), which supersedes the quad's axis. This cut the wrist roll from `-111.99°` to `-97.2°` on the staples box.
- **Grasp sequence (2026-12-15):** the motion is now an explicit `hover → open jaws → lower → close → lift` — `run_regrasp` issues a dedicated `open_gripper` before the descent so the jaws are always opened before lowering, and closes with `close_gripper_force_limited`.

### Phase 5 (Optional Upgrade): Fast Tracking or Learned Manipulation
- **Moving targets:** Hand Qwen3-VL's initial box to OpenCV CSRT (CPU) or YOLO / SAM 2 tiny (~1–2 GB VRAM) for 30 FPS tracking.
- **Contact-rich / deformable tasks:** Add a wrist camera, record 50–100 language-labeled episodes with `lerobot-record`, and fine-tune **SmolVLA** (~2–4 GB VRAM inference) or **ACT / Diffusion Policy** via LeRobot (using PyTorch ROCm on the RX 9070 or a cloud GPU for training), with Qwen3-VL orchestrating high-level tasks.
