# Vision & Plain-Language Control Plan (Local VLM + SO-101)

Plan for controlling the SO-101 follower arm using an overhead camera and plain-language instructions, running **100% locally** on this host with no external API calls.

## Implementation Status

| Phase | Deliverable | Status |
|---|---|---|
| 0.5 | `scripts/run-vlm.sh` + `scripts/test_vlm.py` (`llama-server` Vulkan `Qwen3-VL-8B-Q6_K` + `BF16 mmproj`) | Implemented & verified |
| 1 | `scripts/camera.py` (1:1 Letter/Legal ArUco mat PDF/PNG, homography calibration, `/dev/video*` auto-discovery) | Implemented & calibrated on `/dev/video10` |
| 2 | `scripts/kinematics.py` + `scripts/primitives.py` (exact URDF 4×4 FK + DLS IK, `Home`-before-release) | Implemented & verified |
| 3 | `scripts/vlm_agent.py` (stateless VLM planner, IK pre-validation, overlays, `--dry-run` / `--execute`) | Implemented & verified |
| 4 | `scripts/vlm_agent.py` (`verify_step`, `run_closed_loop`, bounded retries, `Home` abort recovery) | Implemented & verified |
| 4.5 | Per-step arm-status monitoring (`ArmPrimitives._check_achieved` + `vlm_agent.monitor_step`; wrist-flex limit / pitch analysis in the Vision tab execution history) | Implemented & verified (dry-run) |
| 4.6 | Boundary-based edge grasp + hover re-perception (`vlm_agent.run_regrasp`, `bbox_to_table_mm`, `localize_object`; `kinematics.wrist_roll_for_jaw_direction`) | Implemented & verified (dry-run + live wrist-roll) |
| 5 | `scripts/tracker.py` (`FastObjectTracker`, 30+ FPS CPU tracker) + **Vision** tab in `scripts/arm_webapp.py` | Implemented & verified |

### Current Hardware & Calibration State (Resume Here)

- **Camera:** `PhoneCam` via `v4l2loopback` at `/dev/video10` (`1920×1080`, `YU12`), auto-discovered by `CameraService` in `scripts/camera.py` (falls back to synthetic frames when stream is paused/offline).
- **Mat & Homography:** 1:1 Letter Landscape ArUco mat (`aruco_mat_letter.pdf` / `aruco_mat_legal.pdf` generated via `scripts/camera.py --generate-mat --paper letter|legal`), calibrated into `config/camera.json` (`reproj_error_mm: 0.0`).
- **Kinematics & Grasp Tuning (`config/arm.json` `kinematics` block):**
  - `base_offset_mm: [-44.0, -12.0, 0.0]` (recalibrated 2026-12-15 from a manual grab: the arm base sits at `x=-44` mm, not `-88`, so the FK/IK was reaching ~44 mm too far and saturating `wrist_flex`).
  - `z_floor_mm: -5.0`, `grasp_z_mm: 2.0`, `drop_z_mm: 8.0`, `hover_z_mm: 80.0`, `grasp_pitch_deg: -97.0`, `gripper_open: 92.0`, `gripper_close: 0.0`.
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
  - Add a small CLI test script (`scripts/test_vlm.py`) that sends a 720p desk image to `http://127.0.0.1:8080/v1/chat/completions` and requests strict JSON bounding boxes / `[x, y]` points for named objects.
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
  - Post-action check: after `pick` or `place`, capture a fresh frame and ask Qwen3-VL to return `{status: "done" | "retry" | "abort", reason, adjusted_point?}`.
  - Guardrails: max 2 retries per step, step timeout, immediate halt on contact/overload, safe return to `Home` on abort.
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
  - `kinematics.wrist_roll_for_jaw_direction`: maps a desired in-plane jaw-closing direction to `wrist_roll` from the exact URDF tip frame (`Y(r) = cos(r)·Y0 + sin(r)·X0`), solved in closed form and wrapped into the wrist-roll limits.
  - `vlm_agent.localize_object`: a stateless VLM call that re-observes one object and returns its tight bbox + center, fired while the gripper hovers above it.
  - `vlm_agent.run_regrasp`: open jaws → hover above the plan center → re-observe → replan (recenter on the measured bbox, rotate the wrist across the short axis, validate the span against `gripper_max_span_mm`) → lower with open jaws → close → lift.
  - `pick` steps dispatch to `run_regrasp` when a camera context is supplied (`execute_plan(cam=...)`, `run_closed_loop(regrasp=True)`); the web console's live execute path always supplies one. Without a camera (CLI dry-run, benchmarks), pick falls back to the center-point primitive.
- **Test loop:**
  - Dry-run: `run_regrasp` with a mocked `localize_object` records `regrasp` → `localize` → `grasp_plan` and commands the derived `wrist_roll` (matches `wrist_roll_for_jaw_direction`).
  - Live: hover over a box, confirm the captured hover frame localizes it, then tune `gripper_max_span_mm` / `grasp_open_margin_mm` (`config/arm.json`) to the real jaw span and verify the grasp closes on the two narrow edges.
  - Caveat: an overhead camera may see the gripper occlude the object at hover; if localization fails the step falls back to the plan center with roll 0 (recorded as `regrasp_fallback`).
- **Live result (2026-12-15, staples box):** full edge-grasp succeeded end to end. The VLM quad traced the tilted box (long axis ~56° in mm frame), `wrist_roll_for_jaw_direction` commanded `-111.99°`, and the servo tracked it to **0.08°** error. Post-grasp verification returned `done` (box lifted). Two fixes were required along the way:
  - **Settle:** a `MAX_JOINT_SPEED_DEG_S=40` ramp cap plus `SETTLE_S=0.3` in `ArmPrimitives` cut the wrist settle lag from ~5.4° to ~0.08°.
  - **Occlusion:** an overhead camera cannot see the box once the gripper is directly above it (the VLM traced the whole mat). `run_regrasp` now localizes from the clear view *before* hovering and treats the hover-time result as a validated refinement only (`MAX_PLAUSIBLE_SPAN_MM=80`, `MAX_RECENTER_MM=25`), falling back to the clear view when the hover view is implausible.
  - Residual (non-blocking): `shoulder_lift` tracks ~3° off on the raise. The `wrist_flex` saturation is resolved by `grasp_pitch_deg=-97` (see wrist-flex finding above).
- **Orientation fix (2026-12-15):** the VLM's 4-corner quad over-rotates a nearly-axis-aligned object (~56° mm vs the true ~71°). Orientation is now measured deterministically via `detect_long_axis_deg` (Canny + Hough lines inside the bbox, histogrammed, mapped through the homography), which supersedes the quad's axis. This cut the wrist roll from `-111.99°` to `-97.2°` on the staples box.
- **Grasp sequence (2026-12-15):** the motion is now an explicit `hover → open jaws → lower → close → lift` — `run_regrasp` issues a dedicated `open_gripper` before the descent so the jaws are always opened before lowering, and each sub-step fires an `on_step` hook that captures a fresh camera frame for post-step evaluation.

### Phase 5 (Optional Upgrade): Fast Tracking or Learned Manipulation
- **Moving targets:** Hand Qwen3-VL's initial box to OpenCV CSRT (CPU) or YOLO / SAM 2 tiny (~1–2 GB VRAM) for 30 FPS tracking.
- **Contact-rich / deformable tasks:** Add a wrist camera, record 50–100 language-labeled episodes with `lerobot-record`, and fine-tune **SmolVLA** (~2–4 GB VRAM inference) or **ACT / Diffusion Policy** via LeRobot (using PyTorch ROCm on the RX 9070 or a cloud GPU for training), with Qwen3-VL orchestrating high-level tasks.
