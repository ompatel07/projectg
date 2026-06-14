/*
 *  talk-avatar.js — G's avatar centerpiece on the Talk page.
 *
 *  Phase 1 (this build):
 *    - Three.js scene boots lazily when Talk page first opens
 *    - Loads a VRM model from ui/models/avatar.vrm
 *    - Falls back to a stylised teal placeholder if no model
 *    - Idle loop: gentle breathing on the chest, periodic blinks,
 *      micro head sway
 *    - Render loop pauses when Talk page is not .active
 *
 *  Phase 2 (later — stubs in place):
 *    - setMouthOpen(0..1) animates the 'aa' viseme blendshape;
 *      driven by TTS audio amplitude from the Python side
 *      (Bridge.tts_amplitude signal — to be added).
 *
 *  Phase 3 (later — stubs in place):
 *    - setState(state) maps G's listening/thinking/speaking/idle
 *      into pose + expression blendshapes (happy/sad/etc).
 *
 *  Public API:
 *    window.TalkAvatar = {
 *      start(),                  // begin / resume render loop
 *      pause(),                  // stop RAF, free GPU per-frame cost
 *      setState(s: string),      // 'idle'|'listening'|'thinking'|'speaking'
 *      setMouthOpen(amount),     // 0..1 — viseme 'aa' for lip-sync
 *      isReady(),                // true when init + first model attempt done
 *    };
 *
 *  Resource cost: ~750KB JS gzipped (three + three-vrm) loaded on
 *  page boot via importmap. The render loop only ticks when start()
 *  has been called AND pause() hasn't superseded it, so Talk-page-
 *  absent users pay zero per-frame compute.
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Debug-log gate. Every high-frequency [TalkAvatar*] log goes
// through _dbg() instead of console.log. When window.G_DEBUG_AVATAR
// is true the messages reach the JS console (and get forwarded to
// Python stdout via GPage). When false (the default) they're
// suppressed at the source — cheaper than letting them fire and
// filtering on the Python end. Errors / warnings stay loud via
// console.warn / console.error.
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function _dbg(...args) {
  if (window.G_DEBUG_AVATAR) console.log(...args);
}


// ── Configuration knobs ──────────────────────────────────────────
const MODEL_PATH = "models/avatar.vrm";   // swap by replacing this file

// Camera framing — VRMs typically have feet on the ground plane (y=0)
// and head around y=1.5. We aim slightly above mid-chest for a
// portrait-style frame. Auto-adjusted to the actual head bone once
// the VRM loads.
const CAMERA_INIT_POS    = new THREE.Vector3(0, 1.44, 1.65);
const CAMERA_INIT_TARGET = new THREE.Vector3(0, 1.36, 0);

// Identity colors — match the shell's teal accent for placeholder
// lighting + the placeholder geometry tint.
const ACCENT_HEX = 0x6DE1FF;

// Idle motion tunables. Earlier values were "premium subtle" to a
// fault — invisible at typical canvas size. Bumped 2026-06-04 so
// the motion is actually READABLE: you can see the chest rise,
// see the head sway, see the arms breathe slightly. Still well
// below uncanny / metronome territory.
const BREATHE_HZ        = 0.30;   // ~18 breaths/min — natural resting rate
const BREATHE_AMP_Y     = 0.022;  // metres on chest bone (~2.2cm rise)
const SHOULDER_RISE_AMP = 0.030;  // metres on shoulders, in phase with breath
const SPINE_FLEX_AMP    = 0.012;  // radians, subtle forward/back tilt
// Procedural head animation. Pre-clip era — once VRMA/Mixamo
// clips are loaded these will be the BASE motion that gestures
// layer on top of. Amplitudes chosen to be clearly visible at
// typical canvas size: ~6-9° per axis, well below uncanny.
const HEAD_SWAY_HZ      = 0.18;
const HEAD_SWAY_AMP_Y   = 0.11;   // radians (~6.3°) — readable
const HEAD_TILT_HZ      = 0.11;
const HEAD_TILT_AMP_Z   = 0.055;  // radians (~3.2°)
const HEAD_NOD_HZ       = 0.08;
const HEAD_NOD_AMP_X    = 0.040;  // radians (~2.3°) — pitch / nodding
// Gaze drift — random head target retargeted every 3-7s, smoothly
// interpolated. This is what makes a static avatar feel ALIVE:
// not metronome-rocking, but actually looking around like a
// person noticing things.
const GAZE_LERP_RATE    = 1.6;    // 1/sec
const GAZE_MIN_GAP_S    = 3.0;
const GAZE_MAX_GAP_S    = 7.0;
const GAZE_YAW_RANGE    = 0.20;   // ±11.5° — clearly visible
const GAZE_PITCH_RANGE  = 0.10;   // ±5.7°
const ARM_SWAY_AMP_Z    = 0.040;  // radians (~2.3°)
const HIP_SWAY_HZ       = 0.09;
const HIP_SWAY_AMP_X    = 0.012;  // radians — whole-body micro shift
const BLINK_DURATION_S  = 0.14;
const BLINK_GAP_MIN_S   = 2.6;
const BLINK_GAP_MAX_S   = 5.4;


// ── Module-scoped state ──────────────────────────────────────────
let renderer  = null;
let scene     = null;
let camera    = null;
let clock     = null;
let canvas    = null;
let currentVrm    = null;
let placeholder   = null;
let resizeObserver = null;
// Rest-pose snapshot captured ONCE after applyRestingPose() sets
// arms-down. Every frame, idle motion is applied as a DELTA on top
// of this — previously the code wrote absolute values, which
// silently overwrote the rig's rest position and made breathing /
// head sway disappear into "tiny offset from origin".
let _restPose = null;

let isInitialized = false;
let initFailed    = false;
let isRunning     = false;
let rafHandle     = null;

let blinkNextAt    = 0;   // wall-clock seconds when next blink starts
let blinkActiveT0  = null; // start time of the active blink, null between

// Gaze drift state — see GAZE_* constants above.
let _gazeTargetYaw   = 0;   // radians, eased toward over time
let _gazeTargetPitch = 0;
let _gazeCurrentYaw  = 0;
let _gazeCurrentPitch = 0;
let _gazeNextChangeAt = 0;

// Public state (mirrored from window.TalkAvatar.setX)
const STATE = {
  current:   "idle",
  mouthOpen: 0,           // raw target set by setMouthOpen()
  _mouthSmoothed: 0,      // value actually applied to the viseme,
                          // exponentially eased toward mouthOpen
                          // every frame (asymmetric: opens faster
                          // than it closes — feels natural)
  // Mixer-equivalent: crossfade weight between the idle and
  // talking gesture clips. 0 = pure idle, 1 = pure talking.
  // setState() flips _talkWeightTarget; per-frame logic eases
  // _talkWeight toward that target so transitions blend.
  _talkWeight:       0,
  _talkWeightTarget: 0,
  // Facial expression dispatch. `emotion` is what app.js's
  // sentiment detector pushes us; `currentExpression` is the
  // active profile name (driven by both state AND emotion via
  // setState/setEmotion logic below). _expressionWeights stores
  // the eased per-blendshape values that get pushed each frame.
  emotion:           "neutral",
  currentExpression: "neutral",
  _expressionWeights: {},
};
// Gesture-clip crossfade rate. 1/sec — ~700ms full transition
// from idle to talking and back. AnimationMixer's default
// crossFadeFrom uses similar timing.
const TALK_CROSSFADE_RATE = 1.4;
// Track when crossfade crosses 0.5 so we can log "talking clip
// took over" / "idle clip took over" diagnostics.
let _talkWasDominant = false;

// ── Facial expression dispatch ────────────────────────────────
// Each expression name maps to a weight dict for VRM expression
// presets. Per frame we ease the active weights toward the
// dispatched profile and push them into the VRM expression
// manager. setValue silently no-ops on presets the model lacks,
// so missing blendshapes don't break the dispatch.
//
// Profile intensities are conservative — VRM expression weights
// at 1.0 are usually exaggerated (cartoon-stretched mouths);
// 0.3-0.55 is the sweet spot where it reads as real expression.
// 2026-06-05: weights bumped from ~0.55 to ~0.85. The previous
// values were too quiet to read on screen; the forced 1.0 test
// cycle proved the blendshapes ARE connected, so the fix is
// pushing closer to that. Still below 1.0 to avoid the
// cartoon-stretch look. `relaxed` is a NEW dedicated profile
// used as the speaking-default in detectEmotion (instead of
// 'neutral' which is empty and produces a dead face).
const EXPRESSION_PROFILES = {
  neutral:   {},                                // hard neutral (used outside speaking)
  relaxed:   { relaxed: 0.45, happy: 0.15 },    // soft default during speaking
  happy:     { happy: 0.85, relaxed: 0.20 },
  sad:       { sad: 0.70 },
  surprised: { surprised: 0.85 },
  angry:     { angry: 0.55 },
  // Composite "thinking" — no native VRM preset; built from
  // lookUp (eyes drift up like considering something) +
  // lookLeft (off-axis, more contemplative than staring up) +
  // relaxed brow (the slightly squinty "hmm" look). Combined
  // with the gaze-lock below this gives a recognizable 🤔 face.
  thinking:  { relaxed: 0.40, lookUp: 0.65, lookLeft: 0.28 },
};
// 2026-06-05: easing slowed 3.0 -> 1.8 so expressions actually
// HOLD for the duration of a syllable instead of decaying out
// before the user notices them.
const EMOTION_LERP_RATE = 1.8;   // 1/sec — full transition ~550ms
// Pre-compute the union of every blendshape key any profile
// touches. Per frame we ease ALL of them so a key dropped from
// the new profile fades back to 0 instead of sticking.
const _ALL_EXPRESSION_KEYS = (() => {
  const s = new Set();
  for (const profile of Object.values(EXPRESSION_PROFILES)) {
    for (const k of Object.keys(profile)) s.add(k);
  }
  return Array.from(s);
})();
// Lerp rates per direction. Higher = snappier; lower = laggier.
// Mouth OPENING needs to track the audio crisply or the lip-sync
// drifts late; CLOSING can be slower so syllable endings don't
// look choppy. Units: 1/sec.
const MOUTH_OPEN_RATE  = 24.0;
const MOUTH_CLOSE_RATE = 14.0;


// ── Status overlay (loading / no-model / error messages) ─────────
function setStatusMessage(msg) {
  const el = document.getElementById("avatar-status");
  if (!el) return;
  if (msg) {
    el.textContent = msg;
    el.style.display = "";
  } else {
    el.textContent = "";
    el.style.display = "none";
  }
}


// ── One-time Three.js scene setup ────────────────────────────────
async function init() {
  if (isInitialized || initFailed) return;
  const _initStart = performance.now();
  canvas = document.getElementById("avatar-canvas");
  if (!canvas) {
    console.warn("[TalkAvatar] #avatar-canvas not in DOM — abort init");
    initFailed = true;
    return;
  }
  // Stash the timer so loadAvatar() can log the total when done.
  window.__taInitStart = _initStart;

  // Use CSS-computed canvas size; fall back to a sane default if the
  // page is mid-layout (Talk page may be display:none on first init).
  const w0 = canvas.clientWidth  || 640;
  const h0 = canvas.clientHeight || 480;

  // WebGL context creation can throw if Qt WebEngine has WebGL
  // disabled — historically the case on this app because the
  // shell config disables GPU acceleration for the rest of the
  // UI. We catch that ONCE here: mark initFailed permanently so
  // every subsequent start() call (each Talk-tab visit) is a
  // no-op instead of re-spamming "WebGL context could not be
  // created" forever. Status overlay gets a clear message so the
  // user knows the fix is on the host side (shell.py flags).
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,                  // transparent so the page bg shows
      powerPreference: "high-performance",
      failIfMajorPerformanceCaveat: false,  // accept SwiftShader-class GL
    });
    // ── Tone mapping + color management ──
    // VRMs use MToon (toon shading) which looks washed-out without
    // a proper tone curve. ACES Filmic is the industry standard for
    // skin / character renders — keeps highlights from clipping and
    // gives the shadows real depth. Exposure slightly above 1.0 so
    // the figure pops on a dark page background. outputColorSpace =
    // sRGB so the gamma is right after the tone map.
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
  } catch (err) {
    initFailed = true;
    console.warn("[TalkAvatar] WebGL context creation failed — "
                 + "Talk page disabled for this session:", err);
    // Friendly, non-error wording. If we got here it means the
    // user explicitly opted out via PROJECT_G_NO_WEBGL=1, OR
    // Chromium's auto-fallback couldn't find any working GL
    // backend on this machine. Either way this is a calm
    // explanation, not a fault report.
    setStatusMessage(
      "Avatar paused — WebGL isn't available right now."
    );
    return;
  }
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setSize(w0, h0, false);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(26, w0 / h0, 0.1, 20);
  camera.position.copy(CAMERA_INIT_POS);
  camera.lookAt(CAMERA_INIT_TARGET);

  // ── Lighting rig ──
  // Three-point + kicker. MToon (VRM's toon shader) needs clear
  // directional sources to read as dimensional; weak omni lighting
  // makes it look like a flat sticker. Intensities tuned together
  // with the ACES tone map above (which compresses highlights so
  // we can push the key without clipping).
  //
  // Ambient: hemisphere with a noticeable cool/warm split. Acts as
  // "skylight" — fills the shadow side without erasing it. Keep
  // this MODEST so the directional rig owns the storytelling.
  const ambient = new THREE.HemisphereLight(
    0xc4dff2,   // sky (cool blue-white) — feels like indirect daylight
    0x18202e,   // ground (deep cool grey) — anchors the dark side
    0.55,
  );
  scene.add(ambient);

  // KEY light — primary source. Front-upper-right, warm-white.
  // This is what actually models the face: cheekbones, nose
  // shadow, jaw definition. Bumped from 1.05 to 1.55 because
  // ACES eats some apparent brightness.
  const key = new THREE.DirectionalLight(0xfff6e6, 1.55);
  key.position.set(2.0, 3.2, 2.6);
  scene.add(key);

  // RIM light — teal, behind-and-slightly-left. Defines the
  // silhouette + ties the figure into G's identity palette. Lifted
  // from 0.55 to 0.95 so it actually reads on the hair / shoulder
  // edges instead of being invisible against the dark page.
  const rim = new THREE.DirectionalLight(0x8AEAFF, 0.95);
  rim.position.set(-2.2, 1.8, -1.6);
  scene.add(rim);

  // FILL light — front-lower-left, soft warm. Lifts the shadow
  // side without flattening it. Crucial for MToon: without a fill,
  // shadow areas go solid black and the figure looks half-painted.
  const fill = new THREE.DirectionalLight(0xffe0c2, 0.45);
  fill.position.set(-1.6, 1.0, 2.0);
  scene.add(fill);

  // KICKER — small light from above-back. Catches the top of the
  // hair / shoulders, separates the figure from the dark
  // background. Subtle but the figure looks "stuck on" without it.
  const kicker = new THREE.DirectionalLight(0xb8e8ff, 0.55);
  kicker.position.set(0.4, 3.6, -2.4);
  scene.add(kicker);

  // FRONT FACE BOUNCE — a small extra near the camera that lifts
  // the face out of shadow. Equivalent to a bounce card under the
  // chin in portrait photography.
  const faceBounce = new THREE.DirectionalLight(0xfff4e0, 0.22);
  faceBounce.position.set(0, 1.3, 2.4);
  scene.add(faceBounce);

  clock = new THREE.Clock();

  // Watch the canvas for size changes (window resize, page flexbox
  // reflow when the user navigates between Home / Talk / etc.).
  resizeObserver = new ResizeObserver(handleResize);
  resizeObserver.observe(canvas);
  window.addEventListener("resize", handleResize);

  isInitialized = true;
  setStatusMessage("Loading avatar…");

  // Kick off the model load. Don't await — caller wants start() to
  // be quick. The placeholder appears immediately on failure.
  loadAvatar();
}


async function loadAvatar() {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));

  // Visible status during the heavy phase so user knows work
  // is happening. Cleared as soon as the first frame renders.
  setStatusMessage("Loading avatar…");

  try {
    const t0 = performance.now();
    const gltf = await loader.loadAsync(MODEL_PATH);
    const tLoaded = performance.now();
    _dbg(`[TalkAvatar/perf] VRM file fetched + parsed in `
      + `${(tLoaded - t0).toFixed(0)}ms`);
    const vrm = gltf.userData.vrm;
    if (!vrm) throw new Error("loader returned no userData.vrm");

    // Optimisations recommended by three-vrm: combine skeletons,
    // strip vertex data not used by skinning.
    try { VRMUtils.removeUnnecessaryVertices(vrm.scene); } catch (_) {}
    try { VRMUtils.combineSkeletons(vrm.scene); } catch (_) {}

    // Disable spring bone physics. Per-frame spring physics on
    // a humanoid skeleton (hair / cloth bones) is the single
    // biggest recurring cost in vrm.update(). For an idle/talk
    // avatar at 30fps the lack of bouncing hair is unnoticeable.
    // Re-enable by setting vrm.springBoneManager.disable = false
    // if a model NEEDS the physics for character (long hair,
    // skirts, etc.).
    if (vrm.springBoneManager) {
      try {
        vrm.springBoneManager.joints.forEach(j => { j.weight = 0; });
        _dbg("[TalkAvatar/perf] spring bones disabled "
          + `(${vrm.springBoneManager.joints.size} joints) — `
          + "saves per-frame physics cost");
      } catch (exc) {
        console.warn("[TalkAvatar/perf] couldn't disable spring bones:", exc);
      }
    }

    // VRM models face -Z by convention; rotate to face the camera.
    vrm.scene.rotation.y = Math.PI;

    scene.add(vrm.scene);
    currentVrm = vrm;

    // Apply a natural arms-down resting pose BEFORE the first
    // render — fixes the raw T-pose the rig ships in. This sets
    // bone rotations once; animateIdleVrm() captures them as the
    // baseline and adds idle deltas on top.
    applyRestingPose(vrm);
    _restPose = null;   // will be lazy-captured on the next tick

    // Re-frame the camera on the actual head bone now that the model
    // is in the scene — different VRMs have different head heights.
    reframeOnHead();

    // ── Pre-compile WebGL shaders ──
    // Three.js compiles a material's shader on the first time it
    // gets rendered, NOT on scene.add. On software WebGL
    // (SwiftShader, our setup) shader compile is 50-300ms per
    // unique material — and a VRM typically has 8-15 materials.
    // Pre-compiling here eats that cost ONCE during init,
    // before the user sees the avatar, instead of as a visible
    // stall on the first rendered frame.
    const tCompileStart = performance.now();
    try {
      renderer.compile(scene, camera);
    } catch (exc) {
      console.warn("[TalkAvatar/perf] shader pre-compile threw:", exc);
    }
    const tCompileEnd = performance.now();
    _dbg(`[TalkAvatar/perf] shader pre-compile done in `
      + `${(tCompileEnd - tCompileStart).toFixed(0)}ms`);

    setStatusMessage("");
    _dbg("[TalkAvatar] VRM loaded from", MODEL_PATH);
    if (window.__taInitStart) {
      const total = performance.now() - window.__taInitStart;
      _dbg(`[TalkAvatar/perf] TOTAL init `
        + `${total.toFixed(0)}ms (file+parse + shader compile + setup). `
        + `Subsequent Talk visits will RESUME from cache in <5ms.`);
      window.__taInitStart = null;
    }

    // ── Loud blendshape diagnostic ──
    // Smoking-gun report: which preset / custom expression keys
    // exist on this model. If 'happy' / 'sad' / 'surprised' /
    // 'angry' / 'relaxed' aren't in the list, no code can drive
    // them — the VRM was exported without those presets and
    // we'd need a different model.
    try {
      const em = vrm.expressionManager;
      if (em && em.expressionMap) {
        const names = Object.keys(em.expressionMap);
        const wanted = ["happy", "angry", "sad", "relaxed",
                        "surprised", "neutral",
                        "lookUp", "lookDown", "lookLeft", "lookRight",
                        "blink", "blinkLeft", "blinkRight",
                        "aa", "ih", "ou", "ee", "oh"];
        const have   = wanted.filter(n => names.includes(n));
        const miss   = wanted.filter(n => !names.includes(n));
        console.log("════════════════════════════════════════════");
        _dbg("[TalkAvatar/diag] EXPRESSION REPORT");
        console.log(`  Total expressions on model: ${names.length}`);
        console.log(`  Full name list: ${JSON.stringify(names)}`);
        console.log(`  Presets PRESENT (${have.length}):  ${have.join(", ") || "(none)"}`);
        console.log(`  Presets MISSING (${miss.length}):  ${miss.join(", ") || "(none)"}`);
        console.log("════════════════════════════════════════════");
        if (miss.includes("happy") && miss.includes("sad")) {
          console.warn("[TalkAvatar/diag] HEAD'S UP: model has neither "
            + "'happy' nor 'sad' preset — emotion expressions will be "
            + "no-op. Check if the VRM was exported with expression "
            + "presets enabled, or what the custom blendshape names "
            + "are in the full name list above.");
        }
      } else {
        console.warn("[TalkAvatar/diag] vrm.expressionManager is "
          + "MISSING — model has no expression system at all. "
          + "No code can drive expressions. Need a different VRM.");
      }
      if (vrm.humanoid) {
        const bones = [
          "hips","spine","chest","upperChest","head","neck",
          "leftShoulder","rightShoulder",
          "leftUpperArm","rightUpperArm",
          "leftLowerArm","rightLowerArm",
        ].filter(n => !!vrm.humanoid.getNormalizedBoneNode(n));
        _dbg("[TalkAvatar/diag] available bones:", bones);
      }
    } catch (exc) {
      console.warn("[TalkAvatar/diag] report failed:", exc);
    }

    // ── Forced expression smoke-test ──
    // Sequence through every preset at FULL weight 1.0 for ~1.5s
    // each. If the face visibly changes during the cycle, the
    // blendshape pipeline is healthy and any failure to react
    // later is a WIRING bug. If nothing visible happens during
    // the cycle, the VRM lacks usable expression presets and we
    // need a different model. Suppresses
    // applyEmotionExpressions while running so per-frame easing
    // doesn't fight the forced setValue.
    runOnLoadExpressionTest(vrm);
  } catch (err) {
    console.warn("[TalkAvatar] couldn't load", MODEL_PATH, "—", err.message);
    showPlaceholder();
    setStatusMessage(
      "Drop a VRM file at ui/models/avatar.vrm to display G's avatar."
    );
  }
}


function reframeOnHead() {
  if (!currentVrm || !currentVrm.humanoid) return;
  const head = currentVrm.humanoid.getNormalizedBoneNode("head");
  if (!head) return;
  const hp = new THREE.Vector3();
  head.getWorldPosition(hp);
  // Sit camera slightly below head height, dolly back enough to
  // frame shoulders + face.
  camera.position.set(hp.x, hp.y - 0.05, 1.55);
  camera.lookAt(hp.x, hp.y - 0.02, hp.z);
}


function showPlaceholder() {
  // A stylised teal capsule + faint halo ring stand-in. Same
  // animation hooks as a real VRM (bob + sway) so the page still
  // looks alive without a model.
  const group = new THREE.Group();
  group.name = "PlaceholderAvatar";

  const body = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.16, 0.52, 8, 16),
    new THREE.MeshStandardMaterial({
      color: ACCENT_HEX,
      emissive: 0x123642,
      emissiveIntensity: 0.45,
      metalness: 0.25,
      roughness: 0.55,
      transparent: true,
      opacity: 0.88,
    }),
  );
  body.position.y = 1.18;
  group.add(body);

  // Halo disc behind the body so even on a dark page bg it reads.
  const halo = new THREE.Mesh(
    new THREE.RingGeometry(0.36, 0.42, 64),
    new THREE.MeshBasicMaterial({
      color: ACCENT_HEX,
      transparent: true,
      opacity: 0.10,
      side: THREE.DoubleSide,
    }),
  );
  halo.position.set(0, 1.18, -0.2);
  group.add(halo);

  scene.add(group);
  placeholder = group;
}


// ── Per-frame tick ───────────────────────────────────────────────
// RAF fires at native rate (usually 60+ Hz) — we keep it queued
// so timestamps come in regularly, but actual scene work only
// runs when the frame interval has elapsed. The clock's getDelta
// still measures wall-clock between RENDERED frames so the
// animations stay correctly timed regardless of skipped RAF
// callbacks.
function tick(now) {
  if (!isRunning) return;
  rafHandle = requestAnimationFrame(tick);

  // First call: now is undefined (we kicked tick() from start()
  // without a RAF arg). Treat it as "render immediately".
  const ts = (typeof now === "number") ? now : performance.now();
  if (_lastFrameMs !== 0 && (ts - _lastFrameMs) < FRAME_INTERVAL_MS - 1) {
    return;  // arrived too soon — skip work, wait for next RAF
  }
  _lastFrameMs = ts;

  const dt = clock.getDelta();
  const t  = clock.getElapsedTime();

  if (currentVrm) {
    animateIdleVrm(t, dt);
    currentVrm.update(dt);
  } else if (placeholder) {
    animatePlaceholder(t);
  }

  renderer.render(scene, camera);
}


// Natural resting pose: arms down, slight elbow bend, gentle
// ── Gesture clips (procedural, AnimationMixer-equivalent) ────
// Each clip is a function: clipTime -> bone-name -> { rx, ry, rz }
// (rotation DELTAS from rest, in radians). The crossfade between
// idle and talking is a weighted sum of the two clip outputs,
// applied per-frame in animateIdleVrm AFTER the chest / head /
// neck procedural motion so the arms layer doesn't fight head
// sway or breathing.
//
// Why inline instead of THREE.AnimationMixer: AnimationMixer's
// PropertyBinding looks up bones by name in the scene graph,
// which on a three-vrm normalized humanoid is fragile (the
// normalized bones live in a parallel skeleton). Targeting
// getNormalizedBoneNode() directly — the exact same path that
// already drives breathing visibly — is the failure-mode-free
// path. The math is identical: weighted sum of keyframe outputs.

const IDLE_CLIP_DUR = 4.2;   // seconds — long, slow, settling
const TALK_CLIP_DUR = 3.0;   // seconds — quicker, more energetic

const TWO_PI = Math.PI * 2;

// Idle clip — subtle resting body shifts. Person standing
// relaxed, occasionally settling weight. NOT supposed to be
// noticeable on its own — just enough that the hands aren't
// dead-still. All values are deltas from rest, in radians.
function evaluateIdleClip(t) {
  const p = (t % IDLE_CLIP_DUR) / IDLE_CLIP_DUR;   // 0..1
  const a = TWO_PI * p;
  return {
    leftShoulder:  { rx: Math.sin(a) * 0.018, ry: 0, rz:  0.015 * Math.sin(a + 0.6) },
    rightShoulder: { rx: Math.sin(a + Math.PI) * 0.018, ry: 0, rz: -0.015 * Math.sin(a + 0.6) },
    leftUpperArm:  { rx: 0,           ry: 0, rz:  Math.sin(a + 0.3) * 0.022 },
    rightUpperArm: { rx: 0,           ry: 0, rz: -Math.sin(a + 0.3) * 0.022 },
    leftLowerArm:  { rx: 0,           ry: Math.sin(a * 0.7) * 0.030, rz: 0 },
    rightLowerArm: { rx: 0,           ry: Math.sin(a * 0.7 + Math.PI) * 0.030, rz: 0 },
    hips:          { rx: 0,           ry: Math.sin(a * 0.4) * 0.022, rz: 0 },
  };
}

// Talking clip — more energetic gesture loop. Arms come slightly
// forward (rest pose has them straight down), hands gesture in
// counter-phase like a person making a point. The lower-arm
// pitch swing is the main visual driver — it reads as hands
// punctuating speech.
function evaluateTalkClip(t) {
  const p = (t % TALK_CLIP_DUR) / TALK_CLIP_DUR;
  const a = TWO_PI * p;
  return {
    leftShoulder:  { rx: Math.sin(a) * 0.045, ry: 0, rz:  0.04 + Math.sin(a + 0.4) * 0.025 },
    rightShoulder: { rx: Math.sin(a + Math.PI * 0.7) * 0.045, ry: 0, rz: -0.04 - Math.sin(a + 0.4) * 0.025 },
    // Lift arms slightly from rest (negative rx = arms forward)
    // and add a slow swing
    leftUpperArm:  { rx: -0.22 + Math.sin(a) * 0.08,           ry: 0, rz: -0.10 + Math.sin(a * 0.9 + 0.2) * 0.07 },
    rightUpperArm: { rx: -0.18 + Math.sin(a + Math.PI * 0.5) * 0.08, ry: 0, rz:  0.08 - Math.sin(a * 0.9 + 0.2) * 0.07 },
    // Lower arms — main gesture driver. Elbows bend forward,
    // swing in counter-phase so hands look like they're making
    // points.
    leftLowerArm:  { rx: -0.45 + Math.sin(a * 1.1) * 0.18,      ry: Math.sin(a * 0.7) * 0.06, rz: 0 },
    rightLowerArm: { rx: -0.55 + Math.sin(a * 1.1 + Math.PI * 0.6) * 0.20, ry: Math.sin(a * 0.7 + Math.PI) * 0.06, rz: 0 },
    // Hips weight-shift more aggressively when speaking
    hips:          { rx: 0, ry: Math.sin(a * 0.6) * 0.045, rz: 0 },
  };
}

// Blend two clip outputs by weight and apply to the VRM as
// rotation DELTAS on top of the captured rest pose. Single
// allocation, no garbage per frame.
function applyBlendedClip(h, R, idleOut, talkOut, idleWeight, talkWeight) {
  // Walk the union of bone names by iterating the idle clip's
  // keys (the talk clip has the same key set by design).
  for (const name in idleOut) {
    const bone = h.getNormalizedBoneNode(name);
    if (!bone || !R[name]) continue;
    const idle = idleOut[name];
    const talk = talkOut[name] || idle;   // defensive fallback
    bone.rotation.x = R[name].rx + idle.rx * idleWeight + talk.rx * talkWeight;
    bone.rotation.y = R[name].ry + idle.ry * idleWeight + talk.ry * talkWeight;
    bone.rotation.z = R[name].rz + idle.rz * idleWeight + talk.rz * talkWeight;
  }
}


// ── Forced expression smoke-test ──────────────────────────────
// True while runOnLoadExpressionTest or testExpression is forcing
// a value. Per-frame applyEmotionExpressions returns early so the
// easing logic doesn't fight the forced setValue.
let _forcedExpressionActive = false;

// Sequence each preset through 1.0 weight for 1.5s. If the face
// visibly moves during this run, blendshapes are alive. If not,
// the VRM is the problem (presets missing / not connected).
function runOnLoadExpressionTest(vrm) {
  const em = vrm && vrm.expressionManager;
  if (!em) return;
  const TEST_LIST = ["happy", "surprised", "sad", "angry", "relaxed"];
  let idx = 0;
  _dbg("[TalkAvatar/test] forced expression cycle starting "
    + "— watch the face for the next ~7.5s");
  _forcedExpressionActive = true;
  function next() {
    // Zero everything we just set
    for (const n of TEST_LIST) {
      try { em.setValue(n, 0); } catch (_) {}
    }
    if (idx >= TEST_LIST.length) {
      _forcedExpressionActive = false;
      _dbg("[TalkAvatar/test] forced cycle DONE. "
        + "Did the face move during any preset above? "
        + "yes -> blendshapes work, wiring is the bug. "
        + "no  -> VRM lacks these presets, need a different model.");
      return;
    }
    const name = TEST_LIST[idx];
    try { em.setValue(name, 1.0); } catch (exc) {
      console.warn(`[TalkAvatar/test] setValue(${name}, 1.0) threw:`, exc);
    }
    _dbg(`[TalkAvatar/test]   forcing ${name} = 1.0 for 1.5s`);
    idx += 1;
    setTimeout(next, 1500);
  }
  // Give the renderer a beat to settle before the first force.
  setTimeout(next, 600);
}


// Public probe: poke any expression with any weight for a given
// duration from the JS console:
//
//     window.TalkAvatar.testExpression("happy", 1.0, 3.0)
//
// Suppresses per-frame easing for the duration so you actually
// see the value you asked for.
function testExpression(name, weight, durationS) {
  if (!currentVrm || !currentVrm.expressionManager) {
    console.warn("[TalkAvatar/test] no VRM / expressionManager yet");
    return;
  }
  const em = currentVrm.expressionManager;
  weight    = Number(weight)    || 1.0;
  durationS = Number(durationS) || 2.0;
  _dbg(`[TalkAvatar/test] manual: ${name} = ${weight} for ${durationS}s`);
  _forcedExpressionActive = true;
  try { em.setValue(name, weight); } catch (exc) {
    console.warn("setValue threw:", exc);
  }
  setTimeout(() => {
    try { em.setValue(name, 0); } catch (_) {}
    _forcedExpressionActive = false;
    _dbg(`[TalkAvatar/test] manual: ${name} released`);
  }, durationS * 1000);
}


// ── Per-frame expression apply ────────────────────────────────
// Looks up the active profile (driven by STATE.currentExpression
// which setState/setEmotion writes) and eases each blendshape
// in _ALL_EXPRESSION_KEYS toward the profile target. Keys not
// in the current profile fade back to 0. Blink is handled by a
// separate path (setBlink) — its key isn't in any profile so it
// doesn't get reset here.
// Diagnostic throttle for the per-frame expression log. Logs at
// most ~once per 0.6s when the dominant weight is meaningfully
// above zero — so we can SEE the wiring working in the terminal.
let _exprLogNextAt = 0;

function applyEmotionExpressions(em, dt) {
  // While the forced smoke-test or a manual probe is running,
  // don't touch any blendshapes — the test wants to observe its
  // own setValue, not have it wiped by easing every frame.
  if (_forcedExpressionActive) return;
  if (!em) return;
  const target = EXPRESSION_PROFILES[STATE.currentExpression] || {};
  const step = Math.min(1, dt * EMOTION_LERP_RATE);
  let topKey = null, topVal = 0;
  for (const key of _ALL_EXPRESSION_KEYS) {
    const cur  = STATE._expressionWeights[key] || 0;
    const goal = target[key] || 0;
    const next = cur + (goal - cur) * step;
    STATE._expressionWeights[key] = next;
    try { em.setValue(key, next); } catch (_) {}
    if (next > topVal) { topVal = next; topKey = key; }
  }
  // Periodic visibility log: prove the per-frame apply is actually
  // pushing weights into the model. Logged at ~0.6s cadence when
  // the dominant weight is above 0.05 — so a thinking / happy /
  // surprised face produces a visible trail of lines in the
  // console you can correlate with what the face is doing.
  const now = performance.now();
  if (topVal > 0.05 && now >= _exprLogNextAt) {
    _exprLogNextAt = now + 600;
    _dbg(
      `[TalkAvatar/expr] profile=${STATE.currentExpression}`
      + ` top=${topKey}:${topVal.toFixed(2)}`
      + ` state=${STATE.current} emotion=${STATE.emotion}`,
    );
  }
}


// shoulder droop. Applied ONCE on VRM load — fixes the raw T-pose
// the rig ships in. Values are in radians and tuned for standard
// VRoid-style normalized humanoid bones; positive Z on
// leftUpperArm rotates it downward, negative on the right
// (mirror). If a model's arms end up reversed, flip the signs.
function applyRestingPose(vrm) {
  const h = vrm.humanoid;
  if (!h) return;
  const setRot = (name, x, y, z) => {
    const b = h.getNormalizedBoneNode(name);
    if (!b) return;
    if (x !== undefined) b.rotation.x = x;
    if (y !== undefined) b.rotation.y = y;
    if (z !== undefined) b.rotation.z = z;
  };
  // Arms down (the big visual win — kills the T-pose)
  setRot("leftUpperArm",  0,  0,  1.25);
  setRot("rightUpperArm", 0,  0, -1.25);
  // Slight elbow bend so hands rest near hips, not floating
  setRot("leftLowerArm",  0, -0.10, 0.05);
  setRot("rightLowerArm", 0,  0.10, -0.05);
  // Tiny shoulder droop so shoulders aren't "at attention"
  setRot("leftShoulder",  0, 0, -0.04);
  setRot("rightShoulder", 0, 0,  0.04);
  // Hands relaxed
  setRot("leftHand",  0, 0, 0);
  setRot("rightHand", 0, 0, 0);
}


// Snapshot bone rest position + rotation so per-frame idle
// motion adds DELTAS on top, instead of overwriting the pose.
// Captured lazily on first tick after applyRestingPose() runs so
// the snapshot is the arms-down baseline, not the T-pose.
function captureRestPose(vrm) {
  const h = vrm.humanoid;
  if (!h) return null;
  const names = [
    "chest", "upperChest", "spine", "hips", "neck", "head",
    "leftShoulder", "rightShoulder",
    "leftUpperArm", "rightUpperArm",
    "leftLowerArm", "rightLowerArm",
    "leftHand", "rightHand",
  ];
  const out = {};
  for (const n of names) {
    const b = h.getNormalizedBoneNode(n);
    if (b) out[n] = {
      px: b.position.x, py: b.position.y, pz: b.position.z,
      rx: b.rotation.x, ry: b.rotation.y, rz: b.rotation.z,
    };
  }
  return out;
}


function animateIdleVrm(t, dt) {
  const h = currentVrm.humanoid;
  if (!h) return;
  // Lazy snapshot the rest pose once (after applyRestingPose has
  // run during setupVrm). All per-frame motion below is ADDED to
  // these baselines so the arms-down pose holds and the chest /
  // head don't get yanked to origin every frame.
  if (!_restPose) _restPose = captureRestPose(currentVrm);
  const R = _restPose || {};

  // ── Breathing ── the WHOLE upper body participates: chest
  // rises, shoulders rise with it, spine slight back-flex on
  // inhale. One shared sine wave drives all three so the motion
  // reads as one breath, not three independent twitches.
  const breath = Math.sin(t * 2 * Math.PI * BREATHE_HZ);

  let chestBone = h.getNormalizedBoneNode("chest");      let chestKey = "chest";
  if (!chestBone) { chestBone = h.getNormalizedBoneNode("upperChest"); chestKey = "upperChest"; }
  if (!chestBone) { chestBone = h.getNormalizedBoneNode("spine");      chestKey = "spine"; }
  if (chestBone && R[chestKey]) {
    chestBone.position.y = R[chestKey].py + breath * BREATHE_AMP_Y;
  }

  // Spine very slight back-tilt on inhale → forward on exhale.
  // Negative rotation.x = back-flex in VRM convention.
  const spineBone = h.getNormalizedBoneNode("spine");
  if (spineBone && R.spine) {
    spineBone.rotation.x = R.spine.rx + (-breath) * SPINE_FLEX_AMP;
  }

  // Shoulders rise gently with the breath.
  const lSh = h.getNormalizedBoneNode("leftShoulder");
  if (lSh && R.leftShoulder) {
    lSh.position.y = R.leftShoulder.py + breath * SHOULDER_RISE_AMP;
  }
  const rSh = h.getNormalizedBoneNode("rightShoulder");
  if (rSh && R.rightShoulder) {
    rSh.position.y = R.rightShoulder.py + breath * SHOULDER_RISE_AMP;
  }

  // ── Gaze drift ── pick a new random target every 3-7s and
  // smoothly ease the head toward it. This is the single biggest
  // "alive" effect: instead of metronome-rocking, the avatar
  // actually looks around like a person noticing things.
  //
  // EXCEPT during 'thinking' state: lock the gaze to a
  // contemplative up-and-slightly-side target so the head
  // posture matches the 🤔 face. Resumes random drift when state
  // exits thinking (next retarget happens at the next scheduled
  // _gazeNextChangeAt, which may be immediate if time has
  // passed — a natural "snap out of it" beat).
  if (STATE.current === "thinking") {
    _gazeTargetYaw   = -0.18;   // ~10° off-axis (left, from camera POV)
    _gazeTargetPitch = -0.13;   // ~7.5° up
  } else if (t >= _gazeNextChangeAt) {
    _gazeTargetYaw   = (Math.random() - 0.5) * 2 * GAZE_YAW_RANGE;
    _gazeTargetPitch = (Math.random() - 0.5) * 2 * GAZE_PITCH_RANGE;
    _gazeNextChangeAt = t + GAZE_MIN_GAP_S
      + Math.random() * (GAZE_MAX_GAP_S - GAZE_MIN_GAP_S);
    // Debug breadcrumb so you can verify gaze IS retargeting.
    // Comment out if the log gets noisy.
    _dbg(`[TalkAvatar] gaze ->`
      + ` yaw ${(_gazeTargetYaw * 57.3).toFixed(1)}°`
      + ` pitch ${(_gazeTargetPitch * 57.3).toFixed(1)}°`
      + ` next in ${(_gazeNextChangeAt - t).toFixed(1)}s`);
  }
  const ease = Math.min(1, dt * GAZE_LERP_RATE);
  _gazeCurrentYaw   += (_gazeTargetYaw   - _gazeCurrentYaw)   * ease;
  _gazeCurrentPitch += (_gazeTargetPitch - _gazeCurrentPitch) * ease;

  // ── Head + neck rotation ──
  // Split the motion across head AND neck bones — both contribute
  // to where the avatar "looks". Gaze drift goes on the head
  // (eyes follow head), continuous sine sway adds life on top,
  // tilt + nod are pure sine. Each axis uses a different
  // frequency so the combined motion never reads as a metronome.
  const swayY  = Math.sin(t * 2 * Math.PI * HEAD_SWAY_HZ) * HEAD_SWAY_AMP_Y;
  const swayZ  = Math.sin(t * 2 * Math.PI * HEAD_TILT_HZ) * HEAD_TILT_AMP_Z;
  const swayX  = Math.sin(t * 2 * Math.PI * HEAD_NOD_HZ)  * HEAD_NOD_AMP_X;

  const neck = h.getNormalizedBoneNode("neck");
  if (neck && R.neck) {
    // Neck takes ~30% of the rotation — looks like the whole
    // upper torso turning slightly with the head.
    neck.rotation.y = R.neck.ry + (_gazeCurrentYaw   * 0.3) + swayY * 0.4;
    neck.rotation.x = R.neck.rx + (_gazeCurrentPitch * 0.3) + swayX * 0.3;
    neck.rotation.z = R.neck.rz + swayZ * 0.5;
  }
  const head = h.getNormalizedBoneNode("head");
  if (head && R.head) {
    // Head takes ~70% of the rotation, plus full sway/tilt/nod.
    head.rotation.y = R.head.ry + (_gazeCurrentYaw   * 0.7) + swayY;
    head.rotation.x = R.head.rx + (_gazeCurrentPitch * 0.7) + swayX;
    head.rotation.z = R.head.rz + swayZ;
  }

  // ── Whole-body hip Z-tilt ── slowest layer at the spine
  // level. Hip ry (yaw-shift) is owned by the gesture clips
  // below; the Z-tilt here is a separate "always on" layer.
  const hips = h.getNormalizedBoneNode("hips");
  if (hips && R.hips) {
    hips.rotation.z = R.hips.rz
      + Math.sin(t * 2 * Math.PI * HIP_SWAY_HZ) * HIP_SWAY_AMP_X;
  }

  // ── Gesture clip crossfade (mixer-equivalent) ──
  // Ease _talkWeight toward its target each frame. Same
  // exponential lerp pattern the mouth uses for lip-sync — same
  // perceived "feel" across the avatar.
  const step = Math.min(1, dt * TALK_CROSSFADE_RATE);
  STATE._talkWeight += (STATE._talkWeightTarget - STATE._talkWeight) * step;
  // Dominance flip diagnostic — fires once when the crossfade
  // crosses 0.5, so the user can see in the console that state
  // → gesture wiring is actually firing.
  const nowDominant = STATE._talkWeight > 0.5;
  if (nowDominant !== _talkWasDominant) {
    _talkWasDominant = nowDominant;
    _dbg("[TalkAvatar] gesture clip dominant ->",
                nowDominant ? "TALKING" : "IDLE",
                `(weight=${STATE._talkWeight.toFixed(2)})`);
  }
  // Evaluate both clips and apply a weighted sum to the arms /
  // shoulders / hips-yaw. THIS IS what makes the hands gesture
  // during speech and settle during idle.
  const idleOut = evaluateIdleClip(t);
  const talkOut = evaluateTalkClip(t);
  const idleW   = 1 - STATE._talkWeight;
  const talkW   = STATE._talkWeight;
  applyBlendedClip(h, R, idleOut, talkOut, idleW, talkW);
  // Hips Y (yaw) — the clip system owns this since it's part of
  // the weight-shift gesture. We additively overwrite the rest
  // pose here AFTER the Z-tilt above so both layers compose.
  if (hips && R.hips) {
    const hipY_idle = idleOut.hips ? idleOut.hips.ry : 0;
    const hipY_talk = talkOut.hips ? talkOut.hips.ry : 0;
    hips.rotation.y = R.hips.ry + hipY_idle * idleW + hipY_talk * talkW;
  }

  // Blink — triangular pulse on the 'blink' expression. We pick a
  // random gap, fire the pulse for BLINK_DURATION_S, then schedule
  // the next gap.
  const em = currentVrm.expressionManager;
  if (em) {
    if (blinkActiveT0 === null && t >= blinkNextAt) {
      blinkActiveT0 = t;
    }
    if (blinkActiveT0 !== null) {
      const elapsed = t - blinkActiveT0;
      const half    = BLINK_DURATION_S * 0.5;
      let v;
      if (elapsed < half) {
        v = elapsed / half;        // closing
      } else if (elapsed < BLINK_DURATION_S) {
        v = 1 - (elapsed - half) / half;  // opening
      } else {
        v = 0;
        blinkActiveT0 = null;
        blinkNextAt = t + BLINK_GAP_MIN_S
                      + Math.random() * (BLINK_GAP_MAX_S - BLINK_GAP_MIN_S);
      }
      setBlink(em, v);
    } else {
      setBlink(em, 0);
    }

    // ── Lip-sync (Step 2 live) ──
    // STATE.mouthOpen is updated at ~25 Hz from
    // bridge.tts_amplitude. Per-frame here we ease the SMOOTHED
    // value toward the latest target so the lips don't snap.
    // Asymmetric rate: opens faster than closes so syllable
    // onsets are crisp but the mouth doesn't chatter on the way
    // shut.
    const target = STATE.mouthOpen;
    const rate = (target > STATE._mouthSmoothed)
                  ? MOUTH_OPEN_RATE
                  : MOUTH_CLOSE_RATE;
    const step = Math.min(1, dt * rate);
    STATE._mouthSmoothed += (target - STATE._mouthSmoothed) * step;
    // 'aa' is the open-jaw viseme — the most useful single
    // blendshape for amplitude-driven lip-sync. Future Step
    // 2.5 (full viseme decomposition) would also drive ih / ou /
    // ee / oh by formant analysis.
    em.setValue("aa", STATE._mouthSmoothed);
  }

  // ── Facial expression layer ──
  // Eases the active profile weights into the expression
  // manager. Runs AFTER blink and lip-sync so it doesn't reset
  // them (none of the profiles touch 'blink' or 'aa'). The
  // gaze lock during thinking is handled up in the head/neck
  // block above — this layer drives the BLENDSHAPE side
  // (lookUp / relaxed / happy / etc.).
  applyEmotionExpressions(em, dt);
}


// Some VRMs expose the unified 'blink' preset; others have
// 'blinkLeft' / 'blinkRight' separately; legacy VRM 0.x raw
// exports sometimes keep capitalized 'Blink' / 'Blink_L'.
// Three-vrm v3 normalizes the standard preset names to lowercase,
// but custom expression names with caps survive. We try every
// known variant — unknown names are silently dropped by
// expressionManager, so over-trying is free.
const _BLINK_NAMES = [
  "blink", "blinkLeft", "blinkRight",
  "Blink", "Blink_L", "Blink_R",
];


// ── Frame cap (30 fps) ─────────────────────────────────────────
// VRM avatars don't need more than 30 fps to read as smooth —
// breathing is a 0.3 Hz sine, blinks fire at ~1/3 sec, the
// fastest motion is the lip-sync at 25 Hz (matches the Python-
// side envelope pump rate). Capping the render at 30 cuts the
// per-frame CPU/GPU load roughly in half vs. native 60 fps and
// is the single biggest perf win for SwiftShader-class GL.
//
// Mechanism: requestAnimationFrame still fires at native cadence
// (we need its callback for the timestamp), but actual scene
// updates + draw only happen when at least FRAME_INTERVAL_MS has
// elapsed since the last rendered frame. Any RAF tick that
// arrives sooner is a no-op (effectively skipped).
const TARGET_FPS         = 30;
const FRAME_INTERVAL_MS  = 1000 / TARGET_FPS;
let   _lastFrameMs       = 0;   // timestamp of last RENDERED frame
let   _pausedByVisibility = false;
function setBlink(em, v) {
  for (const n of _BLINK_NAMES) {
    try { em.setValue(n, v); } catch (_) {}
  }
}


function animatePlaceholder(t) {
  if (!placeholder) return;
  // Gentle bob + sway so the canvas obviously isn't frozen.
  placeholder.position.y =
    Math.sin(t * 2 * Math.PI * 0.25) * 0.018;
  placeholder.rotation.y =
    Math.sin(t * 2 * Math.PI * 0.10) * 0.16;
}


// ── Resize ───────────────────────────────────────────────────────
function handleResize() {
  if (!renderer || !camera || !canvas) return;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (w === 0 || h === 0) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}


// ── Public API ───────────────────────────────────────────────────
async function start() {
  // ━━━━━ AVATAR FEATURE FLAG ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // Hard gate. If the inline flag in index.html is false, NO
  // Three.js/WebGL/VRM code runs from this module. The RAF loop
  // never starts; init() is never reached; no GPU context is
  // allocated. To re-enable see the AVATAR FEATURE FLAG block
  // at the top of index.html.
  if (!window.G_AVATAR_ENABLED) {
    _dbg("[TalkAvatar] disabled by flag — start() ignored");
    return;
  }
  // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // Loud lifecycle log — proves on every Talk visit that this is
  // a resume (cached) vs a first-init (expensive). If you see
  // "FIRST INIT" more than once per session, something's
  // resetting the isInitialized flag, which would explain a
  // re-init stall.
  if (!isInitialized && !initFailed) {
    _dbg("[TalkAvatar/lifecycle] FIRST INIT — loading "
      + "Three.js scene + VRM (this is the slow one)");
    await init();
  } else if (isInitialized && !isRunning) {
    _dbg("[TalkAvatar/lifecycle] RESUME — scene cached, "
      + "just restarting RAF (instant)");
  } else if (isRunning) {
    _dbg("[TalkAvatar/lifecycle] already running, no-op");
  }
  if (initFailed) return;
  if (!isRunning) {
    isRunning = true;
    clock.start();
    // Schedule the first blink so the avatar doesn't blink instantly
    // on first frame.
    blinkNextAt = clock.getElapsedTime() + 1.4;
    // Reset the frame timestamp so the very first tick() doesn't
    // get throttled by a stale value from a previous session.
    _lastFrameMs = 0;
    // First gaze retarget fires ~2.5s after start — gives the
    // user a beat to register the avatar's starting pose before
    // the head begins drifting.
    _gazeNextChangeAt = clock.getElapsedTime() + 2.5;
    _gazeTargetYaw = _gazeTargetPitch = 0;
    _gazeCurrentYaw = _gazeCurrentPitch = 0;
    // Gesture mixer reset — start cold on idle clip, no residue
    // from a previous session.
    STATE._talkWeight = 0;
    STATE._talkWeightTarget = (STATE.current === "speaking") ? 1.0 : 0.0;
    _talkWasDominant = false;
    tick();
  }
  // Recompute size in case the page was display:none during init.
  handleResize();
}


function pause() {
  isRunning = false;
  if (rafHandle) {
    cancelAnimationFrame(rafHandle);
    rafHandle = null;
  }
  if (clock) clock.stop();
}


function setState(state) {
  state = (state || "idle").toLowerCase();
  if (!["idle", "listening", "thinking", "speaking", "error"].includes(state)) {
    state = "idle";
  }
  const prev = STATE.current;
  STATE.current = state;

  // Crossfade target — full talking gesture weight on 'speaking',
  // back to 0 on every other state. Per-frame logic in
  // animateIdleVrm eases the actual weight toward this target so
  // the transition isn't a snap.
  STATE._talkWeightTarget = (state === "speaking") ? 1.0 : 0.0;

  // Expression dispatch:
  //  - thinking    -> composite 🤔 face (relaxed + lookUp + lookLeft)
  //  - speaking    -> whatever emotion app.js detected from chunks
  //  - else        -> back to neutral
  // currentExpression drives the per-frame applyEmotionExpressions
  // which eases the actual blendshape weights.
  if (state === "thinking") {
    STATE.currentExpression = "thinking";
  } else if (state === "speaking") {
    STATE.currentExpression = STATE.emotion;
  } else {
    STATE.currentExpression = "neutral";
  }

  if (prev !== state) {
    _dbg(`[TalkAvatar] state ${prev} -> ${state}`
      + ` (talkTarget=${STATE._talkWeightTarget}`
      + `, expression=${STATE.currentExpression})`);
  }
}

// Push G's detected emotional tone in. app.js calls this from
// onResponseChunk as the response streams. We update STATE.emotion
// AND, if we're currently in 'speaking' state, immediately
// re-dispatch the active expression so the face reacts mid-turn
// (don't have to wait for a state change to switch from neutral
// to happy).
function setEmotion(emotion) {
  emotion = (emotion || "neutral").toLowerCase();
  if (!EXPRESSION_PROFILES[emotion]) emotion = "neutral";
  const prev = STATE.emotion;
  STATE.emotion = emotion;
  if (STATE.current === "speaking") {
    STATE.currentExpression = emotion;
  }
  if (prev !== emotion) {
    _dbg(`[TalkAvatar] emotion ${prev} -> ${emotion}`
      + ` (active=${STATE.currentExpression})`);
  }
}


function setMouthOpen(amount) {
  const n = Number(amount);
  STATE.mouthOpen = Math.max(0, Math.min(1, isFinite(n) ? n : 0));
  // Phase 2 (later): wire bridge.tts_amplitude signal to this.
}


function isReady() {
  return isInitialized && !initFailed;
}


// ── Visibility hook ────────────────────────────────────────────
// Pause the render loop when the Qt window is minimized or the
// page is otherwise hidden (e.g. another window covering it on
// some compositors). Saves CPU + GPU while nothing is visible.
// Resumes automatically when the window comes back, IF the loop
// was running before being hidden — so a user on Home page who
// minimizes G doesn't start running the Talk loop on restore.
//
// app.js's onPageChanged still owns the page-switch case (Talk
// → Home pauses, Home → Talk starts). This listener adds the
// minimize-while-on-Talk case on top.
document.addEventListener("visibilitychange", () => {
  // Hard-gate the same as start() — when the avatar is disabled,
  // even a visibility-change event can't bring it back. Without
  // this, a previously-running avatar paused by visibility would
  // try to resume here.
  if (!window.G_AVATAR_ENABLED) return;
  if (document.hidden) {
    if (isRunning) {
      _pausedByVisibility = true;
      pause();
    }
  } else if (_pausedByVisibility) {
    _pausedByVisibility = false;
    start();
  }
});


// ── Export to window ────────────────────────────────────────────
window.TalkAvatar = {
  start,
  pause,
  setState,
  setMouthOpen,
  setEmotion,
  testExpression,   // manual probe from the JS console
  isReady,
};

_dbg("[TalkAvatar] module loaded — call window.TalkAvatar.start() "
            + "from app.js when Talk page becomes active");
