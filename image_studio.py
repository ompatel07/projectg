"""image_studio.py — standalone Nano Banana Pro image generator.

A small Tkinter desktop app that talks to Google Vertex AI's
gemini-3-pro-image-preview model (a.k.a. Nano Banana Pro / Gemini 3
Pro Image) using your existing ADC credentials. Completely separate
from G's main codebase — only imports stdlib + google-genai + PIL.

Run:
    python image_studio.py

UI:
  1. Reference images section — add / remove image refs (thumbnails).
  2. Prompt text box.
  3. Generate button — runs the API call on a worker thread so the
     window stays responsive, shows a spinner while waiting.
  4. View Gallery button — opens a Toplevel showing every image
     previously generated in this output folder.

Behaviour:
  - Saves every generation to GEN_DIR (default ./generated_images)
    as <timestamp>_<short-prompt>.png plus a sidecar .txt with the
    full prompt + reference filenames.
  - Errors surface in the status line; the app never crashes.
  - Uses ADC — no re-auth.

Config — change these if the project / region drift:
    PROJECT_ID  = "project-b2b0a60a-1cad-498d-b36"
    LOCATION    = "us-central1"
    MODEL_ID    = "gemini-3-pro-image-preview"
You can also override via env vars: GENAI_PROJECT, GENAI_LOCATION,
GENAI_MODEL.
"""
from __future__ import annotations

import datetime as _dt
import io
import os
import queue
import re
import sys
import threading
import traceback
from pathlib import Path
from typing import List, Optional, Tuple


# ── Config ─────────────────────────────────────────────────────
PROJECT_ID = os.environ.get(
    "GENAI_PROJECT", "project-b2b0a60a-1cad-498d-b36"
)
# gemini-3-pro-image-preview is served on the GLOBAL endpoint only —
# not us-central1 / us-east1 / any regional location. Hitting a
# regional endpoint returns 404 "model not found". Per Google's docs
# global is the sole supported location for Gemini 3 Pro Image.
LOCATION   = os.environ.get("GENAI_LOCATION", "global")
MODEL_ID   = os.environ.get(
    "GENAI_MODEL", "gemini-3-pro-image-preview"
)
GEN_DIR    = Path(os.environ.get(
    "GENAI_OUTPUT_DIR",
    str(Path(__file__).parent / "generated_images"),
))
GEN_DIR.mkdir(parents=True, exist_ok=True)

THUMB_SIZE   = (96, 96)
RESULT_SIZE  = (640, 640)
GALLERY_SIZE = (160, 160)
GALLERY_COLS = 4

# Nano Banana Pro / gemini-3-pro-image-preview output config.
# image_size values: '1K' (default), '2K', '4K'. 2K is the practical
# sweet spot — sharp detail, no eye-watering wait.
DEFAULT_RESOLUTION   = "2K"
DEFAULT_ASPECT_RATIO = "1:1"
RESOLUTION_CHOICES   = ("1K", "2K", "4K")
ASPECT_CHOICES       = ("1:1", "16:9", "9:16", "4:3", "3:4")


# ── Lazy-import surface ────────────────────────────────────────
# Imports done inside functions so the GUI shows a clean error
# dialog if a package is missing, rather than the script failing
# to start at all.
def _require(modname: str, install_hint: str):
    try:
        return __import__(modname)
    except ImportError:
        raise RuntimeError(
            f"Missing dependency: {modname!r}. Install with: "
            f"{install_hint}"
        )


# ── Tk + PIL (UI essentials) ───────────────────────────────────
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# PIL is hard-required for thumbnails + result display.
try:
    from PIL import Image, ImageTk
except ImportError:
    print("\nERROR: pillow not installed. Install with:")
    print("    pip install pillow\n")
    sys.exit(1)


# ── google-genai client (lazy) ─────────────────────────────────
_genai_client = None
_genai_types  = None
_genai_import_error: Optional[str] = None


def _get_client():
    """Lazily build the Vertex genai client. Returns (client, types
    module) or raises with a humanised error message."""
    global _genai_client, _genai_types, _genai_import_error
    if _genai_client is not None:
        return _genai_client, _genai_types
    if _genai_import_error is not None:
        raise RuntimeError(_genai_import_error)
    try:
        from google import genai as _genai
        from google.genai import types as _genai_types_mod
    except ImportError:
        _genai_import_error = (
            "google-genai not installed. Install with:\n"
            "    pip install google-genai pillow"
        )
        raise RuntimeError(_genai_import_error)
    try:
        _genai_client = _genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION,
        )
        _genai_types = _genai_types_mod
        return _genai_client, _genai_types
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialise Vertex client: "
            f"{exc.__class__.__name__}: {exc}\n"
            f"Confirm ADC is present at "
            f"%APPDATA%\\gcloud\\application_default_credentials.json "
            f"and the project + region are correct."
        )


# ── Generation worker ──────────────────────────────────────────
def _slugify(s: str, max_len: int = 40) -> str:
    """Filesystem-safe short label of the prompt."""
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (s or "").strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s[:max_len] or "image").lower()


def _sniff_image_mime(data: bytes, path_hint: str = "") -> Tuple[str, str]:
    """Detect MIME via PIL (file magic), not just the extension. Some
    files have wrong extensions; the model rejects mismatched MIMEs.
    Returns (mime, format_name). Falls back to extension on PIL
    failure, then defaults to image/png as last resort."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            mapping = {
                "JPEG": "image/jpeg",
                "PNG":  "image/png",
                "WEBP": "image/webp",
                "GIF":  "image/gif",
                "BMP":  "image/bmp",
                "TIFF": "image/tiff",
            }
            if fmt in mapping:
                return mapping[fmt], fmt
    except Exception:
        pass
    low = (path_hint or "").lower()
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg", "JPEG?"
    if low.endswith(".webp"):
        return "image/webp", "WEBP?"
    if low.endswith(".gif"):
        return "image/gif", "GIF?"
    if low.endswith(".png"):
        return "image/png", "PNG?"
    return "image/png", "UNKNOWN"


def _build_image_config(types_mod, resolution: str,
                         aspect_ratio: str):
    """Build the GenerateContentConfig with the image-output knobs
    Nano Banana Pro accepts. SDK signatures drift between releases,
    so we try the most-explicit form first and degrade gracefully."""
    # Most current shape: GenerateContentConfig(image_config=ImageConfig(...))
    try:
        ic_kwargs = {}
        if aspect_ratio:
            ic_kwargs["aspect_ratio"] = aspect_ratio
        if resolution:
            ic_kwargs["image_size"] = resolution
        image_cfg = types_mod.ImageConfig(**ic_kwargs)
        return types_mod.GenerateContentConfig(image_config=image_cfg)
    except Exception as exc:
        print(f"[image_studio] ImageConfig(aspect_ratio={aspect_ratio!r}, "
              f"image_size={resolution!r}) failed: {exc}")
    # Fallback 1: aspect ratio only.
    try:
        image_cfg = types_mod.ImageConfig(aspect_ratio=aspect_ratio)
        return types_mod.GenerateContentConfig(image_config=image_cfg)
    except Exception as exc:
        print(f"[image_studio] aspect-only ImageConfig failed: {exc}")
    # Fallback 2: no image_config at all — let SDK default kick in.
    try:
        return types_mod.GenerateContentConfig()
    except Exception:
        return None


def _make_text_part(types_mod, text: str):
    """Build a text Part across SDK versions."""
    try:
        return types_mod.Part.from_text(text=text)
    except Exception:
        try:
            return types_mod.Part(text=text)
        except Exception:
            return text   # last resort — SDK auto-wraps strings


def _generate_image(prompt: str,
                     refs: List[dict],
                     resolution: str = DEFAULT_RESOLUTION,
                     aspect_ratio: str = DEFAULT_ASPECT_RATIO,
                     ) -> Tuple[bytes, Path, Path, str]:
    """Call Vertex genai with prompt + optional reference images.
    `refs` is a list of dicts: {"path": <abs path>, "label": <role>}.
    Each ref is interleaved with a text Part *immediately before* the
    image Part so the model can bind labels (e.g. IMAGE 1, IMAGE 2,
    or 'scene' / 'subject') to specific images — this is the
    standard pattern for role-based multi-image prompting with
    Gemini image models. Without this binding, multi-ref prompts
    blend the images instead of using them by role.

    Returns (png_bytes, saved_image_path, sidecar_txt_path,
    request_log_text). Raises RuntimeError on any failure. The full
    interleaved structure gets logged to stdout AND saved into the
    sidecar .txt for auditability."""
    client, types = _get_client()

    # ── Build the parts list ───────────────────────────────────
    # Order: <label_1> <image_1> <label_2> <image_2> ... <prompt>
    # The prompt comes LAST so the model reads the labelled refs as
    # context before the instruction that references them by label.
    parts: list = []
    ref_metadata: list = []

    for i, ref in enumerate(refs, start=1):
        p = ref.get("path") or ""
        custom_label = (ref.get("label") or "").strip()
        if custom_label:
            label_line = f"IMAGE {i} ({custom_label}):"
        else:
            label_line = f"IMAGE {i}:"

        try:
            with open(p, "rb") as f:
                data = f.read()
        except Exception as exc:
            raise RuntimeError(
                f"Could not read reference image {p!r}: {exc}"
            )
        mime, fmt_name = _sniff_image_mime(data, p)
        try:
            img_part = types.Part.from_bytes(data=data, mime_type=mime)
        except Exception as exc:
            raise RuntimeError(
                f"Could not build image Part for {p!r}: {exc}"
            )

        # Interleave: label text Part FIRST, then the image Part.
        parts.append(_make_text_part(types, label_line))
        parts.append(img_part)
        ref_metadata.append({
            "index": i,
            "label": label_line,
            "path":  p,
            "mime":  mime,
            "fmt":   fmt_name,
            "bytes": len(data),
        })

    # Prompt LAST.
    parts.append(_make_text_part(types, prompt))

    # ── Build the image-output config ─────────────────────────
    config = _build_image_config(types, resolution, aspect_ratio)

    # ── LOG THE REQUEST ───────────────────────────────────────
    # Show the INTERLEAVED structure so you can see at a glance that
    # each image carries its label *immediately before* it in the
    # contents list — the model binds the label to the next image.
    log = io.StringIO()
    log.write(f"==== REQUEST -> {MODEL_ID} ====\n")
    log.write(f"project:      {PROJECT_ID}\n")
    log.write(f"location:     {LOCATION}\n")
    log.write(f"resolution:   {resolution}\n")
    log.write(f"aspect_ratio: {aspect_ratio}\n")
    log.write(f"config built: {type(config).__name__ if config else 'None'}\n")
    log.write(f"contents ({len(parts)} parts, interleaved label "
              f"+ image, prompt last):\n")
    slot = 0
    if not ref_metadata:
        log.write("  (no reference images attached)\n")
    for m in ref_metadata:
        log.write(f"  [{slot}] text Part — label  | {m['label']}\n")
        slot += 1
        log.write(
            f"  [{slot}] image Part — {m['mime']} ({m['fmt']}), "
            f"{m['bytes']:,} bytes  ←  {m['path']}\n"
        )
        slot += 1
    # Final prompt part.
    prompt_lines = (prompt or "").splitlines() or [""]
    log.write(f"  [{slot}] text Part — prompt ({len(prompt)} chars)\n")
    for line in prompt_lines[:10]:
        log.write(f"              | {line[:140]}\n")
    if len(prompt_lines) > 10:
        log.write(f"              | ... ({len(prompt_lines) - 10} "
                  f"more lines)\n")
    log.write("=" * 50 + "\n")
    request_log = log.getvalue()
    print(request_log, flush=True)

    # ── Call the API ──────────────────────────────────────────
    api_kwargs = {"model": MODEL_ID, "contents": parts}
    if config is not None:
        api_kwargs["config"] = config
    try:
        response = client.models.generate_content(**api_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Vertex API call failed: "
            f"{exc.__class__.__name__}: {exc}"
        )

    # ── Locate the image bytes in the response ────────────────
    png_bytes: Optional[bytes] = None
    text_back: list = []
    try:
        candidates = response.candidates or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            if content is None:
                continue
            for part in (content.parts or []):
                inline = getattr(part, "inline_data", None)
                if inline is not None and getattr(inline, "data", None):
                    png_bytes = inline.data
                    break
                if getattr(part, "text", None):
                    text_back.append(part.text)
            if png_bytes is not None:
                break
    except Exception as exc:
        raise RuntimeError(f"Could not parse response shape: {exc}")

    if png_bytes is None:
        joined = "\n".join(text_back)[:600]
        raise RuntimeError(
            "Model returned no image. "
            + (f"Model said: {joined!r}" if joined else
               "Empty response (possible safety filter or bad prompt).")
        )

    # ── Save to disk ──────────────────────────────────────────
    ts = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    slug = _slugify(prompt)
    out_path = GEN_DIR / f"{ts}_{slug}.png"
    side_path = GEN_DIR / f"{ts}_{slug}.txt"
    try:
        out_path.write_bytes(png_bytes)
        refs_block = (
            "\n".join(
                f"- {m['label']}  {m['path']} "
                f"({m['mime']}, {m['bytes']:,} B)"
                for m in ref_metadata
            ) or "(none)"
        )
        side_path.write_text(
            "prompt:\n" + prompt + "\n\n"
            "references (labelled, interleaved before each image):\n"
            + refs_block
            + f"\n\nmodel:        {MODEL_ID}\n"
            + f"project:      {PROJECT_ID}\n"
            + f"location:     {LOCATION}\n"
            + f"resolution:   {resolution}\n"
            + f"aspect_ratio: {aspect_ratio}\n"
            + f"timestamp:    {ts}\n\n"
            + request_log,
            encoding="utf-8",
        )
    except Exception as exc:
        raise RuntimeError(f"Could not save image: {exc}")

    return png_bytes, out_path, side_path, request_log


# ── Main window ────────────────────────────────────────────────
class ImageStudio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Nano Banana Pro — Image Studio")
        self.geometry("900x800")
        self.minsize(700, 600)

        # State
        # Each ref is {"path": <abs path>, "label": <role text>}.
        # Labels are bound to images at prompt-build time via
        # interleaving — see _generate_image.
        self._refs: List[dict] = []
        self._ref_thumb_imgs: List[ImageTk.PhotoImage] = []  # keep refs
        self._ref_label_vars: List[tk.StringVar] = []        # ditto
        self._result_img: Optional[ImageTk.PhotoImage] = None
        self._busy = False
        self._result_queue: queue.Queue = queue.Queue()

        self._build_ui()
        self._poll_result()

    def _build_ui(self):
        # Top: prompt
        prompt_frame = ttk.LabelFrame(self, text="Prompt")
        prompt_frame.pack(fill="x", padx=12, pady=(12, 6))
        self.prompt_text = tk.Text(prompt_frame, height=4, wrap="word",
                                    font=("Segoe UI", 11))
        self.prompt_text.pack(fill="x", padx=8, pady=8)

        # Reference images section
        ref_frame = ttk.LabelFrame(
            self,
            text=("Reference images (each gets a role label — IMAGE 1, "
                  "IMAGE 2, … — interleaved before its image part)"),
        )
        ref_frame.pack(fill="x", padx=12, pady=6)
        btn_row = ttk.Frame(ref_frame)
        btn_row.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Button(btn_row, text="+ Add reference image",
                   command=self._add_ref).pack(side="left")
        ttk.Button(btn_row, text="Clear all",
                   command=self._clear_refs).pack(side="left", padx=8)
        hint = ttk.Label(
            btn_row,
            text=("Tip: label each ref (e.g. scene / subject / "
                  "style), then write the prompt referring to "
                  "'IMAGE 1' and 'IMAGE 2'."),
            foreground="#666",
        )
        hint.pack(side="left", padx=12)
        self._ref_strip = ttk.Frame(ref_frame)
        self._ref_strip.pack(fill="x", padx=8, pady=(4, 8))
        self._refresh_ref_strip()

        # Output settings row — resolution + aspect ratio.
        opts_frame = ttk.Frame(self)
        opts_frame.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(opts_frame, text="Resolution:").pack(side="left")
        self.res_var = tk.StringVar(value=DEFAULT_RESOLUTION)
        self.res_combo = ttk.Combobox(
            opts_frame, textvariable=self.res_var,
            values=list(RESOLUTION_CHOICES),
            state="readonly", width=5,
        )
        self.res_combo.pack(side="left", padx=(4, 16))
        ttk.Label(opts_frame, text="Aspect ratio:").pack(side="left")
        self.aspect_var = tk.StringVar(value=DEFAULT_ASPECT_RATIO)
        self.aspect_combo = ttk.Combobox(
            opts_frame, textvariable=self.aspect_var,
            values=list(ASPECT_CHOICES),
            state="readonly", width=6,
        )
        self.aspect_combo.pack(side="left", padx=4)

        # Action row
        action_frame = ttk.Frame(self)
        action_frame.pack(fill="x", padx=12, pady=6)
        self.generate_btn = ttk.Button(
            action_frame, text="Generate", command=self._on_generate,
        )
        self.generate_btn.pack(side="left")
        ttk.Button(action_frame, text="View gallery",
                   command=self._open_gallery).pack(side="left", padx=8)
        self.status_lbl = ttk.Label(action_frame, text="Ready.",
                                     foreground="#444")
        self.status_lbl.pack(side="left", padx=12)
        self.progress = ttk.Progressbar(
            action_frame, mode="indeterminate", length=180,
        )
        # Pack only when busy.

        # Result area
        result_frame = ttk.LabelFrame(self, text="Result")
        result_frame.pack(fill="both", expand=True, padx=12, pady=(6, 12))
        self._result_canvas = tk.Canvas(
            result_frame, bg="#1e1e1e", highlightthickness=0,
        )
        self._result_canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self._result_canvas.create_text(
            10, 10, anchor="nw",
            text="No image yet. Type a prompt and hit Generate.",
            fill="#888", font=("Segoe UI", 10),
        )
        self._result_path: Optional[Path] = None
        self._result_canvas.bind(
            "<Double-Button-1>", lambda e: self._open_saved(self._result_path),
        )

        # Footer
        footer = ttk.Label(
            self,
            text=(f"Model: {MODEL_ID}  •  Project: {PROJECT_ID}  •  "
                  f"Region: {LOCATION}  •  Saved to: {GEN_DIR}"),
            foreground="#888",
        )
        footer.pack(fill="x", padx=12, pady=(0, 8))

    # ── Reference image handling ──────────────────────────────
    def _snapshot_labels(self):
        """Pull current text from the StringVars back into _refs so
        edits survive a re-render of the strip."""
        for ref, var in zip(self._refs, self._ref_label_vars):
            try:
                ref["label"] = var.get().strip()
            except Exception:
                pass

    def _add_ref(self):
        if self._busy:
            return
        self._snapshot_labels()
        paths = filedialog.askopenfilenames(
            title="Pick reference image(s)",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.webp *.gif"),
                ("All files", "*.*"),
            ],
        )
        existing = {r.get("path") for r in self._refs}
        for p in paths:
            if p and p not in existing:
                self._refs.append({"path": p, "label": ""})
                existing.add(p)
        self._refresh_ref_strip()

    def _clear_refs(self):
        if self._busy:
            return
        self._refs.clear()
        self._refresh_ref_strip()

    def _remove_ref(self, idx: int):
        if self._busy or not (0 <= idx < len(self._refs)):
            return
        self._snapshot_labels()
        del self._refs[idx]
        self._refresh_ref_strip()

    def _refresh_ref_strip(self):
        for child in self._ref_strip.winfo_children():
            child.destroy()
        self._ref_thumb_imgs.clear()
        self._ref_label_vars.clear()
        if not self._refs:
            ttk.Label(self._ref_strip,
                      text="(no reference images added)",
                      foreground="#888").pack(side="left", padx=4)
            return
        for i, ref in enumerate(self._refs):
            p = ref.get("path") or ""
            try:
                im = Image.open(p)
                im.thumbnail(THUMB_SIZE)
                photo = ImageTk.PhotoImage(im)
                self._ref_thumb_imgs.append(photo)
            except Exception:
                photo = None
            cell = ttk.Frame(self._ref_strip,
                              borderwidth=1, relief="solid")
            cell.pack(side="left", padx=4, pady=4)
            ttk.Label(cell, text=f"IMAGE {i + 1}",
                      foreground="#666").pack(pady=(2, 0))
            if photo is not None:
                tk.Label(cell, image=photo).pack()
            else:
                tk.Label(cell, text=Path(p).name,
                          width=12).pack(padx=6, pady=20)
            # Role label entry — bound to a StringVar we'll read back
            # in _on_generate. Placeholder hints at common labels.
            var = tk.StringVar(value=ref.get("label", ""))
            self._ref_label_vars.append(var)
            entry = ttk.Entry(cell, textvariable=var, width=14)
            entry.pack(pady=(2, 2), padx=2)
            self._add_placeholder(entry, var, "label (scene, subject…)")
            ttk.Button(cell, text="×", width=2,
                       command=lambda idx=i: self._remove_ref(idx)
                       ).pack(pady=(0, 4))

    def _add_placeholder(self, entry: ttk.Entry,
                          var: tk.StringVar, placeholder: str):
        """Greyed-out placeholder for ttk.Entry — focus-in clears,
        focus-out restores if still empty."""
        def _set_placeholder():
            if not var.get().strip():
                entry.delete(0, "end")
                entry.insert(0, placeholder)
                entry.configure(foreground="#888")
        def _focus_in(_e):
            if entry.get() == placeholder:
                entry.delete(0, "end")
                entry.configure(foreground="black")
        def _focus_out(_e):
            if not entry.get().strip():
                _set_placeholder()
        entry.bind("<FocusIn>", _focus_in)
        entry.bind("<FocusOut>", _focus_out)
        _set_placeholder()

    # ── Generate flow ─────────────────────────────────────────
    def _on_generate(self):
        if self._busy:
            return
        prompt = self.prompt_text.get("1.0", "end").strip()
        if not prompt:
            self._set_status("Type a prompt first.", error=True)
            return
        # Sync the latest label entry text back into self._refs.
        self._snapshot_labels()
        # Strip the placeholder string out — it leaks through if the
        # user added a ref and never clicked into the label field.
        refs_payload = []
        for ref in self._refs:
            label = (ref.get("label") or "").strip()
            if label.startswith("label (") and label.endswith("…)"):
                label = ""
            refs_payload.append({
                "path":  ref.get("path") or "",
                "label": label,
            })
        resolution   = self.res_var.get() or DEFAULT_RESOLUTION
        aspect_ratio = self.aspect_var.get() or DEFAULT_ASPECT_RATIO
        self._set_busy(True)
        n_refs = len(refs_payload)
        self._set_status(
            f"Generating @ {resolution} ({aspect_ratio}) — "
            f"{n_refs} ref image(s)…"
        )
        thread = threading.Thread(
            target=self._worker_generate,
            args=(prompt, refs_payload, resolution, aspect_ratio),
            daemon=True,
        )
        thread.start()

    def _worker_generate(self, prompt: str, refs: List[dict],
                          resolution: str, aspect_ratio: str):
        """Runs on a worker thread — no Tk calls here. Pushes the
        result into _result_queue; the main thread picks it up."""
        try:
            png_bytes, out_path, side_path, request_log = _generate_image(
                prompt, refs,
                resolution=resolution, aspect_ratio=aspect_ratio,
            )
            self._result_queue.put(
                ("ok", png_bytes, out_path, side_path, request_log)
            )
        except Exception as exc:
            tb = traceback.format_exc()
            self._result_queue.put(("err", str(exc), tb))

    def _poll_result(self):
        """Main-thread poller — drains the worker queue."""
        try:
            while True:
                item = self._result_queue.get_nowait()
                kind = item[0]
                if kind == "ok":
                    # New tuple shape: ("ok", png, out_path, side_path,
                    # request_log). Tolerate older 4-tuple in case
                    # something else still emits it.
                    if len(item) >= 5:
                        _, png_bytes, out_path, _side, _log = item
                    else:
                        _, png_bytes, out_path, _side = item
                    self._on_generated(png_bytes, out_path)
                elif kind == "err":
                    _, msg, _tb = item
                    self._on_generation_failed(msg)
        except queue.Empty:
            pass
        self.after(100, self._poll_result)

    def _on_generated(self, png_bytes: bytes, out_path: Path):
        try:
            im = Image.open(io.BytesIO(png_bytes))
            im.thumbnail(RESULT_SIZE)
            photo = ImageTk.PhotoImage(im)
            self._result_img = photo
            self._result_canvas.delete("all")
            cw = max(self._result_canvas.winfo_width(), 1)
            ch = max(self._result_canvas.winfo_height(), 1)
            self._result_canvas.create_image(
                cw // 2, ch // 2, image=photo, anchor="center",
            )
            self._result_path = out_path
            self._set_status(f"Saved → {out_path.name} "
                             f"(double-click image to open)")
        except Exception as exc:
            self._set_status(f"Generated but failed to display: {exc}",
                              error=True)
        self._set_busy(False)

    def _on_generation_failed(self, msg: str):
        self._set_status(f"FAILED: {msg}", error=True)
        self._set_busy(False)
        # Also pop the full error in a dialog so it's not truncated.
        messagebox.showerror("Generation failed", msg)

    # ── UI helpers ────────────────────────────────────────────
    def _set_busy(self, busy: bool):
        self._busy = busy
        if busy:
            self.generate_btn.state(["disabled"])
            self.progress.pack(side="left", padx=8)
            self.progress.start(12)
        else:
            self.generate_btn.state(["!disabled"])
            self.progress.stop()
            self.progress.pack_forget()

    def _set_status(self, text: str, error: bool = False):
        self.status_lbl.config(
            text=text,
            foreground=("#c33" if error else "#444"),
        )

    def _open_saved(self, path: Optional[Path]):
        if not path or not path.exists():
            return
        try:
            os.startfile(str(path))   # Windows default app
        except Exception as exc:
            self._set_status(f"Couldn't open: {exc}", error=True)

    # ── Gallery ───────────────────────────────────────────────
    def _open_gallery(self):
        Gallery(self)


class Gallery(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("Gallery — past generations")
        self.geometry("780x620")
        self._photos: List[ImageTk.PhotoImage] = []  # keep references

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=8, pady=6)
        ttk.Button(toolbar, text="Refresh",
                   command=self._reload).pack(side="left")
        self._count_lbl = ttk.Label(toolbar, text="")
        self._count_lbl.pack(side="left", padx=12)
        ttk.Button(toolbar, text=f"Open folder",
                   command=self._open_folder).pack(side="right")

        # Scrollable grid.
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._canvas = tk.Canvas(outer, bg="#1a1a1a", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical",
                            command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)
        self._grid_frame = ttk.Frame(self._canvas)
        self._canvas.create_window((0, 0), window=self._grid_frame,
                                    anchor="nw")
        self._grid_frame.bind(
            "<Configure>",
            lambda e: self._canvas.configure(
                scrollregion=self._canvas.bbox("all"),
            ),
        )

        self._reload()

    def _reload(self):
        for child in self._grid_frame.winfo_children():
            child.destroy()
        self._photos.clear()
        files = sorted(
            (p for p in GEN_DIR.glob("*.png")),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        self._count_lbl.config(text=f"{len(files)} image(s)")
        if not files:
            ttk.Label(self._grid_frame,
                      text="No images yet — generate one first.",
                      foreground="#888").grid(row=0, column=0, padx=20,
                                              pady=20)
            return
        for i, f in enumerate(files):
            r, c = divmod(i, GALLERY_COLS)
            cell = ttk.Frame(self._grid_frame, borderwidth=1,
                              relief="solid", padding=4)
            cell.grid(row=r, column=c, padx=6, pady=6, sticky="nw")
            try:
                im = Image.open(f)
                im.thumbnail(GALLERY_SIZE)
                photo = ImageTk.PhotoImage(im)
                self._photos.append(photo)
            except Exception:
                photo = None
            if photo is not None:
                lbl = tk.Label(cell, image=photo, cursor="hand2")
                lbl.pack()
                lbl.bind("<Button-1>",
                          lambda e, pth=f: self._open_image(pth))
            else:
                tk.Label(cell, text=f.name).pack()
            ttk.Label(cell, text=f.stem[:24],
                      foreground="#aaa").pack(pady=(2, 0))

    def _open_folder(self):
        try:
            os.startfile(str(GEN_DIR))
        except Exception:
            pass

    def _open_image(self, path: Path):
        try:
            os.startfile(str(path))
        except Exception:
            pass


# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    app = ImageStudio()
    app.mainloop()
