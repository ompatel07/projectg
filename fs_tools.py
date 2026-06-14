"""
fs_tools.py — Filesystem operations for G's control layer (PART 5).

stdlib-only — os, shutil, difflib. No model calls, no hallucination risk.
Every function returns {"success": bool, "result": <any>, "error": str|None}
and never raises. control.py uses these as the deterministic action layer
after it resolves "which thing" via fuzzy match + user confirmation.
"""

import difflib
import os
import shutil
import subprocess


# Common app names users say, mapped to their Windows launch commands.
# `os.startfile()` resolves names via PATH and shell associations so most
# of these work as-is; we also fall back to subprocess if startfile fails.
_KNOWN_APPS = {
    "chrome":                "chrome",
    "google chrome":         "chrome",
    "edge":                  "msedge",
    "microsoft edge":        "msedge",
    "firefox":               "firefox",
    "notepad":               "notepad",
    "calculator":            "calc",
    "calc":                  "calc",
    "explorer":              "explorer",
    "file explorer":         "explorer",
    "cmd":                   "cmd",
    "command prompt":        "cmd",
    "terminal":              "wt",
    "windows terminal":      "wt",
    "powershell":            "powershell",
    "vscode":                "code",
    "vs code":               "code",
    "visual studio code":    "code",
    "settings":              "ms-settings:",
    "control panel":         "control",
    "task manager":          "taskmgr",
    "paint":                 "mspaint",
    "spotify":               "spotify",
    "discord":               "discord",
    "telegram":              "telegram",
    "slack":                 "slack",
    "obs":                   "obs64",
    "obs studio":            "obs64",
}

# Folders to skip while walking a drive (system noise, huge irrelevant trees).
_SKIP_DIRS = {
    "$recycle.bin", "system volume information", "windows",
    "program files", "program files (x86)", "programdata",
    "appdata", "node_modules", "__pycache__", ".git", ".venv",
    "venv", ".cache", "msocache", "recovery",
}
_WALK_MAX_DIRS = 8000   # hard cap so a runaway walk can't hang


def _envelope(success, result=None, error=None):
    return {"success": success, "result": result, "error": error}


def _drive_root(drive: str) -> str:
    """Normalize 'E:' / 'E:\\' / 'E:/' / 'e' to 'E:\\'."""
    if not drive:
        return "E:\\"
    d = drive.strip().rstrip("\\/")
    if len(d) == 1 and d.isalpha():
        return f"{d.upper()}:\\"
    if not d.endswith(":"):
        return d   # already an absolute path
    return d.upper() + "\\"


def _walk(root):
    """os.walk with the skip list and a dir-count cap applied."""
    visited = 0
    for dirpath, dirnames, filenames in os.walk(root):
        visited += 1
        if visited > _WALK_MAX_DIRS:
            return
        # prune in-place so os.walk doesn't recurse into noise
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and not d.startswith("$")
               and d.lower() not in _SKIP_DIRS
        ]
        yield dirpath, dirnames, filenames


# ── Fuzzy finders ────────────────────────────────────────────

def find_folder(name: str, drive: str = "E:") -> dict:
    """Fuzzy-match folder names under `drive`. Returns top 5 by score."""
    try:
        q = (name or "").strip().lower()
        if not q:
            return _envelope(True, [])
        root = _drive_root(drive)
        if not os.path.isdir(root):
            return _envelope(False, None, f"drive not found: {root}")
        hits = []
        for dirpath, dirnames, _ in _walk(root):
            for d in dirnames:
                score = difflib.SequenceMatcher(None, q, d.lower()).ratio()
                if score >= 0.6:
                    hits.append({
                        "path":  os.path.join(dirpath, d),
                        "name":  d,
                        "score": round(score, 3),
                    })
        hits.sort(key=lambda x: x["score"], reverse=True)
        return _envelope(True, hits[:5])
    except Exception as exc:
        return _envelope(False, None, str(exc))


def find_file(name: str, drive: str = "E:") -> dict:
    """Fuzzy-match file names under `drive`. Returns top 5 by score."""
    try:
        q = (name or "").strip().lower()
        if not q:
            return _envelope(True, [])
        root = _drive_root(drive)
        if not os.path.isdir(root):
            return _envelope(False, None, f"drive not found: {root}")
        hits = []
        for dirpath, _, filenames in _walk(root):
            for f in filenames:
                score = difflib.SequenceMatcher(None, q, f.lower()).ratio()
                if score >= 0.6:
                    hits.append({
                        "path":  os.path.join(dirpath, f),
                        "name":  f,
                        "score": round(score, 3),
                    })
        hits.sort(key=lambda x: x["score"], reverse=True)
        return _envelope(True, hits[:5])
    except Exception as exc:
        return _envelope(False, None, str(exc))


# ── Operations ──────────────────────────────────────────────

def open_path(path: str) -> dict:
    """Open a file or folder in Windows Explorer / its default app."""
    try:
        if not os.path.exists(path):
            return _envelope(False, None, f"no such path: {path}")
        os.startfile(path)
        return _envelope(True, {"path": path})
    except Exception as exc:
        return _envelope(False, None, str(exc))


def copy_item(src: str, dst: str) -> dict:
    """Copy file or folder. If dst is an existing folder, copy into it
    preserving src's basename."""
    try:
        if not os.path.exists(src):
            return _envelope(False, None, f"source not found: {src}")
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src.rstrip("\\/")))
        parent = os.path.dirname(dst)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return _envelope(True, {"src": src, "dst": dst})
    except Exception as exc:
        return _envelope(False, None, str(exc))


def move_item(src: str, dst: str) -> dict:
    """Move file or folder. If dst is an existing folder, move into it."""
    try:
        if not os.path.exists(src):
            return _envelope(False, None, f"source not found: {src}")
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src.rstrip("\\/")))
        parent = os.path.dirname(dst)
        if parent:
            os.makedirs(parent, exist_ok=True)
        shutil.move(src, dst)
        return _envelope(True, {"src": src, "dst": dst})
    except Exception as exc:
        return _envelope(False, None, str(exc))


def list_folder(path: str) -> dict:
    """Return sorted file + folder names inside `path`."""
    try:
        if not os.path.isdir(path):
            return _envelope(False, None, f"not a folder: {path}")
        return _envelope(True, sorted(os.listdir(path)))
    except Exception as exc:
        return _envelope(False, None, str(exc))


def create_folder(path: str) -> dict:
    """Create a folder (and any missing parents). Idempotent."""
    try:
        os.makedirs(path, exist_ok=True)
        return _envelope(True, {"path": path})
    except Exception as exc:
        return _envelope(False, None, str(exc))


def open_app(name: str) -> dict:
    """Launch a desktop application by everyday name.
    Maps common names ('chrome', 'edge', 'notepad', ...) to their real
    launch commands. Tries os.startfile first (PATH + shell associations),
    falls back to subprocess.Popen if that fails. Never raises."""
    n = (name or "").strip()
    if not n:
        return _envelope(False, None, "no app specified")

    # Look up the friendly name; otherwise pass through verbatim.
    cmd = _KNOWN_APPS.get(n.lower(), n)

    try:
        os.startfile(cmd)
        return _envelope(True, {"name": n, "command": cmd, "via": "startfile"})
    except FileNotFoundError:
        pass
    except Exception as exc:
        # Some apps register via shell but os.startfile still complains.
        # Try the subprocess path as a fallback below.
        print(f"[fs_tools] os.startfile({cmd!r}) raised {exc!r}; trying subprocess")

    try:
        # Detached background process so G doesn't block on it.
        subprocess.Popen(
            cmd if isinstance(cmd, list) else [cmd],
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            close_fds=True,
        )
        return _envelope(True, {"name": n, "command": cmd, "via": "subprocess"})
    except Exception as exc:
        return _envelope(False, None,
                         f"couldn't launch {n!r} (tried {cmd!r}): {exc}")
