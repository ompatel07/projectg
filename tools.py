"""
tools.py — Phase 2 Step B: tool registry for Agentic G.

Each tool is a plain Python function with type hints + docstring. A
parallel TOOLS_SCHEMA describes them for the model (Gemini 3.5 Flash
function calling, wired in Step C). execute_tool() is the single dispatch
point the agent loop calls; it always returns a uniform result envelope:

    {"success": bool, "result": <any>, "error": str | None}

Starter tools: create_file, read_file, web_search. Build the framework
right here — more tools (open_app, run_command, screenshot, web_fetch)
slot in later by adding a function + a schema entry.
"""

import os
import re
import shutil
import urllib.parse
import urllib.request

# ── Workspace ────────────────────────────────────────────────
# Drive-agnostic: resolved from this file's location (project root)
# so the workspace follows the project to whatever drive/machine it
# lives on. Was a hardcoded D:\ path that broke on the laptop move.
WORKSPACE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "g_workspace"
)

# Common OS folders the user names by everyday words. Resolved with
# expanduser so they map to this user's real home on this machine.
_KNOWN_FOLDERS = {
    "downloads":  "~/Downloads",
    "desktop":    "~/Desktop",
    "documents":  "~/Documents",
    "pictures":   "~/Pictures",
    "music":      "~/Music",
    "videos":     "~/Videos",
    "home":       "~",
    "workspace":  WORKSPACE,
    "g workspace": WORKSPACE,
}


def _normalize_folder_phrase(s: str) -> str:
    """Strip filler around a folder name: 'the downloads folder' → 'downloads'."""
    t = s.lower().strip()
    for prefix in ("the ", "my ", "your "):
        if t.startswith(prefix):
            t = t[len(prefix):]
    for suffix in (" folder", " directory", " dir"):
        if t.endswith(suffix):
            t = t[: -len(suffix)]
    return t.strip()


def _resolve(path: str) -> str:
    """Resolve a user-spoken path. Order of precedence:
      1) Known OS folder phrase ("downloads", "Desktop folder", "my Documents")
      2) Known folder as first path component ("Downloads/notes.txt")
      3) Absolute or drive-prefixed path → as given
      4) Otherwise → joined to the G workspace
    """
    raw = (path or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("empty path")

    # 1) Whole input is a known-folder phrase
    norm = _normalize_folder_phrase(raw)
    if norm in _KNOWN_FOLDERS:
        return os.path.normpath(os.path.expanduser(_KNOWN_FOLDERS[norm]))

    # 2) First path component names a known folder
    parts = re.split(r"[\\/]+", raw)
    head = _normalize_folder_phrase(parts[0]) if parts else ""
    if head in _KNOWN_FOLDERS:
        base = os.path.expanduser(_KNOWN_FOLDERS[head])
        return os.path.normpath(os.path.join(base, *parts[1:]))

    # 3) Absolute / drive-prefixed
    if os.path.isabs(raw) or (len(raw) > 1 and raw[1] == ":"):
        return os.path.normpath(raw)

    # 4) Default: workspace
    return os.path.normpath(os.path.join(WORKSPACE, raw))


# ── Tools ────────────────────────────────────────────────────

def create_file(path: str, content: str) -> dict:
    """Write a text file. Relative names go into the G workspace.
    Creates parent directories as needed. Overwrites if it exists."""
    full = _resolve(path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content or "")
    return {"path": full, "bytes": len((content or "").encode("utf-8"))}


def read_file(path: str) -> str:
    """Read and return the text contents of a file. Relative names are
    looked up in the G workspace."""
    full = _resolve(path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"no such file: {full}")
    with open(full, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def list_directory(path: str = "") -> dict:
    """List entries in a folder. Empty path defaults to the workspace.
    Supports known folders ("Downloads", "Desktop folder", etc.)."""
    target = _resolve(path) if (path or "").strip() else WORKSPACE
    if not os.path.isdir(target):
        raise NotADirectoryError(f"not a folder: {target}")
    entries: list[dict] = []
    for name in sorted(os.listdir(target)):
        full = os.path.join(target, name)
        is_dir = os.path.isdir(full)
        entries.append({
            "name": name,
            "type": "dir" if is_dir else "file",
            "size": (os.path.getsize(full) if not is_dir else None),
        })
    return {"path": target, "count": len(entries), "entries": entries}


# Dirs to skip when walking the filesystem — huge or noisy, would dominate
# a search and never return anything useful.
_SEARCH_SKIP = {
    "node_modules", "appdata", "$recycle.bin", "windows", "program files",
    "program files (x86)", "programdata", "__pycache__", ".git", ".venv",
    "venv", ".cache", "system volume information", "msocache",
}
_SEARCH_MAX_RESULTS = 20
_SEARCH_MAX_DIRS    = 5000   # safety cap so a runaway walk can't hang


def search_files(name: str, root: str = "") -> list[dict]:
    """Find files whose name contains `name` (case-insensitive) under `root`.
    Default root is the user's home folder. System/heavy folders are skipped.
    Returns up to 20 matches as {name, path}."""
    q = (name or "").strip().lower()
    if not q:
        return []
    base = _resolve(root) if (root or "").strip() else os.path.expanduser("~")
    if not os.path.isdir(base):
        raise NotADirectoryError(f"not a folder: {base}")

    out: list[dict] = []
    dirs_seen = 0
    for dirpath, dirnames, filenames in os.walk(base):
        dirs_seen += 1
        if dirs_seen > _SEARCH_MAX_DIRS:
            break
        # prune in-place so os.walk doesn't recurse into noise
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d.lower() not in _SEARCH_SKIP
        ]
        for f in filenames:
            if q in f.lower():
                out.append({"name": f, "path": os.path.join(dirpath, f)})
                if len(out) >= _SEARCH_MAX_RESULTS:
                    return out
    return out


def copy_file(source: str, destination: str) -> dict:
    """Copy a file. Bare names resolve to the workspace; the original stays."""
    src = _resolve(source)
    dst = _resolve(destination)
    if not os.path.exists(src):
        raise FileNotFoundError(f"no such file: {src}")
    # If destination is an existing folder, keep the original filename inside it.
    if os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(src))
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copy2(src, dst)
    return {"source": src, "destination": dst}


def move_file(source: str, destination: str) -> dict:
    """Move or rename a file. Bare names resolve to the workspace; the
    original is gone afterwards."""
    src = _resolve(source)
    dst = _resolve(destination)
    if not os.path.exists(src):
        raise FileNotFoundError(f"no such file: {src}")
    if os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(src))
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.move(src, dst)
    return {"source": src, "destination": dst}


_DDG_RESULT = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'.*?class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
    re.DOTALL,
)
_TAGS = re.compile(r"<[^>]+>")


def web_search(query: str, limit: int = 5) -> list[dict]:
    """Search the web (DuckDuckGo HTML endpoint, no API key).
    Returns a list of {title, url, snippet}."""
    q = (query or "").strip()
    if not q:
        return []
    data = urllib.parse.urlencode({"q": q}).encode("utf-8")
    req = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=data,
        headers={"User-Agent": "Mozilla/5.0 (Project-G agent)"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        html = r.read().decode("utf-8", errors="replace")

    results: list[dict] = []
    for m in _DDG_RESULT.finditer(html):
        url = m.group("url")
        # DDG wraps real links in a redirect — pull out uddg= target
        if "uddg=" in url:
            url = urllib.parse.unquote(url.split("uddg=", 1)[1].split("&", 1)[0])
        title = _TAGS.sub("", m.group("title")).strip()
        snippet = _TAGS.sub("", m.group("snippet")).strip()
        if title:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= limit:
            break
    return results


# ── Schema (for model function calling) ──────────────────────
TOOLS_SCHEMA: list[dict] = [
    {
        "name": "create_file",
        "description": "Create or overwrite a text file with the given content. "
                       "Use a bare filename (e.g. notes.txt) to place it in the "
                       "default workspace, or an absolute path for elsewhere.",
        "parameters": {
            "path":    {"type": "string", "description": "The name to save the file as, e.g. notes.txt — a bare filename with an extension, not a folder location.", "required": True},
            "content": {"type": "string", "description": "Text to write into the file.", "required": True},
        },
    },
    {
        "name": "read_file",
        "description": "Read the text contents of an existing file.",
        "parameters": {
            "path": {"type": "string", "description": "Filename or full path to read.", "required": True},
        },
    },
    {
        "name": "copy_file",
        "description": "Copy a file to a new location, leaving the original in "
                       "place. Bare filenames are in the workspace.",
        "parameters": {
            "source":      {"type": "string", "description": "Path of the file to copy.", "required": True},
            "destination": {"type": "string", "description": "Where to copy it (a filename, or a folder to copy into).", "required": True},
        },
    },
    {
        "name": "move_file",
        "description": "Move or rename a file. The original is gone afterwards. "
                       "Bare filenames are in the workspace.",
        "parameters": {
            "source":      {"type": "string", "description": "Path of the file to move or rename.", "required": True},
            "destination": {"type": "string", "description": "The new path or name (or a folder to move it into).", "required": True},
        },
    },
    {
        "name": "list_directory",
        "description": "List the files and folders inside a directory. Bare names "
                       "(empty = workspace) and known folders like Downloads, "
                       "Desktop, Documents are supported.",
        "parameters": {
            "path": {"type": "string", "description": "Folder to list. Leave empty for the workspace, or use a name like 'Downloads' or a full path.", "required": False},
        },
    },
    {
        "name": "search_files",
        "description": "Search the user's PC for files whose name matches a query. "
                       "System/heavy folders are skipped. Returns up to 20 matches.",
        "parameters": {
            "name": {"type": "string", "description": "Substring of the filename to search for, case-insensitive.", "required": True},
            "root": {"type": "string", "description": "Where to start the search. Leave empty for home folder, or pass a known folder name / full path.", "required": False},
        },
    },
    {
        "name": "web_search",
        "description": "Search the web and return the top results as a list of "
                       "{title, url, snippet}.",
        "parameters": {
            "query": {"type": "string", "description": "The search query.", "required": True},
        },
    },
]

_REGISTRY = {
    "create_file":    create_file,
    "read_file":      read_file,
    "copy_file":      copy_file,
    "move_file":      move_file,
    "list_directory": list_directory,
    "search_files":   search_files,
    "web_search":     web_search,
}


def execute_tool(name: str, args: dict) -> dict:
    """Dispatch a tool by name with kwargs. Always returns
    {success, result, error} — never raises."""
    fn = _REGISTRY.get(name)
    if fn is None:
        return {"success": False, "result": None, "error": f"unknown tool: {name}"}
    try:
        result = fn(**(args or {}))
        return {"success": True, "result": result, "error": None}
    except TypeError as exc:
        # bad / missing arguments
        return {"success": False, "result": None, "error": f"bad arguments: {exc}"}
    except Exception as exc:
        return {"success": False, "result": None, "error": str(exc)}
