"""
agentic/tools_chrome_profile.py — Chrome profile-aware launcher.

Registered as 'chrome_profile'. Opens Chrome in a NAMED user profile
(e.g. "Nirav", "Default") and optionally navigates to a URL.

The browser tool uses Playwright which creates its own context — it
cannot access Chrome's native named profiles. This tool bypasses
Playwright and launches Chrome directly via subprocess with the
--profile-directory flag, which Chrome reads natively.

Profile discovery:
  Reads %LOCALAPPDATA%/Google/Chrome/User Data/<Profile N>/Preferences
  and extracts profile.name. Matches the requested name case-insensitively
  (substring match: "nirav" finds "Nirav Patel" etc.). Falls back to
  "Default" if no match found.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .registry import Tool, register


# ── Chrome discovery ─────────────────────────────────────────────
_CHROME_EXES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    r"C:\Program Files\Google\Chrome Beta\Application\chrome.exe",
]

_USER_DATA_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "User Data"


def _find_chrome_exe() -> Optional[str]:
    for exe in _CHROME_EXES:
        if os.path.isfile(exe):
            return exe
    # Fallback: try which/where
    try:
        result = subprocess.run(
            ["where", "chrome"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            first = result.stdout.strip().splitlines()[0]
            if os.path.isfile(first):
                return first
    except Exception:
        pass
    return None


def _discover_profiles() -> List[Dict[str, str]]:
    """Return list of {name, folder, email, email_user} for all Chrome profiles found."""
    profiles: List[Dict[str, str]] = []
    if not _USER_DATA_DIR.exists():
        return profiles
    for item in sorted(_USER_DATA_DIR.iterdir()):
        if not item.is_dir():
            continue
        if item.name != "Default" and not item.name.startswith("Profile"):
            continue
        prefs_file = item / "Preferences"
        if not prefs_file.exists():
            continue
        try:
            with open(prefs_file, encoding="utf-8", errors="replace") as f:
                prefs = json.load(f)
            name = (prefs.get("profile", {}).get("name") or item.name).strip()
            # Extract email from account_info for better name matching
            email = ""
            try:
                acct = prefs.get("account_info") or []
                if acct and isinstance(acct, list):
                    email = (acct[0].get("email") or "").strip()
            except Exception:
                pass
        except Exception:
            name = item.name
            email = ""
        # Derive username from email (part before @)
        email_user = email.split("@")[0] if email else ""
        profiles.append({
            "name": name,
            "folder": item.name,
            "email": email,
            "email_user": email_user,
        })
    return profiles


def _edit_dist_1(a: str, b: str) -> bool:
    """True when Levenshtein distance between a and b is ≤ 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    la, lb = len(a), len(b)
    if la == lb:
        return sum(ca != cb for ca, cb in zip(a, b)) <= 1
    longer, shorter = (a, b) if la > lb else (b, a)
    return any(longer[:i] + longer[i+1:] == shorter for i in range(len(longer)))


def _match_profile(requested: str,
                   profiles: List[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """Find the best-matching profile for a human name."""
    req = (requested or "").strip().lower()
    if not req:
        return None
    # Exact display-name match
    for p in profiles:
        if p["name"].lower() == req:
            return p
    # Word-prefix match on display name (catches "nirav" in "Nirav Patel")
    # Uses word splits so "om" does NOT match "Your Chrome" (chrome ≠ prefix "om")
    for p in profiles:
        words = re.split(r"[\s_\-]+", p["name"].lower())
        if any(w == req or w.startswith(req) for w in words):
            return p
    # Match against email username (part before @), split by . _ -
    # "nirav" matches "nirav.abb@gmail.com", "om" matches "ompatel1192004@..."
    for p in profiles:
        eu = p.get("email_user", "").lower()
        if not eu:
            continue
        eu_parts = re.split(r"[._\-]", eu)
        if any(req == part or part.startswith(req) for part in eu_parts):
            return p
    # Match by folder name
    for p in profiles:
        if req in p["folder"].lower():
            return p
    # Fuzzy match — handles voice-recognition errors (e.g. "op" ≈ "om",
    # "parekh" ≈ "patel"). Split requested into tokens and score each
    # profile by how many tokens fuzzy-match its name/email parts.
    req_tokens = [t for t in re.split(r"[\s_\-]+", req) if t]
    best_score, best_profile = 0, None
    for p in profiles:
        eu = p.get("email_user", "").lower()
        eu_alpha = re.sub(r"[0-9]+", "", eu)  # strip digits for cleaner matching
        eu_parts = [t for t in re.split(r"[._\-]+", eu_alpha) if t]
        name_words = [t for t in re.split(r"[\s_\-]+", p["name"].lower()) if t]
        candidate_tokens = eu_parts + name_words

        def _token_matches(rt: str, ct: str) -> bool:
            # Full token fuzzy match
            if _edit_dist_1(rt, ct):
                return True
            # Compare rt against same-length prefix of ct
            # e.g. "op" vs "ompatel"[:2]="om" → edit dist 1 → True
            if len(ct) > len(rt):
                if _edit_dist_1(rt, ct[:len(rt)]):
                    return True
            return False

        # Weight by token length: "king" (4) beats "om" (2) in ties
        score = sum(
            len(rt) for rt in req_tokens
            if any(_token_matches(rt, ct) for ct in candidate_tokens)
        )
        if score > best_score:
            best_score = score
            best_profile = p
    # Only accept fuzzy match if at least one token matched
    if best_score > 0 and best_profile is not None:
        print(f"[ChromeProfile] fuzzy match: {req!r} -> "
              f"{best_profile['name']!r} (score={best_score})")
        return best_profile
    return None


# ── Handler ──────────────────────────────────────────────────────
def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    profile_name: str = (args.get("profile_name") or "").strip()
    url: str          = (args.get("url") or "").strip()
    action: str       = (args.get("action") or "open").strip().lower()

    # ── List profiles action ──
    if action == "list":
        profiles = _discover_profiles()
        if not profiles:
            return {
                "success": True,
                "result": {"profiles": [], "user_data_dir": str(_USER_DATA_DIR)},
                "error": None,
                "summary": f"No Chrome profiles found at {_USER_DATA_DIR}.",
            }
        names = [p["name"] for p in profiles]
        return {
            "success": True,
            "result": {"profiles": profiles},
            "error": None,
            "summary": f"Chrome profiles: {', '.join(names)}.",
        }

    # ── Open action ──
    chrome_exe = _find_chrome_exe()
    if not chrome_exe:
        return {
            "success": False,
            "result": None,
            "error": "Chrome executable not found on this machine.",
            "summary": "Chrome isn't installed (or not in the expected locations).",
        }

    profiles = _discover_profiles()

    # Resolve profile folder
    profile_folder: Optional[str] = None
    matched_name: str = "Default"
    if profile_name:
        match = _match_profile(profile_name, profiles)
        if match:
            profile_folder = match["folder"]
            matched_name   = match["name"]
        else:
            available = ", ".join(p["name"] for p in profiles) or "none found"
            return {
                "success": False,
                "result": {"available_profiles": profiles},
                "error": (f"Profile {profile_name!r} not found. "
                          f"Available: {available}"),
                "summary": (f"Couldn't find a Chrome profile named "
                            f"{profile_name!r}. Available: {available}."),
            }
    else:
        # No profile specified → use Default
        if profiles:
            profile_folder = profiles[0]["folder"]
            matched_name   = profiles[0]["name"]

    cmd: List[str] = [chrome_exe]
    if profile_folder:
        cmd.append(f"--profile-directory={profile_folder}")
    if url:
        cmd.append(url)

    print(f"[ChromeProfile] launching: {' '.join(cmd[:3])} ...")
    try:
        subprocess.Popen(cmd, creationflags=subprocess.DETACHED_PROCESS)
        time.sleep(0.5)  # brief pause so Chrome starts before we return
    except Exception as exc:
        return {
            "success": False,
            "result": None,
            "error": f"Failed to launch Chrome: {exc}",
            "summary": f"Chrome launch failed: {exc}",
        }

    url_part = f" and navigated to {url}" if url else ""
    return {
        "success": True,
        "result": {
            "chrome_exe":      chrome_exe,
            "profile_folder":  profile_folder,
            "profile_name":    matched_name,
            "url":             url,
        },
        "error": None,
        "summary": (f"Opened Chrome in {matched_name!r} profile"
                    f"{url_part}."),
    }


def register_chrome_profile_tool() -> None:
    register(Tool(
        name="chrome_profile",
        description=(
            "Opens Google Chrome in a SPECIFIC NAMED USER PROFILE for "
            "VIEWING / LAUNCHING purposes only. Use when the user says "
            "'open X in Nirav's profile', 'launch YouTube from Om's Chrome', "
            "'show X in my profile'. Also use action='list' to see profiles. "
            "IMPORTANT LIMITS: This tool launches Chrome natively via "
            "subprocess — Playwright CANNOT automate the window it opens. "
            "Do NOT use this for tasks that need typing, clicking, or "
            "multi-step interaction (send email, fill forms, send WhatsApp). "
            "For those automation tasks, use the 'browser' tool with "
            "objective mode and specify the target account in the objective."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["open", "list"],
                    "default": "open",
                    "description": (
                        "open = launch Chrome in the named profile; "
                        "list = return all available profile names."
                    ),
                },
                "profile_name": {
                    "type": "string",
                    "description": (
                        "The display name of the Chrome profile to use "
                        "(e.g. 'Nirav', 'Default', 'Work'). Case-insensitive, "
                        "substring match. Omit or leave blank to use the "
                        "first available profile."
                    ),
                },
                "url": {
                    "type": "string",
                    "description": (
                        "URL to open in that profile (e.g. "
                        "'https://youtube.com'). Optional — omit to just "
                        "open Chrome without navigating."
                    ),
                },
            },
            "required": [],
        },
        handler=_handle,
        post_process=False,
    ))
