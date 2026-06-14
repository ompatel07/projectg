"""Standalone diagnostic: open a YouTube results page in the existing
CuaProfile Chrome, run _discover_interactive_elements, dump the full
indexed inventory so you can SEE exactly what the model would see.

This is the load-bearing tool for diagnosing "loop with no action"
bugs: if the video result links are MISSING from the inventory, the
model has nothing to click. If they're present, it's a model
reasoning problem.

Usage:
    python dump_youtube_inventory.py "stereo love"
    python dump_youtube_inventory.py            # defaults to despacito

Output: every kept element with its index, kind, label, score, and
the candidate selectors. Plus the total_candidates count vs the
limit — so you can see how much DOM got filtered out.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse


# Load .env so any keys the browser tool needs are present.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"),
                override=False)
except Exception:
    pass


def main():
    query = (sys.argv[1] if len(sys.argv) > 1 else "despacito").strip()
    url = ("https://www.youtube.com/results?search_query="
           + urllib.parse.quote_plus(query))

    print(f"\n[dump] Opening {url!r}")
    print(f"[dump] Goal: dump the inventory of the indexed-element "
          f"discoverer so we can see what the model receives.\n")

    # Import the browser tool's worker + discoverer + formatter.
    import agentic   # noqa: F401  (registers tools)
    from agentic.tools_browser import (
        _get_worker,
        _bring_up_on_worker,
        _discover_interactive_elements,
        _format_inventory_for_llm,
        _AGENTIC_INVENTORY_LIMIT,
    )

    worker = _get_worker()

    def _run_on_worker(w):
        page = _bring_up_on_worker(w)
        page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        # Lazy-load settle: YouTube's results grid renders ~500-1500ms
        # after navigation. Without this wait the inventory only
        # contains top nav + sidebar (no video tiles).
        try:
            page.wait_for_load_state("networkidle", timeout=4000)
        except Exception:
            pass
        # Also: explicitly wait for any anchor with href starting
        # with /watch (video result link) to attach.
        try:
            page.wait_for_selector('a[href^="/watch"]', timeout=8000,
                                    state="attached")
            print("[dump] Found at least one /watch link — results "
                  "are in the DOM.")
        except Exception as exc:
            print(f"[dump] WARNING: no a[href^='/watch'] visible "
                  f"after 8s. Results may be CAPTCHA-gated or the "
                  f"page hasn't rendered: {exc}")
        inv = _discover_interactive_elements(
            page, None, _AGENTIC_INVENTORY_LIMIT,
        )
        return inv, page.url, page.title()

    try:
        inv, final_url, final_title = worker.call(_run_on_worker)
    except Exception as exc:
        print(f"[dump] worker call failed: {exc!r}")
        sys.exit(2)

    print(f"[dump] page URL:   {final_url!r}")
    print(f"[dump] page title: {final_title!r}")
    print(f"[dump] kept:       {len(inv.get('elements') or [])}")
    print(f"[dump] total cand: {inv.get('total_candidates')}")
    print(f"[dump] truncated:  {inv.get('truncated')}")
    print(f"[dump] limit:      {_AGENTIC_INVENTORY_LIMIT}")
    print()
    print("=" * 72)
    print("INDEXED LIST (what the model receives) — formatted for prompt:")
    print("=" * 72)
    print(_format_inventory_for_llm(inv))
    print()
    print("=" * 72)
    print("RAW PER-ELEMENT JSON (with scores + hrefs):")
    print("=" * 72)
    for e in inv.get("elements") or []:
        compact = {
            "index": e.get("index"),
            "tag":   e.get("tag"),
            "role":  e.get("role"),
            "score": e.get("score"),
            "aria_label": (e.get("aria_label") or "")[:80],
            "text":  (e.get("text") or "")[:80],
            "href":  e.get("href"),
        }
        print(json.dumps(compact, ensure_ascii=False))

    # Did any video result link survive into the inventory?
    elements = inv.get("elements") or []
    video_links = [
        e for e in elements
        if e.get("tag") == "a" and (e.get("href") or "").startswith("/watch")
    ]
    print()
    print("=" * 72)
    if video_links:
        print(f"VERDICT: {len(video_links)} video result link(s) "
              f"present in the inventory.")
        for v in video_links[:5]:
            print(f"  [{v['index']}] link "
                  f"{(v.get('text') or v.get('aria_label') or '')[:80]!r} "
                  f"href={v.get('href','')[:80]!r}")
        print()
        print("=> Extraction is FINE for YouTube. If the loop still "
              "doesn't click, it's a model-reasoning problem.")
    else:
        print("VERDICT: NO /watch links survived into the inventory.")
        print("=> Extraction problem on YouTube. The model has "
              "nothing clickable.")
        print()
        # Show what we DID get — likely all nav/header junk.
        chrome_count = sum(
            1 for e in elements
            if (e.get("aria_label") or e.get("text") or "").lower()
               in {"home","shorts","subscriptions","library","search",
                   "filters","more"}
        )
        print(f"  Of the {len(elements)} kept elements, "
              f"~{chrome_count} look like page chrome.")
        # Sniff for raw /watch anchors in the body, OUTSIDE the
        # filtered inventory, to confirm they exist but got dropped.
        # (This requires another worker call, so skip for brevity.)
    sys.exit(0)


if __name__ == "__main__":
    main()
