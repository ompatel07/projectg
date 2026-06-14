"""MCP server configuration. Adding a new MCP server is a config
edit in THIS file — no router or registry changes needed.

2026-06-09 cleanup: the Smithery-hosted proxy was 401-ing /
session-terminating on every call for Firecrawl, Fetch, Gmail,
Calendar, Composio, and Browserbase. Replaced with DIRECT
provider endpoints (their own URL + their own API key). The
Smithery shim survives only where it still works — Context7 and
Sequential Thinking — which exist on Smithery as native servers
rather than third-party proxy passthroughs.

Each entry is a dict with:

  name          : short identifier for logs
  display       : human-readable label for the startup banner
  transport     : "http"  (streamable HTTP, default)
                | "stdio" (local subprocess via npx etc.)
  name_prefix   : optional prefix on every tool name from this
                  server, so two servers can both expose
                  'web_search' without colliding in REGISTRY.
  tool_filter   : optional set/list of tool names to whitelist.

  Transport-specific:
    transport=http:
      url       : streamable-HTTP MCP endpoint
      headers   : optional dict of extra HTTP headers
    transport=stdio:
      command   : executable name (usually "npx")
      args      : list of CLI args
      env       : dict of env vars to set in the spawned process

Secrets are read from os.environ (typically loaded from .env by
main.py at startup). A server whose secret is missing is SILENTLY
SKIPPED at registration time — never registered as a dead entry
that fails every startup.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List


def get_mcp_servers() -> List[Dict[str, Any]]:
    """Build the list of MCP server configs from env. Servers
    missing required credentials are omitted (not registered).
    Order matters only for log readability."""
    servers: List[Dict[str, Any]] = []

    # ════════════════════════════════════════════════════════════
    # TIER 0 — KEEP (already working, untouched)
    # ════════════════════════════════════════════════════════════

    # ── Exa (web search / fetch / crawl) ───────────────────────
    # Direct Exa endpoint. Quota hits the user's own Exa account
    # — bypasses Smithery's shared pool 429s. Highest priority
    # when EXA_API_KEY is set.
    smithery_key = (os.environ.get("SMITHERY_API_KEY") or "").strip()
    exa_key      = (os.environ.get("EXA_API_KEY") or "").strip()
    url_override = (os.environ.get("MCP_EXA_URL") or "").strip()
    if url_override or exa_key:
        if url_override:
            url   = url_override
            label = "Exa (custom URL override)"
        else:
            url   = f"https://mcp.exa.ai/mcp?exaApiKey={exa_key}"
            label = "Exa (direct, personal account)"
        servers.append({
            "name":         "exa",
            "display":      label,
            "transport":    "http",
            "url":          url,
            "headers":      {},
            "name_prefix":  "",
            "tool_filter":  None,
        })

    # ── Context7 (live library docs via Smithery) ──────────────
    # Smithery hosts this as a NATIVE server, not a passthrough,
    # so it doesn't have the proxy auth issues the per-provider
    # passthroughs (Firecrawl/Gmail/Composio) did. Free, free
    # tier shared with SMITHERY_API_KEY.
    url_override = (os.environ.get("MCP_CONTEXT7_URL") or "").strip()
    if smithery_key or url_override:
        url = url_override or (
            f"https://server.smithery.ai/@upstash/context7-mcp/mcp"
            f"?api_key={smithery_key}"
        )
        servers.append({
            "name":         "context7",
            "display":      "Context7 (live library docs)",
            "transport":    "http",
            "url":          url,
            "headers":      {},
            "name_prefix":  "ctx7_",
            "tool_filter":  None,
        })

    # ── Sequential Thinking (reasoning helper) ─────────────────
    # Also a native Smithery server. Single tool: sequentialthinking.
    url_override = (os.environ.get("MCP_SEQ_THINKING_URL") or "").strip()
    if smithery_key or url_override:
        url = url_override or (
            f"https://server.smithery.ai/"
            f"@smithery-ai/server-sequential-thinking/mcp"
            f"?api_key={smithery_key}"
        )
        servers.append({
            "name":         "seqthink",
            "display":      "Sequential Thinking (reasoning)",
            "transport":    "http",
            "url":          url,
            "headers":      {},
            "name_prefix":  "seq_",
            "tool_filter":  None,
        })

    # ════════════════════════════════════════════════════════════
    # TIER 1 — DIRECT PROVIDER MCPs (replace Smithery passthroughs)
    # All connect to the PROVIDER directly with their own creds.
    # ════════════════════════════════════════════════════════════

    # ── Firecrawl (scrape / crawl / search / extract) ──────────
    # Direct stdio via the official `firecrawl-mcp` npm package.
    # The Smithery passthrough was 401-ing — running locally with
    # the user's own FIRECRAWL_API_KEY is the canonical setup.
    # Requires Node.js on PATH. Per-call subprocess spawn ~2s.
    fc_key = (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
    if fc_key:
        servers.append({
            "name":         "firecrawl",
            "display":      "Firecrawl (scrape/crawl, direct)",
            "transport":    "stdio",
            "command":      "npx",
            "args":         ["-y", "firecrawl-mcp"],
            "env":          {"FIRECRAWL_API_KEY": fc_key},
            "name_prefix":  "fc_",
            "tool_filter":  None,
        })

    # ── Apify (pre-built scraper Actors + residential proxies) ─
    # Direct streamable-HTTP at https://mcp.apify.com with the
    # token via Authorization: Bearer. Allowlist Actors via
    # APIFY_TOOLS env (comma-separated). Without that, Apify's
    # default-loaded Actor set comes through; with it, the
    # registry only sees the Actors you actually use.
    apify_token = (os.environ.get("APIFY_TOKEN") or "").strip()
    if apify_token:
        # APIFY_TOOLS accepts two forms — be tolerant since the
        # Apify docs page literally shows the example as a full
        # URL and copy-paste is common:
        #   (a) CSV of tool IDs:   actors,docs,apify/web-scraper
        #   (b) full URL with the ?tools= already attached:
        #       https://mcp.apify.com/?tools=actors,docs,apify/web-scraper
        # We accept either; both end up at the same place.
        raw = (os.environ.get("APIFY_TOOLS") or "").strip()
        if raw.lower().startswith(("http://", "https://")):
            apify_url = raw   # user pasted the full URL
        else:
            apify_url = "https://mcp.apify.com"
            if raw:
                apify_url += f"?tools={raw}"
        servers.append({
            "name":         "apify",
            "display":      "Apify (Actors, direct)",
            "transport":    "http",
            "url":          apify_url,
            "headers":      {"Authorization": f"Bearer {apify_token}"},
            "name_prefix":  "ap_",
            "tool_filter":  None,
        })

    # ── Playwright (browser automation) ────────────────────────
    # Microsoft's official MCP — local stdio via npx, no API key.
    # This is the REPLACEMENT for Browserbase (which was failing
    # 400 every call via Smithery) AND for the in-process Qt
    # browser when reliability matters. Real Chromium under
    # Playwright control, sandboxed.
    if (os.environ.get("PROJECT_G_DISABLE_PLAYWRIGHT_MCP") or "").strip():
        # Escape hatch: user can disable via env if they don't
        # want Node spinning up.
        pass
    else:
        servers.append({
            "name":         "playwright",
            "display":      "Playwright (browser, stdio)",
            "transport":    "stdio",
            "command":      "npx",
            "args":         ["@playwright/mcp@latest", "--headless"],
            "env":          {},
            "name_prefix":  "pw_",
            "tool_filter":  None,
        })

    # ── Bright Data (residential proxies / unblocker) ──────────
    # Two transports available — prefer the direct remote URL
    # since it doesn't require Node. Falls back to npx stdio when
    # BRIGHTDATA_USE_STDIO=1 is set.
    bd_token = (os.environ.get("BRIGHTDATA_API_TOKEN") or "").strip()
    if bd_token:
        if (os.environ.get("BRIGHTDATA_USE_STDIO") or "").strip():
            servers.append({
                "name":         "brightdata",
                "display":      "Bright Data (proxies, stdio)",
                "transport":    "stdio",
                "command":      "npx",
                "args":         ["@brightdata/mcp"],
                "env":          {"API_TOKEN": bd_token},
                "name_prefix":  "bd_",
                "tool_filter":  None,
            })
        else:
            servers.append({
                "name":         "brightdata",
                "display":      "Bright Data (proxies, remote)",
                "transport":    "http",
                "url":          f"https://mcp.brightdata.com/mcp?token={bd_token}",
                "headers":      {},
                "name_prefix":  "bd_",
                "tool_filter":  None,
            })

    # ════════════════════════════════════════════════════════════
    # TIER 2 — OAuth / per-toolkit setup REQUIRED.
    # Each needs the user to provision a server-ID / OAuth grant
    # via the provider's dashboard before it'll work. Default-off;
    # set the URL via env once provisioned.
    # ════════════════════════════════════════════════════════════

    # ── Composio (direct, NOT via Smithery) ────────────────────
    # Composio's direct MCP needs per-user/per-toolkit server
    # provisioning: create a server in the Composio dashboard,
    # attach toolkits (gmail, slack, notion, ...), run OAuth,
    # then plug the server URL into MCP_COMPOSIO_URL. The api
    # key goes in the x-api-key header.
    composio_url = (os.environ.get("MCP_COMPOSIO_URL") or "").strip()
    composio_key = (os.environ.get("COMPOSIO_API_KEY") or "").strip()
    if composio_url and composio_key:
        servers.append({
            "name":         "composio",
            "display":      "Composio (multi-app, direct)",
            "transport":    "http",
            "url":          composio_url,
            "headers":      {"x-api-key": composio_key},
            "name_prefix":  "comp_",
            "tool_filter":  None,
        })

    # ── Gmail (direct OAuth) ───────────────────────────────────
    # Placeholder for a future direct Gmail MCP — wire when the
    # user picks a concrete provider (Google's own MCP or an
    # OAuth-issued endpoint). Until then, the env override is
    # the only path in.
    gmail_url = (os.environ.get("MCP_GMAIL_URL") or "").strip()
    if gmail_url:
        gmail_token = (os.environ.get("GMAIL_OAUTH_TOKEN") or "").strip()
        headers: Dict[str, str] = {}
        if gmail_token:
            headers["Authorization"] = f"Bearer {gmail_token}"
        servers.append({
            "name":         "gmail",
            "display":      "Gmail (direct, via env URL)",
            "transport":    "http",
            "url":          gmail_url,
            "headers":      headers,
            "name_prefix":  "gmail_",
            "tool_filter":  None,
        })

    # ── Google Calendar (direct OAuth) ─────────────────────────
    gcal_url = (os.environ.get("MCP_GCAL_URL") or "").strip()
    if gcal_url:
        gcal_token = (os.environ.get("GCAL_OAUTH_TOKEN") or "").strip()
        headers = {}
        if gcal_token:
            headers["Authorization"] = f"Bearer {gcal_token}"
        servers.append({
            "name":         "gcal",
            "display":      "Google Calendar (direct, via env URL)",
            "transport":    "http",
            "url":          gcal_url,
            "headers":      headers,
            "name_prefix":  "gcal_",
            "tool_filter":  None,
        })

    return servers
