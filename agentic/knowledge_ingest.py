"""Ingestion pipeline for the knowledge store.

Three entry points — file / pasted text / URL — feed the same
core pipeline:
    extract  -> chunk  -> embed  -> store

Pipeline is sync; each stage emits a progress event via the
optional `emit` callback. The bridge wires that callback to a
Qt signal so the Knowledge page can stream live updates.

Public API:
  ingest_file(path,  emit=None) -> Result
  ingest_text(text, title, emit=None) -> Result
  ingest_url(url,   emit=None) -> Result

Result shape (also what bridge slots return as JSON):
  {"ok": True,  "source_id": "abc123def456", "title": "...",
   "num_chunks": 42, "num_words": 18000}
  {"ok": False, "error": "...", "stage": "extract|chunk|embed|store"}

Dedupe: every ingest computes a SHA-256 head of the extracted
text; if a source with that hash already exists the call returns
ok=True with the existing source_id — no double-embed spend.
"""
from __future__ import annotations

import hashlib
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import knowledge_store as store
from . import knowledge_embed as embed_mod


EmitFn = Callable[[Dict[str, Any]], None]


# ── Tunables ───────────────────────────────────────────────────
# ~600 tokens per chunk, ~12% overlap. We approximate tokens at
# ~4 chars per token (English), so target ~2400 chars per chunk
# with ~280 chars overlap. Paragraph boundaries are honoured when
# they fall close to the target.
TARGET_CHARS  = 2400
OVERLAP_CHARS = 280
MIN_CHARS     = 200    # final-chunk merge threshold


def _emit(emit: Optional[EmitFn], **kwargs: Any) -> None:
    if emit is None:
        return
    try:
        emit(kwargs)
    except Exception as exc:
        print(f"[Knowledge/ingest emit] {exc!r}")


def _word_count(text: str) -> int:
    return len(text.split())


# ── Stage: extract ─────────────────────────────────────────────
def _extract_file(path: Path) -> str:
    """Read text out of a local file. Supports .txt, .md, .csv,
    .json, .py / general source files (read as text) plus .pdf
    via pypdf. Other types raise — caller decides UX."""
    suf = path.suffix.lower()
    if suf == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception as exc:
            raise RuntimeError(
                f"pypdf not installed: {exc}. "
                f"`pip install pypdf` to ingest PDFs."
            )
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                pages.append(page.extract_text() or "")
            except Exception as exc:
                pages.append(f"[page {i+1} extract failed: {exc}]")
        return "\n\n".join(pages).strip()
    # Plain-text-ish suffixes — read as utf-8 with replacement.
    if suf in {".txt", ".md", ".markdown", ".rst", ".csv", ".tsv",
               ".json", ".xml", ".html", ".htm", ".log",
               ".py", ".js", ".ts", ".tsx", ".jsx",
               ".css", ".yaml", ".yml", ".toml", ".ini",
               ".sql", ".sh", ".bat", ".ps1"}:
        return path.read_text(encoding="utf-8", errors="replace")
    # Best-effort fallback — try as utf-8 text. If it explodes
    # the caller gets a clear error.
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise RuntimeError(
            f"can't extract text from {path.suffix!r} file: {exc}"
        )


def _extract_url(url: str) -> str:
    """Fetch a URL and extract text. Sniffs the content-type +
    magic bytes so URLs pointing at PDFs / other binary docs get
    routed through the right extractor — NOT shoved through the
    HTML stripper, which would yield embedded gibberish like the
    raw `%PDF-1.7 stream xÚ¶...` octets.

    Handled:
      - PDF  (magic '%PDF-' or content-type application/pdf)
        -> downloaded to a temp file, fed through pypdf.
      - HTML / plain text  -> light HTML strip as before.
    Everything else returns whatever utf-8 / latin-1 decode yields,
    so a `.txt` URL with no content-type still works."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Project-G-Knowledge-Ingest/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
        content_type = (resp.headers.get("Content-Type") or "").lower()

    # ── Binary-type detection: PDF ──
    is_pdf = (
        raw[:5] == b"%PDF-"
        or "application/pdf" in content_type
        or url.lower().split("?")[0].endswith(".pdf")
    )
    if is_pdf:
        try:
            from pypdf import PdfReader
        except Exception as exc:
            raise RuntimeError(
                f"URL is a PDF but pypdf is not installed: {exc}. "
                f"`pip install pypdf`."
            )
        # Write the bytes to a temp file because pypdf wants a
        # file-like or path; BytesIO works too. Use BytesIO to
        # avoid disk + cleanup.
        import io as _io
        try:
            reader = PdfReader(_io.BytesIO(raw))
        except Exception as exc:
            raise RuntimeError(
                f"PDF parse failed on URL bytes "
                f"({len(raw)} bytes downloaded): {exc}"
            )
        pages: List[str] = []
        for i, page in enumerate(reader.pages):
            try:
                pages.append(page.extract_text() or "")
            except Exception as exc:
                pages.append(f"[page {i+1} extract failed: {exc}]")
        text = "\n\n".join(pages).strip()
        if not text:
            raise RuntimeError(
                f"PDF downloaded ({len(raw)} bytes) but pypdf "
                f"extracted no text — likely image-only / scanned. "
                f"OCR would be needed."
            )
        return text

    # ── HTML / text path ──
    try:
        body = raw.decode("utf-8")
    except UnicodeDecodeError:
        body = raw.decode("latin-1", errors="replace")
    # Cheap HTML strip — remove script/style + tags + collapse ws.
    body = re.sub(r"<script[\s\S]*?</script>", " ",
                  body, flags=re.IGNORECASE)
    body = re.sub(r"<style[\s\S]*?</style>", " ",
                  body, flags=re.IGNORECASE)
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"\s+", " ", body)
    return body.strip()


# ── Stage: chunk ───────────────────────────────────────────────
def _split_paragraphs(text: str) -> List[str]:
    """Split on blank lines. Paragraphs preserved as the natural
    boundary; we pack paragraphs into chunks up to TARGET_CHARS."""
    paras = re.split(r"\n\s*\n+", text.strip())
    return [p.strip() for p in paras if p.strip()]


def _chunk(text: str) -> List[Dict[str, Any]]:
    """Paragraph-aware chunker. Walks the paragraph stream,
    accumulating into a buffer until it crosses TARGET_CHARS,
    then emits with OVERLAP_CHARS tail re-prepended to the
    next chunk. Final chunk is merged into prev if it's tiny.
    """
    paras = _split_paragraphs(text)
    if not paras:
        return []
    chunks: List[str] = []
    buf = ""
    for p in paras:
        if not buf:
            buf = p
            continue
        if len(buf) + 2 + len(p) <= TARGET_CHARS:
            buf = buf + "\n\n" + p
        else:
            chunks.append(buf)
            # Carry the tail of the previous chunk into the next
            # one so semantic context bridges chunk boundaries.
            tail = buf[-OVERLAP_CHARS:]
            # Snap to a sentence boundary inside the tail if one
            # is close to its head — avoids fragments like
            # "...with the orange. The next ..." starting at "."
            m = re.search(r"[.!?]\s+", tail)
            if m:
                tail = tail[m.end():]
            buf = (tail + "\n\n" + p) if tail.strip() else p
    if buf:
        chunks.append(buf)
    # Final-chunk merge: if last chunk is tiny, prepend to prev.
    if len(chunks) >= 2 and len(chunks[-1]) < MIN_CHARS:
        chunks[-2] = chunks[-2] + "\n\n" + chunks.pop()
    # Some PDF / single-paragraph blobs have NO paragraph
    # boundaries at all — fall back to fixed-window slicing.
    if len(chunks) == 1 and len(chunks[0]) > TARGET_CHARS * 1.5:
        chunks = _fixed_window_chunk(chunks[0])
    return [
        {"chunk_index": i, "text": c, "word_count": _word_count(c),
         "kind": "content"}
        for i, c in enumerate(chunks)
    ]


def _fixed_window_chunk(text: str) -> List[str]:
    """Fallback for documents with no paragraph breaks (e.g.
    a long PDF page extracted as one line)."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + TARGET_CHARS, n)
        # Try to snap to a sentence end within the last 200 chars
        if end < n:
            window = text[end - 200:end]
            m = list(re.finditer(r"[.!?]\s", window))
            if m:
                end = end - 200 + m[-1].end()
        out.append(text[i:end].strip())
        if end >= n:
            break
        i = max(end - OVERLAP_CHARS, i + 1)
    return [c for c in out if c]


# ── Stage: embed + store ───────────────────────────────────────
def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


# ── Core pipeline ──────────────────────────────────────────────
def _ingest_core(*,
                  text: str,
                  title: str,
                  type_: str,
                  origin: str,
                  emit: Optional[EmitFn]) -> Dict[str, Any]:
    """Shared post-extract pipeline. text is the already-extracted
    plain content; title/type_/origin describe its provenance."""
    if not text or not text.strip():
        return {"ok": False, "stage": "extract",
                "error": "no text extracted"}

    full_hash = _hash_text(text)
    existing = store.source_exists(full_hash)
    if existing:
        _emit(emit, phase="duplicate", source_id=existing,
              title=title,
              message=f"already in store as {existing}; skipping")
        return {"ok": True, "source_id": existing,
                "title": title, "duplicate": True}

    _emit(emit, phase="chunking", title=title, chars=len(text))
    chunks = _chunk(text)
    if not chunks:
        return {"ok": False, "stage": "chunk",
                "error": "chunker produced 0 chunks"}
    _emit(emit, phase="chunked", title=title,
          num_chunks=len(chunks),
          num_words=sum(c["word_count"] for c in chunks))

    # Register source up-front in 'ingesting' state so the page
    # can render a placeholder card during embed.
    source_id = store.add_source(
        title=title, type_=type_, origin=origin,
        content_hash_=full_hash, status="ingesting",
    )

    try:
        # Batched embed — but stream progress per batch so a
        # large doc shows visible progress on the page.
        all_vecs: List[List[float]] = []
        total = len(chunks)
        i = 0
        while i < total:
            batch = chunks[i:i + embed_mod.BATCH_SIZE]
            _emit(emit, phase="embedding", source_id=source_id,
                  title=title, done=i, total=total)
            vecs = embed_mod.embed([c["text"] for c in batch])
            all_vecs.extend(vecs)
            i += len(batch)
        _emit(emit, phase="embedded", source_id=source_id,
              title=title, total=total)
    except Exception as exc:
        store.mark_status(source_id, "failed")
        _emit(emit, phase="error", source_id=source_id,
              title=title, error=str(exc), stage="embed")
        return {"ok": False, "stage": "embed", "error": str(exc),
                "source_id": source_id}

    try:
        store.add_chunks(source_id, chunks, all_vecs)
        store.finalize_source(source_id)
    except Exception as exc:
        store.mark_status(source_id, "failed")
        _emit(emit, phase="error", source_id=source_id,
              title=title, error=str(exc), stage="store")
        return {"ok": False, "stage": "store", "error": str(exc),
                "source_id": source_id}

    n_words = sum(c["word_count"] for c in chunks)
    _emit(emit, phase="stored", source_id=source_id, title=title,
          num_chunks=len(chunks), num_words=n_words)
    return {"ok": True, "source_id": source_id, "title": title,
            "num_chunks": len(chunks), "num_words": n_words}


# ── Public entry points ────────────────────────────────────────
def ingest_file(path_str: str,
                 emit: Optional[EmitFn] = None) -> Dict[str, Any]:
    path = Path(path_str).expanduser()
    if not path.exists():
        return {"ok": False, "stage": "extract",
                "error": f"file not found: {path!s}"}
    _emit(emit, phase="extracting", title=path.name,
          origin=str(path), type="file")
    try:
        text = _extract_file(path)
    except Exception as exc:
        _emit(emit, phase="error", title=path.name,
              error=str(exc), stage="extract")
        return {"ok": False, "stage": "extract", "error": str(exc)}
    return _ingest_core(
        text=text, title=path.name, type_="file",
        origin=str(path), emit=emit,
    )


def ingest_text(text: str,
                 title: Optional[str] = None,
                 emit: Optional[EmitFn] = None) -> Dict[str, Any]:
    title = (title or "").strip() or f"pasted-{int(time.time())}"
    _emit(emit, phase="extracting", title=title, type="text")
    return _ingest_core(
        text=text or "", title=title, type_="text",
        origin="(pasted)", emit=emit,
    )


def ingest_url(url: str,
                emit: Optional[EmitFn] = None) -> Dict[str, Any]:
    url = (url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return {"ok": False, "stage": "extract",
                "error": f"bad url: {url!r}"}
    _emit(emit, phase="extracting", title=url, origin=url, type="url")
    try:
        text = _extract_url(url)
    except Exception as exc:
        _emit(emit, phase="error", title=url,
              error=str(exc), stage="extract")
        return {"ok": False, "stage": "extract", "error": str(exc)}
    # Title = best-guess from URL path
    title = url.rstrip("/").rsplit("/", 1)[-1] or url
    return _ingest_core(
        text=text, title=title, type_="url",
        origin=url, emit=emit,
    )
