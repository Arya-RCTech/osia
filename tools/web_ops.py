"""
OSIA Web Pack (tools/web_ops.py):
3-tier cascading web_search + 4-tier cascading fetch_url with SSRF protection,
in-memory TTL caching, HTML/PDF extraction, and focus-aware chunk slicing.
"""

from collections import OrderedDict
import ipaddress
import logging
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import requests

load_dotenv(override=False)

logger = logging.getLogger(__name__)

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_BROWSER_HEADERS = {
    "User-Agent": _DEFAULT_USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_ANTIBOT_SIGNATURES = (
    "enable javascript and cookies to continue",
    "just a moment...",
    "checking your browser",
    "cf-browser-verification",
    "access denied",
    "pardon our interruption",
    "please verify you are a human",
)

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
}

_TIMELIMIT_MAP = {
    "day": "d",
    "week": "w",
    "month": "m",
    "year": "y",
}


class WebTTLCache:
    """Thread-safe in-memory LRU cache with fixed per-entry TTL."""

    def __init__(self, max_entries: int = 128, ttl_seconds: float = 900.0):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: "OrderedDict[Any, Tuple[float, Any]]" = OrderedDict()

    def get(self, key: Any) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            ts, value = entry
            if (now - ts) > self.ttl_seconds:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return dict(value) if isinstance(value, dict) else value

    def set(self, key: Any, value: Any) -> None:
        now = time.monotonic()
        cached_val = dict(value) if isinstance(value, dict) else value
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now, cached_val)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def __contains__(self, key: Any) -> bool:
        return self.get(key) is not None


# Shared 15-minute TTL cache (max 128 entries)
_web_cache = WebTTLCache(max_entries=128, ttl_seconds=900.0)

_session_lock = threading.Lock()
_http_session: Optional[requests.Session] = None


def _get_http_session() -> requests.Session:
    """Return a shared persistent requests.Session for connection reuse."""
    global _http_session
    with _session_lock:
        if _http_session is None:
            session = requests.Session()
            session.headers.update(_BROWSER_HEADERS)
            _http_session = session
        return _http_session


def _get_tavily_api_key() -> str:
    key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if not key:
        try:
            from dotenv import load_dotenv
            env_path = Path(__file__).resolve().parent.parent / ".env"
            if env_path.exists():
                load_dotenv(env_path, override=False)
                key = (os.getenv("TAVILY_API_KEY") or "").strip()
        except Exception:
            pass
    return key


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _strip_surrounding_quotes(text: str) -> str:
    s = (text or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1].strip()
    return s


def normalize_web_url(raw_url: str) -> str:
    """Normalize a URL string by stripping spaces and prepending https:// when no scheme is present."""
    url = _strip_surrounding_quotes(raw_url or "")
    if not url:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
        url = f"https://{url.lstrip('/')}"
    return url


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def validate_url_ssrf(url: str, resolve_dns: bool = True) -> Optional[str]:
    """Validate URL scheme and destination host against SSRF targets. Returns error message if blocked."""
    if not url:
        return "URL cannot be empty."

    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return f"Blocked unsafe URL scheme '{scheme or 'none'}'. Only http and https are allowed."

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return "Invalid URL: missing hostname."

    if (
        host in _BLOCKED_HOSTNAMES
        or host.endswith(".localhost")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        return f"SSRF protection blocked access to local/internal host '{host}'."

    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_forbidden_ip(ip_obj):
            return f"SSRF protection blocked access to private/loopback IP '{host}'."
        return None
    except ValueError:
        pass

    if not resolve_dns:
        return None

    # Best-effort DNS check to block hostnames resolving to loopback/private IPs
    try:
        addr_infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        for info in addr_infos:
            sockaddr = info[4]
            if not isinstance(sockaddr, tuple) or not sockaddr or not isinstance(sockaddr[0], str):
                continue
            resolved_ip = sockaddr[0].split("%")[0]
            try:
                ip_obj = ipaddress.ip_address(resolved_ip)
                if _is_forbidden_ip(ip_obj):
                    return (
                        f"SSRF protection blocked '{host}': resolves to "
                        f"private/loopback address '{resolved_ip}'."
                    )
            except ValueError:
                continue
    except socket.gaierror:
        # Allow network layer / mocked transport to handle unresolvable hosts cleanly
        pass
    except Exception:
        pass

    return None


def _is_valid_extracted_content(text: Optional[str], min_chars: int = 200) -> bool:
    if not text:
        return False
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False
    lowered = stripped[:2000].lower()
    if any(sig in lowered for sig in _ANTIBOT_SIGNATURES):
        # Reject anti-bot / Cloudflare interstitials unless substantial real content follows
        if len(stripped) < 1500:
            return False
    return True


def _rewrite_github_blob_url(url: str) -> str:
    match = re.match(
        r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$",
        url.strip(),
        re.IGNORECASE,
    )
    if not match:
        return url
    user, repo, branch, path = match.groups()
    return f"https://raw.githubusercontent.com/{user}/{repo}/{branch}/{path}"


def _display_domain(url: str) -> str:
    host = (urlparse(url).netloc or urlparse(url).path or url).strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host or url


def _clean_ddg_href(raw_href: str) -> str:
    href = (raw_href or "").strip()
    if href.startswith("//"):
        href = f"https:{href}"
    if "duckduckgo.com/l/?" in href:
        parsed = urlparse(href)
        uddg_vals = parse_qs(parsed.query).get("uddg")
        if uddg_vals:
            return unquote(uddg_vals[0])
    return href


# ---------------------------------------------------------------------------
# Tool 1: web_search (3-Tier Cascading Search)
# ---------------------------------------------------------------------------


class WebSearchSchema(BaseModel):
    query: str = Field(..., description="Web search query string.")
    max_results: int = Field(default=5, description="Maximum results to return (clamped to 1..8).")
    topic: Literal["general", "news"] = Field(
        default="general",
        description="Use 'news' for current events or breaking updates.",
    )
    time_range: Optional[Literal["day", "week", "month", "year"]] = Field(
        default=None,
        description="Optional recency filter: day, week, month, or year.",
    )
    search_depth: Optional[Literal["basic", "advanced"]] = Field(
        default=None,
        description="Optional Tavily search depth ('basic' or 'advanced'). Auto-upgrades to 'advanced' for complex, multi-part, or math/problem queries.",
    )


_COMPLEX_QUERY_RE = re.compile(
    r"\b(?:math|arithmetic|algebra|calculus|geometry|equation|problem|problems|question|questions|"
    r"puzzle|olympiad|proof|solve|calculate|compute|benchmark|compare|comparison|explain|tutorial|"
    r"examples?|exercises?|worksheet|practice|hard|challenging|tricky|step[- ]by[- ]step)\b",
    re.IGNORECASE,
)


def _choose_tavily_depth(query: str, requested_depth: Optional[str]) -> str:
    if requested_depth in ("basic", "advanced"):
        return requested_depth
    words = query.split()
    if len(words) >= 6 or _COMPLEX_QUERY_RE.search(query):
        return "advanced"
    return "basic"


def _search_tier1_tavily(
    query: str,
    max_results: int,
    topic: str,
    time_range: Optional[str],
    search_depth: str = "basic",
) -> Optional[Tuple[Optional[str], List[Dict[str, str]]]]:
    api_key = _get_tavily_api_key()
    if not api_key:
        return None

    payload: Dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "search_depth": search_depth,
        "topic": topic,
        "max_results": max_results,
        "include_answer": "advanced" if search_depth == "advanced" else True,
        "include_raw_content": False,
    }
    if time_range:
        payload["time_range"] = time_range

    try:
        resp = _get_http_session().post(
            "https://api.tavily.com/search",
            json=payload,
            timeout=15 if search_depth == "advanced" else 10,
        )
        if resp.status_code in (401, 403, 429, 432) or resp.status_code >= 400:
            logger.warning(
                "Tavily search HTTP %s for query %r; falling back to DuckDuckGo.",
                resp.status_code,
                query,
            )
            return None
        data = resp.json()
        answer = (data.get("answer") or "").strip() or None
        raw_results = data.get("results") or []
        items = [
            {
                "title": str(r.get("title") or "Untitled").strip(),
                "url": str(r.get("url") or "").strip(),
                "snippet": str(r.get("content") or r.get("snippet") or "").strip(),
            }
            for r in raw_results[:max_results]
            if isinstance(r, dict) and (r.get("url") or r.get("content") or r.get("title"))
        ]
        if not items and not answer:
            logger.warning("Tavily search returned empty payload; falling back to DuckDuckGo.")
            return None
        return answer, items
    except Exception as exc:
        logger.warning("Tavily search failed (%s); falling back to DuckDuckGo.", exc)
        return None


def _search_tier2_ddg(
    query: str,
    max_results: int,
    topic: str,
    time_range: Optional[str],
) -> Optional[List[Dict[str, str]]]:
    try:
        try:
            from ddgs import DDGS
            try:
                from ddgs.exceptions import RatelimitException
            except Exception:
                RatelimitException = Exception  # type: ignore[assignment,misc]
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore[import-not-found]
            try:
                from duckduckgo_search.exceptions import RatelimitException  # type: ignore[import-not-found]
            except Exception:
                RatelimitException = Exception  # type: ignore[assignment,misc]
    except ImportError as exc:
        logger.warning("DDGS library unavailable (%s); falling back to DDG HTML.", exc)
        return None

    tl = _TIMELIMIT_MAP.get(time_range) if time_range else None

    try:
        client = DDGS(timeout=6)
        kwargs: Dict[str, Any] = {"max_results": max_results}
        if tl:
            kwargs["timelimit"] = tl

        raw_items = (
            list(client.news(query, **kwargs))
            if topic == "news"
            else list(client.text(query, **kwargs))
        )
        items = []
        for r in raw_items[:max_results]:
            if not isinstance(r, dict):
                continue
            title = str(r.get("title") or "Untitled").strip()
            url = str(r.get("href") or r.get("url") or "").strip()
            snippet = str(r.get("body") or r.get("snippet") or r.get("content") or "").strip()
            if title or url or snippet:
                items.append({"title": title, "url": url, "snippet": snippet})

        if not items:
            logger.warning("DuckDuckGo search returned 0 results; falling back to DDG HTML.")
            return None
        return items
    except RatelimitException as exc:
        logger.warning("DuckDuckGo ratelimit hit (%s); falling back to DDG HTML.", exc)
        return None
    except Exception as exc:
        logger.warning("DuckDuckGo search error (%s); falling back to DDG HTML.", exc)
        return None


def _parse_ddg_html_results(html_text: str, max_results: int) -> List[Dict[str, str]]:
    soup = BeautifulSoup(html_text, "html.parser")
    items: List[Dict[str, str]] = []

    for block in soup.select(".result"):
        title_el = block.select_one(".result__title a") or block.select_one("a.result__a") or block.select_one(".result__title")
        snippet_el = block.select_one(".result__snippet")
        url_el = block.select_one(".result__url")

        title = title_el.get_text(" ", strip=True) if title_el else ""
        href = ""
        if title_el and hasattr(title_el, "get"):
            href = str(title_el.get("href") or "").strip()
        if not href and url_el:
            href = url_el.get_text(" ", strip=True)
            if href and not href.startswith(("http://", "https://")):
                href = f"https://{href}"
        href = _clean_ddg_href(href)
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""

        if title or href or snippet:
            items.append({"title": title or "Untitled", "url": href, "snippet": snippet})
        if len(items) >= max_results:
            break

    return items


def _search_tier3_ddg_html(
    query: str,
    max_results: int,
    time_range: Optional[str],
) -> Optional[List[Dict[str, str]]]:
    data: Dict[str, str] = {"q": query}
    if time_range and time_range in _TIMELIMIT_MAP:
        data["df"] = _TIMELIMIT_MAP[time_range]

    try:
        resp = _get_http_session().post(
            "https://html.duckduckgo.com/html/",
            data=data,
            headers=_BROWSER_HEADERS,
            timeout=6,
        )
        if resp.status_code >= 400:
            logger.warning("DuckDuckGo HTML Lite returned HTTP %s.", resp.status_code)
            return None
        items = _parse_ddg_html_results(resp.text, max_results)
        return items or None
    except Exception as exc:
        logger.warning("DuckDuckGo HTML Lite failed (%s).", exc)
        return None


def _format_search_digest(
    engine: str,
    query: str,
    answer: Optional[str],
    items: List[Dict[str, str]],
) -> str:
    lines: List[str] = [f'[Search Engine: {engine} | Query: "{query}"]']
    if answer:
        lines.append(f"Synthesized Summary: {answer}")
    lines.append("")

    for idx, item in enumerate(items, start=1):
        title = item.get("title") or "Untitled"
        url = item.get("url") or ""
        snippet = re.sub(r"\s+", " ", (item.get("snippet") or "")).strip()
        max_snip = 900 if engine == "tavily" else 500
        if len(snippet) > max_snip:
            snippet = snippet[:max_snip - 3].rstrip() + "..."
        lines.append(f"{idx}. **{title}**")
        lines.append(f"   URL: {url}")
        lines.append(f"   Snippet: {snippet}")
        lines.append("")

    return "\n".join(lines).strip()


def web_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news"] = "general",
    time_range: Optional[Literal["day", "week", "month", "year"]] = None,
    search_depth: Optional[Literal["basic", "advanced"]] = None,
) -> Dict[str, Any]:
    """Search the web via a 3-tier cascade (Tavily -> DuckDuckGo -> DDG HTML Lite) with TTL caching."""
    clean_query = _strip_surrounding_quotes(query)
    if not clean_query:
        return {"ok": False, "error": "Search query cannot be empty."}

    clamped_results = max(1, min(8, max_results))
    topic_norm = "news" if topic == "news" else "general"
    tr_norm = time_range if time_range in _TIMELIMIT_MAP else None
    depth_norm = _choose_tavily_depth(clean_query, search_depth)

    cache_key = (
        "web_search",
        clean_query.lower(),
        depth_norm,
        topic_norm,
        tr_norm or "",
        clamped_results,
    )
    cached = _web_cache.get(cache_key)
    if cached is not None:
        cached["cached"] = True
        return cached

    engine_used = ""
    answer: Optional[str] = None
    items: Optional[List[Dict[str, str]]] = None

    # Tier 1: Tavily Search API (primary; auto-advanced for complex/math queries)
    t1 = _search_tier1_tavily(clean_query, clamped_results, topic_norm, tr_norm, search_depth=depth_norm)
    if t1 is not None:
        answer, items = t1
        engine_used = "tavily"

    # Tier 2: DuckDuckGo Search (ddgs)
    if items is None:
        t2 = _search_tier2_ddg(clean_query, clamped_results, topic_norm, tr_norm)
        if t2 is not None:
            items = t2
            engine_used = "duckduckgo"

    # Tier 3: DuckDuckGo HTML Lite fallback
    if items is None:
        t3 = _search_tier3_ddg_html(clean_query, clamped_results, tr_norm)
        if t3 is not None:
            items = t3
            engine_used = "ddg_html"

    if not items and not answer:
        return {
            "ok": False,
            "query": clean_query,
            "error": f"All web search tiers failed or returned no results for '{clean_query}'.",
        }

    items = items or []
    digest = _format_search_digest(engine_used, clean_query, answer, items)
    sources = [
        {
            "title": item.get("title") or _display_domain(item["url"]),
            "url": item["url"],
            "domain": _display_domain(item["url"]),
        }
        for item in items
        if item.get("url")
    ]
    result = {
        "ok": True,
        "engine": engine_used,
        "search_depth": depth_norm if engine_used == "tavily" else "basic",
        "query": clean_query,
        "topic": topic_norm,
        "result_count": len(items),
        "cached": False,
        "content": digest,
        "sources": sources,
    }
    _web_cache.set(cache_key, result)
    return dict(result)


# ---------------------------------------------------------------------------
# Tool 2: fetch_url (4-Tier Smart Webpage Extractor + Focus Slicing)
# ---------------------------------------------------------------------------


class FetchUrlSchema(BaseModel):
    url: str = Field(..., description="HTTP or HTTPS URL of the webpage or document to fetch.")
    focus_query: Optional[str] = Field(
        default=None,
        description="Optional keyword or topic to extract matching sections from long pages.",
    )
    max_tokens: int = Field(
        default=2000,
        description="Maximum tokens of page content to return (clamped to 500..4000).",
    )


def _extract_pdf_bytes(content_bytes: bytes, url: str) -> Optional[str]:
    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    try:
        from document_engine import document_engine
    except ImportError:
        from backend.document_engine import document_engine  # type: ignore[import-not-found]

    filename = os.path.basename(urlparse(url).path) or "downloaded.pdf"
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    doc_res = document_engine.process_document(content_bytes, filename, "pdf", privacy_mode=True)
    return (doc_res.markdown or "").strip() or None


def _html_to_markdown_bs4(html_text: str) -> str:
    """Fallback HTML-to-Markdown stripper removing navigation/script chrome cleanly."""
    soup = BeautifulSoup(html_text or "", "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "svg", "noscript"]):
        tag.decompose()

    blocks: List[str] = []
    seen_lines = set()
    root = soup.body or soup
    for el in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "pre", "p", "li", "blockquote"]):
        # Skip elements nested inside an already-rendered pre/blockquote/li parent
        if el.find_parent(["pre", "blockquote"]) and el.name != "pre":
            continue
        name = el.name or ""
        if name.startswith("h") and len(name) == 2 and name[1].isdigit():
            level = int(name[1])
            txt = el.get_text(" ", strip=True)
            if txt:
                line = f"{'#' * level} {txt}"
                blocks.append(line)
        elif name == "pre":
            code_txt = el.get_text("\n").strip("\n")
            if code_txt:
                blocks.append(f"```\n{code_txt}\n```")
        elif name == "li":
            txt = el.get_text(" ", strip=True)
            if txt and txt not in seen_lines:
                seen_lines.add(txt)
                blocks.append(f"- {txt}")
        elif name == "blockquote":
            txt = el.get_text(" ", strip=True)
            if txt:
                blocks.append(f"> {txt}")
        else:
            txt = el.get_text(" ", strip=True)
            if txt and txt not in seen_lines:
                seen_lines.add(txt)
                blocks.append(txt)

    if not blocks:
        raw_text = root.get_text("\n", strip=True)
        return re.sub(r"\n{3,}", "\n\n", raw_text).strip()

    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(blocks)).strip()


def _fetch_tier1_local(target_url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Returns (extracted_markdown, extraction_tier, raw_html_for_fallback).
    0 API credits.
    """
    fetch_target = _rewrite_github_blob_url(target_url)
    is_github_raw = fetch_target != target_url or "raw.githubusercontent.com" in fetch_target.lower()

    try:
        resp = _get_http_session().get(
            fetch_target,
            headers=_BROWSER_HEADERS,
            timeout=6,
            allow_redirects=True,
        )
    except Exception as exc:
        logger.warning("Tier 1 fetch failed for %s (%s).", target_url, exc)
        return None, None, None

    final_url = getattr(resp, "url", "") or fetch_target
    if final_url != fetch_target:
        redirect_err = validate_url_ssrf(final_url)
        if redirect_err:
            raise PermissionError(redirect_err)

    if resp.status_code >= 400:
        logger.warning("Tier 1 fetch HTTP %s for %s.", resp.status_code, final_url)
        return None, None, None

    content_type = (resp.headers.get("Content-Type") or "").lower()
    raw_bytes = resp.content or b""

    # PDF routing through OSIA's existing DocumentEngine
    if "application/pdf" in content_type or (
        urlparse(final_url).path.lower().endswith(".pdf") and raw_bytes[:4] == b"%PDF"
    ):
        try:
            pdf_md = _extract_pdf_bytes(raw_bytes, final_url)
            if pdf_md:
                return pdf_md, "local_pdf", None
        except Exception as exc:
            logger.warning("PDF extraction failed for %s (%s).", final_url, exc)
            return None, None, None

    html_or_text = resp.text or ""
    if is_github_raw or any(
        ct in content_type for ct in ("text/plain", "text/markdown", "application/json")
    ):
        stripped = html_or_text.strip()
        if stripped and _is_valid_extracted_content(stripped, min_chars=1):
            return stripped, ("github_raw" if is_github_raw else "raw_text"), None

    raw_html = html_or_text
    try:
        import trafilatura

        extracted = trafilatura.extract(
            raw_html,
            url=final_url,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_comments=False,
        )
        if _is_valid_extracted_content(extracted, min_chars=200):
            return extracted.strip(), "local_trafilatura", raw_html  # type: ignore[union-attr]
    except ImportError:
        logger.warning("trafilatura not installed; falling through Tier 1.")
    except Exception as exc:
        logger.warning("trafilatura extraction error for %s (%s).", final_url, exc)

    return None, None, raw_html


def _fetch_tier2_jina(target_url: str) -> Optional[str]:
    try:
        resp = _get_http_session().get(
            f"https://r.jina.ai/{target_url}",
            headers={
                **_BROWSER_HEADERS,
                "X-Return-Format": "markdown",
                "Accept": "text/markdown,text/plain;q=0.9,*/*;q=0.8",
            },
            timeout=8,
        )
        if resp.status_code >= 400:
            logger.warning("Tier 2 Jina Reader HTTP %s for %s.", resp.status_code, target_url)
            return None
        if _is_valid_extracted_content(resp.text, min_chars=200):
            return resp.text.strip()
    except Exception as exc:
        logger.warning("Tier 2 Jina Reader failed for %s (%s).", target_url, exc)
    return None


def _fetch_tier3_tavily(target_url: str) -> Optional[str]:
    api_key = _get_tavily_api_key()
    if not api_key:
        return None

    try:
        resp = _get_http_session().post(
            "https://api.tavily.com/extract",
            json={"api_key": api_key, "urls": [target_url]},
            timeout=8,
        )
        if resp.status_code >= 400:
            logger.warning("Tier 3 Tavily Extract HTTP %s for %s.", resp.status_code, target_url)
            return None
        data = resp.json()
        results = data.get("results") or []
        if results and isinstance(results[0], dict):
            raw_content = str(results[0].get("raw_content") or "").strip()
            if _is_valid_extracted_content(raw_content, min_chars=50):
                return raw_content
    except Exception as exc:
        logger.warning("Tier 3 Tavily Extract failed for %s (%s).", target_url, exc)
    return None


def _split_markdown_sections(markdown_text: str) -> Tuple[List[Dict[str, str]], List[str]]:
    """Split Markdown into heading-aware sections while extracting all #/##/### headings."""
    lines = markdown_text.splitlines()
    sections: List[Dict[str, str]] = []
    headings: List[str] = []

    current_heading = ""
    current_lines: List[str] = []
    in_code_block = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if not in_code_block:
            h_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if h_match:
                if len(h_match.group(1)) <= 3:
                    headings.append(stripped)
                if current_lines or current_heading:
                    text_block = "\n".join(current_lines).strip()
                    if text_block:
                        sections.append({"heading": current_heading, "text": text_block})
                current_heading = stripped
                current_lines = [line]
                continue

        current_lines.append(line)

    if current_lines or current_heading:
        text_block = "\n".join(current_lines).strip()
        if text_block:
            sections.append({"heading": current_heading, "text": text_block})

    # If a single section is oversized (e.g., headingless wall of text), split into paragraph chunks
    refined: List[Dict[str, str]] = []
    for sec in sections:
        if _estimate_tokens(sec["text"]) <= 600:
            refined.append(sec)
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", sec["text"]) if p.strip()]
        buf: List[str] = []
        buf_tokens = 0
        for p in paras:
            p_tok = _estimate_tokens(p)
            if buf and (buf_tokens + p_tok) > 450:
                refined.append({"heading": sec["heading"], "text": "\n\n".join(buf)})
                buf = [p]
                buf_tokens = p_tok
            else:
                buf.append(p)
                buf_tokens += p_tok
        if buf:
            refined.append({"heading": sec["heading"], "text": "\n\n".join(buf)})

    return refined, headings


def _score_sections_bm25(sections: List[Dict[str, str]], focus_query: str) -> List[float]:
    """Score sections using BM25 + heading overlap + exact phrase bonus."""
    query_clean = (focus_query or "").strip().lower()
    query_terms = [t for t in re.findall(r"[a-z0-9_]+", query_clean) if len(t) > 1]
    if not query_terms:
        query_terms = query_clean.split()
    if not query_terms or not sections:
        return [0.0 for _ in sections]

    tokenized_docs = [re.findall(r"[a-z0-9_]+", s["text"].lower()) for s in sections]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)
    k1 = 1.5
    b = 0.75

    df: Dict[str, int] = {}
    for term in set(query_terms):
        df[term] = sum(1 for doc in tokenized_docs if term in doc)

    scores: List[float] = []
    for sec, doc in zip(sections, tokenized_docs):
        dl = max(1, len(doc))
        tf_counts: Dict[str, int] = {}
        for tok in doc:
            tf_counts[tok] = tf_counts.get(tok, 0) + 1

        bm25 = 0.0
        for term in query_terms:
            freq = tf_counts.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            bm25 += idf * ((freq * (k1 + 1.0)) / max(1e-6, denom))

        heading_l = sec.get("heading", "").lower()
        body_l = sec.get("text", "").lower()
        if query_clean in heading_l:
            bm25 += 8.0
        elif query_clean in body_l:
            bm25 += 4.0
        else:
            heading_hits = sum(1 for t in set(query_terms) if t in heading_l)
            bm25 += heading_hits * 2.0

        scores.append(bm25)

    return scores


def _slice_markdown_for_budget(
    markdown_text: str,
    focus_query: Optional[str],
    max_tokens: int,
) -> Tuple[str, bool]:
    """Slice extracted Markdown to fit within max_tokens, preserving TOC or focus matches."""
    if _estimate_tokens(markdown_text) <= max_tokens:
        return markdown_text, False

    sections, headings = _split_markdown_sections(markdown_text)
    if not sections:
        char_cap = max_tokens * 4
        return markdown_text[:char_cap].rstrip() + "\n\n[... Truncated ...]", True

    # No focus_query: return intro / top sections + TOC of remaining headings
    if not focus_query or not focus_query.strip():
        toc_lines = [f"- {h}" for h in headings[:40]]
        toc_block = (
            "\n\n---\n## Document Headings (Remaining Sections)\n" + "\n".join(toc_lines)
            if toc_lines
            else ""
        )
        toc_tokens = _estimate_tokens(toc_block)
        body_budget = max(200, max_tokens - min(toc_tokens, max_tokens // 3))

        chosen: List[str] = []
        used = 0
        for sec in sections:
            sec_tok = _estimate_tokens(sec["text"])
            if used + sec_tok <= body_budget:
                chosen.append(sec["text"])
                used += sec_tok
            elif not chosen:
                char_cap = max(200, body_budget * 4)
                chosen.append(sec["text"][:char_cap].rstrip() + "\n[... Section truncated ...]")
                used = body_budget
                break
            else:
                break

        result_text = "\n\n".join(chosen)
        if toc_block and (_estimate_tokens(result_text) + toc_tokens) <= max_tokens:
            result_text += toc_block
        elif toc_lines:
            remaining_budget = max(80, max_tokens - _estimate_tokens(result_text))
            compact_toc = "\n\n---\n## Document Headings\n" + "\n".join(toc_lines)
            if _estimate_tokens(compact_toc) <= remaining_budget:
                result_text += compact_toc
            else:
                result_text += "\n\n---\n## Document Headings\n" + "\n".join(toc_lines[:10])
        return result_text.strip(), True

    # Focus-aware slicing: page intro + top-scoring matching sections
    scores = _score_sections_bm25(sections, focus_query)
    selected_indices: List[int] = [0]
    intro_text = sections[0]["text"]
    intro_cap_tokens = max(120, int(max_tokens * 0.25))
    if _estimate_tokens(intro_text) > intro_cap_tokens:
        intro_text = intro_text[: intro_cap_tokens * 4].rstrip() + "\n[... Intro truncated ...]"
    used_tokens = _estimate_tokens(intro_text)

    ranked_indices = sorted(
        (i for i in range(1, len(sections))),
        key=lambda idx: (scores[idx], -idx),
        reverse=True,
    )

    chosen_sections: Dict[int, str] = {0: intro_text}
    for idx in ranked_indices:
        if scores[idx] <= 0 and len(chosen_sections) > 1:
            break
        sec_text = sections[idx]["text"]
        sec_tok = _estimate_tokens(sec_text)
        if used_tokens + sec_tok <= max_tokens:
            chosen_sections[idx] = sec_text
            used_tokens += sec_tok
            selected_indices.append(idx)
        elif len(chosen_sections) == 1 and sec_tok > (max_tokens - used_tokens):
            avail_chars = max(200, (max_tokens - used_tokens) * 4 - 40)
            chosen_sections[idx] = sec_text[:avail_chars].rstrip() + "\n[... Section truncated ...]"
            used_tokens = max_tokens
            selected_indices.append(idx)
            break

    ordered_parts = [chosen_sections[i] for i in sorted(chosen_sections)]
    output_text = "\n\n".join(ordered_parts)

    if headings:
        toc_block = "\n\n---\n## Page Headings\n" + "\n".join(f"- {h}" for h in headings[:25])
        if _estimate_tokens(output_text) + _estimate_tokens(toc_block) <= max_tokens:
            output_text += toc_block

    return output_text.strip(), True


def fetch_url(
    url: str,
    focus_query: Optional[str] = None,
    max_tokens: int = 2000,
) -> Dict[str, Any]:
    """Fetch and convert a webpage or PDF to clean Markdown using a 4-tier cascade."""
    normalized_url = normalize_web_url(url)
    ssrf_error = validate_url_ssrf(normalized_url, resolve_dns=False)
    if ssrf_error:
        return {"ok": False, "url": normalized_url, "error": ssrf_error}

    clamped_tokens = max(500, min(4000, max_tokens))
    focus_norm = (focus_query or "").strip()

    final_cache_key = ("fetch_url", normalized_url, focus_norm.lower(), clamped_tokens)
    cached_final = _web_cache.get(final_cache_key)
    if cached_final is not None:
        cached_final["cached"] = True
        return cached_final

    dns_ssrf_error = validate_url_ssrf(normalized_url, resolve_dns=True)
    if dns_ssrf_error:
        return {"ok": False, "url": normalized_url, "error": dns_ssrf_error}

    raw_cache_key = ("fetch_raw", normalized_url)
    cached_raw = _web_cache.get(raw_cache_key)

    extracted_md: Optional[str] = None
    tier_used = ""

    if isinstance(cached_raw, dict) and cached_raw.get("markdown"):
        extracted_md = str(cached_raw["markdown"])
        tier_used = str(cached_raw.get("tier") or "cache")
    else:
        raw_html: Optional[str] = None
        try:
            # Tier 1: Local fast fetch + trafilatura / GitHub raw / PDF parser
            extracted_md, tier_used, raw_html = _fetch_tier1_local(normalized_url)
        except PermissionError as sec_exc:
            return {"ok": False, "url": normalized_url, "error": str(sec_exc)}

        # Tier 2: Jina Reader free Markdown API
        if not extracted_md:
            extracted_md = _fetch_tier2_jina(normalized_url)
            if extracted_md:
                tier_used = "jina_reader"

        # Tier 3: Tavily Extract API (1 credit, only when key present)
        if not extracted_md:
            extracted_md = _fetch_tier3_tavily(normalized_url)
            if extracted_md:
                tier_used = "tavily_extract"

        # Tier 4: Offline/keyless BeautifulSoup tag-stripper fallback
        if not extracted_md and raw_html:
            stripped_md = _html_to_markdown_bs4(raw_html)
            if stripped_md:
                extracted_md = stripped_md
                tier_used = "bs4_fallback"

        if not extracted_md:
            return {
                "ok": False,
                "url": normalized_url,
                "error": f"Unable to extract readable content from '{normalized_url}' across all 4 tiers.",
            }

        _web_cache.set(raw_cache_key, {"markdown": extracted_md, "tier": tier_used})

    sliced_md, truncated = _slice_markdown_for_budget(
        extracted_md, focus_query=focus_norm or None, max_tokens=clamped_tokens
    )
    domain_label = _display_domain(normalized_url)
    result = {
        "ok": True,
        "url": normalized_url,
        "tier": tier_used,
        "truncated": truncated,
        "cached": False,
        "content": sliced_md,
        "sources": [{"title": domain_label, "url": normalized_url, "domain": domain_label}],
    }
    _web_cache.set(final_cache_key, result)
    return dict(result)


# ---------------------------------------------------------------------------
# Tool Registry Hook
# ---------------------------------------------------------------------------


def register_web_ops_tools(registry: Any) -> None:
    """Register web_search and fetch_url tools under the 'core' domain pack."""
    registry.register(
        name="web_search",
        description="Search the web for current facts, news, or documentation.",
        schema=WebSearchSchema,
        func=web_search,
        is_destructive=False,
        domain="core",
        parameter_aliases={
            "q": "query",
            "search_query": "query",
            "keyword": "query",
            "keywords": "query",
            "num_results": "max_results",
            "limit": "max_results",
            "k": "max_results",
        },
    )
    registry.register(
        name="fetch_url",
        description="Fetch and extract clean Markdown from a webpage, GitHub file, or PDF URL.",
        schema=FetchUrlSchema,
        func=fetch_url,
        is_destructive=False,
        domain="web",
        parameter_aliases={
            "link": "url",
            "webpage": "url",
            "uri": "url",
            "href": "url",
            "target_url": "url",
            "query": "focus_query",
            "focus": "focus_query",
            "topic": "focus_query",
        },
    )
