"""
test_web_pack.py — Verification suite for OSIA Web Pack (tools/web_ops.py)
and Domain-Pack gateway integration (tools/tool_registry.py).
"""

import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tools.tool_registry import CANONICAL_PACK_ORDER, tool_registry
import tools.web_ops as web_ops
from tools.web_ops import _web_cache, fetch_url, web_search


@pytest.fixture(autouse=True)
def clear_web_cache():
    _web_cache.clear()
    yield
    _web_cache.clear()


class TestGatewayRoutingAndCoercion:
    def test_web_pack_registered_and_non_destructive(self):
        assert "web" in CANONICAL_PACK_ORDER
        registered = tool_registry.get_all_tool_names()
        assert "web_search" in registered
        assert "fetch_url" in registered
        assert tool_registry.is_destructive("web_search") is False
        assert tool_registry.is_destructive("fetch_url") is False

        # Verify web_search and fetch_url are registered with domain="core"
        assert tool_registry._tools["web_search"]["domain"] == "core"
        assert tool_registry._tools["fetch_url"]["domain"] == "core"

        # Verify get_time is NOT registered in "core"
        assert tool_registry._tools["get_time"]["domain"] != "core"

        proj_root = Path(__file__).resolve().parent.parent
        default_persona = json.loads(
            (proj_root / "personas" / "default.json").read_text(encoding="utf-8")
        )
        assert "web_search" in default_persona["tools"]
        assert "fetch_url" in default_persona["tools"]
        assert "get_time" not in default_persona["tools"]

    def test_router_triggers_for_urls_and_search_queries(self):
        persona_tools = ["get_time", "web_search", "fetch_url", "read_file"]

        # 1. web_search and fetch_url are in "core" and are ALWAYS returned on any prompt
        core_tools = tool_registry.get_tools_for_packs(["core"], persona_tools)
        assert "web_search" in core_tools
        assert "fetch_url" in core_tools
        assert "memory_query" in core_tools
        assert "get_time" not in core_tools

        # 2. On casual prompts (no web regex matches), "core" pack is active and yields web tools
        packs_casual = tool_registry.resolve_active_tool_packs(
            "Hey, how is your day going?",
            "conversational",
            persona_tools,
        )
        assert "core" in packs_casual
        tools_casual = tool_registry.get_tools_for_packs(packs_casual, persona_tools)
        assert "web_search" in tools_casual
        assert "fetch_url" in tools_casual
        assert "memory_query" in tools_casual
        assert "get_time" not in tools_casual

        # 3. For any other prompt, get_tools_for_packs on ["core"] always returns web_search/fetch_url without regex
        packs_url = tool_registry.resolve_active_tool_packs(
            "Can you read https://example.com and summarize it?",
            "general",
            persona_tools,
        )
        assert "core" in packs_url
        tools_url = tool_registry.get_tools_for_packs(packs_url, persona_tools)
        assert "web_search" in tools_url
        assert "fetch_url" in tools_url
        assert "get_time" not in tools_url

        # 4. Even if persona_tools explicitly contains get_time, get_time is never returned for "core"
        core_with_time_persona = tool_registry.get_tools_for_packs(["core"], ["get_time", "read_file"])
        assert "get_time" not in core_with_time_persona
        assert "web_search" in core_with_time_persona
        assert "fetch_url" in core_with_time_persona

    def test_parameter_alias_and_type_coercion(self):
        name_s, args_s, err_s = tool_registry.validate_and_coerce_call(
            "web_search", {"q": "test", "limit": "3"}
        )
        assert err_s is None
        assert name_s == "web_search"
        assert args_s is not None
        assert args_s["query"] == "test"
        assert args_s["max_results"] == 3

        name_f, args_f, err_f = tool_registry.validate_and_coerce_call(
            "fetch_url", {"link": "example.com"}
        )
        assert err_f is None
        assert name_f == "fetch_url"
        assert args_f is not None
        assert args_f["url"] == "https://example.com"

    def test_output_projection_budgets(self):
        long_text = "word " * 3000  # ~3750 estimated tokens

        proj_search = tool_registry.project_tool_output(
            "web_search",
            {
                "ok": True,
                "content": long_text,
                "sources": [{"title": "Wikipedia", "url": "https://en.wikipedia.org/wiki/OS", "domain": "en.wikipedia.org"}],
            },
        )
        assert "sources" not in proj_search
        assert proj_search.get("truncated") is True
        assert (len(proj_search["content"]) // 4) <= 1300  # 1,200-token cap + marker

        proj_fetch = tool_registry.project_tool_output(
            "fetch_url",
            {
                "ok": True,
                "content": long_text,
                "sources": [{"title": "nvidia.com", "url": "https://www.nvidia.com/en-us/", "domain": "nvidia.com"}],
            },
        )
        assert "sources" not in proj_fetch
        assert proj_fetch.get("truncated") is True
        assert (len(proj_fetch["content"]) // 4) <= 2600  # 2,500-token cap + marker


class TestSSRFProtection:
    @pytest.mark.parametrize(
        "blocked_url",
        [
            "http://127.0.0.1:5001/v1/models",
            "http://localhost:5003/api/generate",
            "http://0.0.0.0:8000/",
            "http://192.168.1.1/router",
            "http://10.0.0.5/internal",
            "http://172.16.0.10/status",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
        ],
    )
    def test_ssrf_blocks_before_network(self, monkeypatch, blocked_url):
        mock_session = MagicMock()
        mock_session.get.side_effect = AssertionError("Network must never be called for blocked URLs!")
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session)

        res = fetch_url(blocked_url)
        assert res["ok"] is False
        assert "error" in res
        mock_session.get.assert_not_called()


class TestSearchCascadeAndCache:
    def test_search_tier_cascade_tavily_429_to_ddg_to_html(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-fake-key-for-test")

        ddg_html = """
        <html><body>
          <div class="result">
            <h2 class="result__title">
              <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F">
                Python 3 Documentation
              </a>
            </h2>
            <a class="result__snippet">Official Python language reference and library docs.</a>
          </div>
        </body></html>
        """

        post_calls = []
        mock_session = MagicMock()

        def fake_post(url, **kwargs):
            post_calls.append(url)
            if "api.tavily.com/search" in url:
                return SimpleNamespace(status_code=429, json=lambda: {}, text="rate limited")
            if "html.duckduckgo.com/html" in url:
                return SimpleNamespace(status_code=200, text=ddg_html)
            raise AssertionError(f"Unexpected POST url: {url}")

        mock_session.post.side_effect = fake_post
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session)
        # Force Tier 2 DDG API to fail/return empty so Tier 3 HTML Lite handles it
        monkeypatch.setattr(web_ops, "_search_tier2_ddg", lambda *args, **kwargs: None)

        res1 = web_search('"Python 3 docs"', max_results=3)
        assert res1["ok"] is True
        assert res1["engine"] == "ddg_html"
        assert res1["cached"] is False
        assert "https://docs.python.org/3/" in res1["content"]
        assert len(post_calls) == 2  # Tier 1 Tavily (429) -> Tier 3 DDG HTML

        # Repeat call must hit _web_cache in < 1ms with 0 extra network calls
        t0 = time.perf_counter()
        res2 = web_search("Python 3 docs", max_results=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res2["ok"] is True
        assert res2["cached"] is True
        assert elapsed_ms < 5.0
        assert len(post_calls) == 2

    def test_search_tier1_tavily_success_and_keyless_tier2(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-valid-mock")
        mock_session = MagicMock()
        mock_session.post.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "answer": "OSIA uses a 3-tier cascading search engine.",
                "results": [
                    {
                        "title": "OSIA Architecture",
                        "url": "https://example.org/osia",
                        "content": "Details about Web Pack caching and tiers.",
                    }
                ],
            },
        )
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session)

        res = web_search("OSIA web pack", max_results=5)
        assert res["ok"] is True
        assert res["engine"] == "tavily"
        assert "Synthesized Summary: OSIA uses a 3-tier cascading search engine." in res["content"]

        # Without TAVILY_API_KEY, Tier 1 is skipped cleanly and Tier 2 runs
        _web_cache.clear()
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.setattr(
            web_ops,
            "_search_tier2_ddg",
            lambda q, mr, tp, tr: [
                {"title": "DDG Result", "url": "https://example.org/ddg", "snippet": "From Tier 2 DDG"}
            ],
        )
        res_nokey = web_search("OSIA web pack", max_results=5)
        assert res_nokey["ok"] is True
        assert res_nokey["engine"] == "duckduckgo"


class TestFetchCascadeFocusSlicingAndCache:
    def test_github_raw_rewrite_and_cache(self, monkeypatch):
        called_urls = []
        mock_session = MagicMock()

        def fake_get(url, **kwargs):
            called_urls.append(url)
            return SimpleNamespace(
                status_code=200,
                url=url,
                headers={"Content-Type": "text/plain; charset=utf-8"},
                content=b"# Sample Repo\n\nprint('hello')\n",
                text="# Sample Repo\n\nprint('hello')\n",
            )

        mock_session.get.side_effect = fake_get
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session)

        res = fetch_url("https://github.com/octocat/Hello-World/blob/main/README.md")
        assert res["ok"] is True
        assert res["tier"] == "github_raw"
        assert called_urls == [
            "https://raw.githubusercontent.com/octocat/Hello-World/main/README.md"
        ]

        # Repeat fetch hits cache (< 5ms, 0 new HTTP GETs)
        t0 = time.perf_counter()
        res_cached = fetch_url("https://github.com/octocat/Hello-World/blob/main/README.md")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res_cached["cached"] is True
        assert elapsed_ms < 5.0
        assert len(called_urls) == 1

    def test_fetch_tier_cascade_cloudflare_jina_tavily_bs4(self, monkeypatch):
        cf_html = "<html><body><h1>Just a moment...</h1><p>Enable JavaScript and cookies to continue</p></body></html>"
        real_html = (
            "<html><head><style>.x{}</style><script>alert(1)</script></head>"
            "<body><nav>Home | About</nav><article><h2>Fallback Article</h2>"
            "<p>Meaningful body extracted offline by BS4 fallback.</p></article>"
            "<footer>Copyright</footer></body></html>"
        )

        # Case A: Tier 1 JS wall -> Tier 2 Jina Reader succeeds
        mock_session = MagicMock()
        mock_session.get.side_effect = [
            SimpleNamespace(
                status_code=200,
                url="https://example.com/spa",
                headers={"Content-Type": "text/html"},
                content=cf_html.encode(),
                text=cf_html,
            ),
            SimpleNamespace(
                status_code=200,
                url="https://r.jina.ai/https://example.com/spa",
                headers={"Content-Type": "text/markdown"},
                text="# Rendered SPA\n\n" + ("Clean markdown rendered via Jina Reader. " * 10),
            ),
        ]
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session)

        res_jina = fetch_url("https://example.com/spa")
        assert res_jina["ok"] is True
        assert res_jina["tier"] == "jina_reader"

        # Case B: Tier 1 empty -> Tier 2 Jina fails -> Tier 3 Tavily Extract succeeds
        _web_cache.clear()
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-extract-key")
        mock_session2 = MagicMock()
        mock_session2.get.side_effect = [
            SimpleNamespace(
                status_code=200,
                url="https://example.com/protected",
                headers={"Content-Type": "text/html"},
                content=b"<html><body></body></html>",
                text="<html><body></body></html>",
            ),
            SimpleNamespace(status_code=403, text="Forbidden"),
        ]
        mock_session2.post.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "results": [
                    {"raw_content": "Extracted cleanly via Tavily Extract API for protected page content."}
                ]
            },
        )
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session2)
        res_tavily = fetch_url("https://example.com/protected")
        assert res_tavily["ok"] is True
        assert res_tavily["tier"] == "tavily_extract"

        # Case C: Offline/keyless Tier 4 BS4 strips nav/script Chrome
        _web_cache.clear()
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        mock_session3 = MagicMock()
        mock_session3.get.side_effect = [
            SimpleNamespace(
                status_code=200,
                url="https://example.com/weird",
                headers={"Content-Type": "text/html"},
                content=real_html.encode(),
                text=real_html,
            ),
            SimpleNamespace(status_code=503, text=""),
        ]
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session3)
        res_bs4 = fetch_url("https://example.com/weird")
        assert res_bs4["ok"] is True
        assert res_bs4["tier"] == "bs4_fallback"
        assert "Fallback Article" in res_bs4["content"]
        assert "alert(1)" not in res_bs4["content"]
        assert "Home | About" not in res_bs4["content"]

    def test_focus_query_slicing_on_large_markdown(self, monkeypatch):
        filler_a = "\n".join(f"Paragraph A line {i} discussing unrelated introductory topics." for i in range(180))
        filler_b = "\n".join(f"Paragraph B line {i} discussing database backups and storage." for i in range(180))
        target_sec = (
            "## Response Projection\n\n"
            "Response Projection caps tool outputs at 1,200 tokens for web_search and 2,500 tokens for fetch_url.\n"
            "This keeps LLM prompts compact and prevents context window overflow."
        )
        filler_c = "\n".join(f"Paragraph C line {i} covering deployment notes and logging." for i in range(180))

        huge_md = (
            "# OSIA Engineering Spec\n\nOverview of OSIA backend subsystems.\n\n"
            f"## Section One\n\n{filler_a}\n\n"
            f"## Section Two\n\n{filler_b}\n\n"
            f"{target_sec}\n\n"
            f"## Section Four\n\n{filler_c}\n"
        )
        assert len(huge_md) // 4 > 4000

        mock_session = MagicMock()
        mock_session.get.return_value = SimpleNamespace(
            status_code=200,
            url="https://example.com/spec.md",
            headers={"Content-Type": "text/markdown"},
            content=huge_md.encode(),
            text=huge_md,
        )
        monkeypatch.setattr(web_ops, "_get_http_session", lambda: mock_session)

        # With focus_query="Response Projection", matching section is surfaced within max_tokens
        res_focus = fetch_url(
            "https://example.com/spec.md",
            focus_query="Response Projection",
            max_tokens=1000,
        )
        assert res_focus["ok"] is True
        assert res_focus["truncated"] is True
        assert "Response Projection" in res_focus["content"]
        assert "2,500 tokens for fetch_url" in res_focus["content"]
        assert (len(res_focus["content"]) // 4) <= 1050

        # Without focus_query, returns top + Table of Contents heading map
        res_toc = fetch_url(
            "https://example.com/spec.md",
            focus_query=None,
            max_tokens=1000,
        )
        assert res_toc["ok"] is True
        assert res_toc["truncated"] is True
        assert "## Document Headings" in res_toc["content"]
        assert "## Response Projection" in res_toc["content"]
