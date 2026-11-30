from __future__ import annotations

import ipaddress
import json
import os
import socket
from html.parser import HTMLParser
from typing import Literal, Optional
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

load_dotenv()

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 MarketSwarmBot/0.1"
)
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "15"))
MAX_PAGE_BYTES = 3_000_000

SearchProvider = Literal["auto", "tavily", "google"]


class ToolError(RuntimeError):
    pass


_retry = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, max=4),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
)



def _resolve_provider(provider: SearchProvider) -> str:
    if provider != "auto":
        return provider
    if os.getenv("TAVILY_API_KEY"):
        return "tavily"
    if os.getenv("GOOGLE_CSE_API_KEY") and os.getenv("GOOGLE_CSE_ID"):
        return "google"
    raise ToolError(
        "Brak skonfigurowanej wyszukiwarki: ustaw TAVILY_API_KEY albo "
        "GOOGLE_CSE_API_KEY i GOOGLE_CSE_ID."
    )


@_retry
def _search_tavily(query: str, max_results: int, topic: str, days: Optional[int]) -> list[dict]:
    from tavily import TavilyClient

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ToolError("Brak TAVILY_API_KEY.")
    kwargs = {"query": query, "max_results": max_results, "topic": topic, "search_depth": "advanced"}
    if topic == "news" and days:
        kwargs["days"] = days
    response = TavilyClient(api_key=api_key).search(**kwargs)
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
            "published": r.get("published_date"),
            "score": r.get("score"),
        }
        for r in response.get("results", [])
    ]


@_retry
def _search_google(query: str, max_results: int, days: Optional[int]) -> list[dict]:
    api_key, cse_id = os.getenv("GOOGLE_CSE_API_KEY"), os.getenv("GOOGLE_CSE_ID")
    if not (api_key and cse_id):
        raise ToolError("Brak GOOGLE_CSE_API_KEY lub GOOGLE_CSE_ID.")
    params = {"key": api_key, "cx": cse_id, "q": query, "num": min(max_results, 10)}
    if days:
        params["dateRestrict"] = f"d{days}"
    resp = requests.get(
        "https://www.googleapis.com/customsearch/v1", params=params, timeout=HTTP_TIMEOUT
    )
    if resp.status_code != 200:
        raise ToolError(f"Google CSE zwróciło HTTP {resp.status_code}.")
    return [
        {"title": i.get("title", ""), "url": i.get("link", ""), "snippet": i.get("snippet", "")}
        for i in resp.json().get("items", [])
    ]


def search_web(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    days: Optional[int] = None,
    provider: SearchProvider = "auto",
) -> list[dict]:
    query = (query or "").strip()
    if not query:
        raise ToolError("Puste zapytanie wyszukiwania.")
    max_results = max(1, min(int(max_results), 10))
    if _resolve_provider(provider) == "tavily":
        return _search_tavily(query, max_results, topic, days)
    return _search_google(query, max_results, days)



_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe", "template"}
_BLOCK_TAGS = {"p", "div", "section", "article", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "main"}
_VOID_TAGS = {"br", "img", "meta", "link", "input", "hr", "source", "area", "base", "col", "embed", "param", "track", "wbr"}


# zwykły html.parser zamiast bs4, żeby nie dokładać zależności
class _TextExtractor(HTMLParser):

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title = ""
        self.description = ""
        self.chunks: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in _SKIP_TAGS and tag not in _VOID_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "meta" and (a.get("name") or a.get("property", "")).lower() in {"description", "og:description"}:
            self.description = self.description or (a.get("content") or "").strip()
        elif tag == "a" and a.get("href", "").startswith("http"):
            self.links.append(a["href"])
        if tag in _BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        if tag in _BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.chunks.append(data)

    def text(self) -> str:
        raw = "".join(self.chunks)
        lines = (" ".join(line.split()) for line in raw.splitlines())
        return "\n".join(line for line in lines if line)


def _validate_url(url: str) -> str:
    # tylko http(s) i publiczne IP, żeby agent nie chodził po sieci lokalnej
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ToolError(f"Nieprawidłowy URL: {url!r}")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise ToolError(f"Nie można rozwiązać hosta {parsed.hostname}.") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ToolError(f"Odmowa pobrania adresu wewnętrznego: {parsed.hostname}")
    return parsed.geturl()


@_retry
def _http_get(url: str) -> requests.Response:
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        timeout=HTTP_TIMEOUT,
        stream=True,
    )
    resp.raw.decode_content = True
    resp._content = resp.raw.read(MAX_PAGE_BYTES, decode_content=True)
    return resp


def fetch_page(url: str, max_chars: int = 8000) -> dict:
    url = _validate_url(url)
    resp = _http_get(url)
    if resp.status_code >= 400:
        raise ToolError(f"HTTP {resp.status_code} dla {url}")
    ctype = resp.headers.get("Content-Type", "")
    if "html" not in ctype and "text" not in ctype:
        raise ToolError(f"Nieobsługiwany typ treści '{ctype}' dla {url}")

    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding
    parser = _TextExtractor()
    parser.feed(resp.text)
    text = parser.text()
    return {
        "url": resp.url,
        "title": parser.title.strip(),
        "description": parser.description,
        "text": text[:max_chars],
        "truncated": len(text) > max_chars,
        "links": list(dict.fromkeys(parser.links))[:20],
    }




def _as_tool_output(fn, *args, **kwargs) -> str:
    try:
        return json.dumps(fn(*args, **kwargs), ensure_ascii=False)
    except ToolError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


@tool("web_search")
def web_search_tool(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    days: Optional[int] = None,
) -> str:
    """Search the web for up-to-date market information.

    Args:
        query: Precise search query (company, product, market, metric, region, year).
        max_results: Number of results to return (1-10).
        topic: "news" for recent news, "finance" for financial data, otherwise "general".
        days: Optionally restrict results to the last N days.
    """
    return _as_tool_output(search_web, query, max_results=max_results, topic=topic, days=days)


@tool("fetch_webpage")
def fetch_webpage_tool(url: str, max_chars: int = 8000) -> str:
    """Download a web page and return its readable text content (title, description, text, links).

    Args:
        url: Full http(s) URL of the page to read.
        max_chars: Maximum number of characters of page text to return.
    """
    return _as_tool_output(fetch_page, url, max_chars=max_chars)


ALL_TOOLS = [web_search_tool, fetch_webpage_tool]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
