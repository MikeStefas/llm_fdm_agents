import atexit
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Callable, TypeVar
from urllib.parse import urljoin, urlparse
import uuid
import warnings

from bs4 import BeautifulSoup
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
import requests
import wikipedia

from harness.tools.doc_reader_tools import _format_text_window
from harness.utils.markitdown_config import (
    DESKTOP_CHROME_USER_AGENT,
    shared_markitdown,
)
from harness.utils.vcr_config import CACHE_ROOT, my_vcr
from harness.utils.workspace import SHARED_DIR

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, Page, Playwright, Response

warnings.filterwarnings("ignore", category=DeprecationWarning)

wikipedia.set_user_agent("GAIABenchmarkBot/1.0 (mike.research@gmail.com)")

_markitdown_web_converter = shared_markitdown

PLAYWRIGHT_HAR_DIR = os.path.join(CACHE_ROOT, "playwright_har")
DEFAULT_VIEWPORT = {"width": 1280, "height": 800}
NAVIGATE_TIMEOUT_MS = 15_000
NAVIGATE_NETWORKIDLE_MS = 3_000
CLICK_TIMEOUT_MS = 5_000
POST_CLICK_EVENT_WAIT_MS = 500
POST_CLICK_LOAD_MS = 5_000
POST_CLICK_NETWORKIDLE_MS = 1_500
MAX_EXTRACTED_TEXT_CHARS = 12_000
MAX_HYPERLINKS_COUNT = 150
MAX_HYPERLINKS_CHARS = 8_000

_T = TypeVar("_T")


def _get_playwright_cache_mode() -> str:
    """Return normalized Playwright HAR cache mode from PLAYWRIGHT_CACHE_MODE.

    Defaults to "auto" (VCR-style new_episodes caching, ON by default).

    Supported values:
    - "auto" / "new_episodes" (default): replay cached HAR entries if present and
      append newly discovered requests; otherwise record a fresh HAR
    - "record": record/overwrite HAR requests and flush on context close
    - "replay": replay matching requests from HAR with not_found="fallback"
    - "off" / "none" / "false" / "0": disable HAR caching
    """
    raw = os.getenv("PLAYWRIGHT_CACHE_MODE", "auto").strip().lower()
    if raw in {"", "auto", "new_episodes"}:
        return "auto"
    if raw in {"off", "none", "false", "0"}:
        return "off"
    if raw in {"record", "replay"}:
        return raw
    warnings.warn(
        f"Unknown PLAYWRIGHT_CACHE_MODE={raw!r}; defaulting to 'auto'.",
        stacklevel=2,
    )
    return "auto"


def _resolve_har_path(session_id: str | None) -> str:
    """Resolve target HAR path from PLAYWRIGHT_HAR_PATH or cache/playwright_har/."""
    explicit_path = os.getenv("PLAYWRIGHT_HAR_PATH", "").strip()
    if explicit_path:
        return os.path.abspath(explicit_path)
    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", (session_id or "default")).strip("_") or "default"
    return os.path.join(PLAYWRIGHT_HAR_DIR, f"{safe_id}.har")


def _har_entry_key(entry: dict[str, Any]) -> tuple[str, str, str]:
    req = entry.get("request", {})
    post_data = req.get("postData")
    post_text = post_data.get("text", "") if isinstance(post_data, dict) else ""
    return (
        str(req.get("method", "GET")).upper(),
        str(req.get("url", "")),
        str(post_text),
    )


def _is_cacheable_har_entry(entry: dict[str, Any]) -> bool:
    status = entry.get("response", {}).get("status", 0)
    return isinstance(status, int) and 0 < status < 500 and status != 429


def _is_valid_har_file(har_path: str) -> bool:
    if not os.path.exists(har_path) or os.path.getsize(har_path) == 0:
        return False
    try:
        with open(har_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and isinstance(data.get("log", {}).get("entries"), list)
    except Exception:
        return False


def _sanitize_har_file(har_path: str) -> None:
    """Drop aborted/transient-error entries from a recorded HAR file."""
    if not _is_valid_har_file(har_path):
        return
    try:
        with open(har_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data["log"]["entries"]
        filtered = [e for e in entries if _is_cacheable_har_entry(e)]
        if not filtered:
            os.remove(har_path)
            return
        if len(filtered) != len(entries):
            data["log"]["entries"] = filtered
            with open(har_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
    except Exception:
        pass


def _merge_har_files(main_har_path: str, partial_har_path: str) -> None:
    """Merge newly observed cacheable HAR entries from partial_har_path into main_har_path."""
    if not _is_valid_har_file(main_har_path) or not _is_valid_har_file(partial_har_path):
        return
    try:
        with open(main_har_path, "r", encoding="utf-8") as f:
            main_har = json.load(f)
        with open(partial_har_path, "r", encoding="utf-8") as f:
            partial_har = json.load(f)

        main_entries = [e for e in main_har["log"]["entries"] if _is_cacheable_har_entry(e)]
        seen = {_har_entry_key(e) for e in main_entries}
        changed = len(main_entries) != len(main_har["log"]["entries"])
        for entry in partial_har["log"]["entries"]:
            if not _is_cacheable_har_entry(entry):
                continue
            key = _har_entry_key(entry)
            if key not in seen:
                main_entries.append(entry)
                seen.add(key)
                changed = True

        if changed:
            main_har["log"]["entries"] = main_entries
            with open(main_har_path, "w", encoding="utf-8") as f:
                json.dump(main_har, f)
    except Exception:
        pass


def _is_valid_http_url(url: str) -> bool:
    """Return True if url is an http:// or https:// URL with a network location."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _safe_page_title(page: "Page") -> str:
    try:
        return page.title() or "(no title)"
    except Exception:
        return "(unavailable)"


def _extract_clean_text_from_html(
    html_content: str,
    max_chars: int = MAX_EXTRACTED_TEXT_CHARS,
    start_char: int = 0,
) -> str:
    """Strip non-content and hidden elements from HTML and return a paginated text slice."""
    soup = BeautifulSoup(html_content, "lxml")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    for hidden_tag in soup.select("[hidden], [aria-hidden='true']"):
        if hidden_tag.parent is not None:
            hidden_tag.decompose()

    text = "\n".join(soup.stripped_strings)
    if not text:
        return ""
    return _format_text_window(text, start_char=start_char, max_chars=max_chars)


def _extract_hyperlinks_from_html(
    html_content: str,
    base_url: str,
    absolute_urls: bool = True,
    max_links: int = MAX_HYPERLINKS_COUNT,
    max_chars: int = MAX_HYPERLINKS_CHARS,
) -> str:
    """Extract ordered, deduplicated hyperlinks capped to avoid context bloat."""
    soup = BeautifulSoup(html_content, "lxml")
    seen: set[str] = set()
    links: list[str] = []

    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href", "")).strip()
        if not href or href == "#" or href.lower().startswith("javascript:"):
            continue
        resolved = urljoin(base_url, href) if absolute_urls else href
        if resolved not in seen:
            seen.add(resolved)
            links.append(resolved)

    if not links:
        return "[]"

    total_links = len(links)
    kept = links[:max_links]
    truncated = total_links > max_links

    serialized = json.dumps(kept)
    while kept and len(serialized) > max_chars:
        kept.pop()
        truncated = True
        serialized = json.dumps(kept)

    if not truncated:
        return serialized

    notice = f"\n\n[Truncated: showing {len(kept)} of {total_links} unique hyperlinks]"
    if len(serialized) + len(notice) <= max_chars:
        return serialized + notice

    while kept and len(json.dumps(kept)) + len(notice) > max_chars:
        kept.pop()
        notice = f"\n\n[Truncated: showing {len(kept)} of {total_links} unique hyperlinks]"
    return json.dumps(kept) + notice


class _PlaywrightBrowserManager:
    """Lazy, single-worker Playwright manager preserving sync API thread affinity.

    All Playwright sync objects (`Playwright`, `Browser`, `BrowserContext`, `Page`) are
    created and accessed strictly on one dedicated worker thread so callers inside an
    active asyncio event loop or across threads never violate thread affinity or crash.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._headless: bool = True
        self._session_id: str | None = None

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._active_page: Page | None = None
        self._pending_har: tuple[str, str | None] | None = None

    def set_headless(self, headless: bool) -> None:
        with self._lock:
            self._headless = headless

    def set_session_id(self, session_id: str | None) -> None:
        with self._lock:
            self._session_id = session_id

    def _ensure_executor_locked(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="playwright-browser",
            )
        return self._executor

    def _run_on_worker(self, fn: Callable[[], _T]) -> _T:
        with self._lock:
            executor = self._ensure_executor_locked()
            future = executor.submit(fn)
        return future.result()

    def _ensure_browser_on_worker(self) -> "Browser":
        if self._playwright is None:
            from playwright.sync_api import sync_playwright

            self._playwright = sync_playwright().start()

        if self._browser is None or not self._browser.is_connected():
            launch_args = ["--disable-blink-features=AutomationControlled"]
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                launch_args.append("--no-sandbox")
            self._browser = self._playwright.chromium.launch(
                headless=self._headless,
                args=launch_args,
            )
        return self._browser

    def _configure_har_on_worker(self, context: "BrowserContext", cache_mode: str) -> None:
        self._pending_har = None
        if cache_mode == "off":
            return

        har_path = _resolve_har_path(self._session_id)
        har_dir = os.path.dirname(har_path)
        if har_dir:
            os.makedirs(har_dir, exist_ok=True)

        if cache_mode == "record":
            context.route_from_har(
                har_path,
                update=True,
                update_content="embed",
                update_mode="minimal",
                not_found="fallback",
            )
            self._pending_har = (har_path, None)
        elif cache_mode == "replay":
            if _is_valid_har_file(har_path):
                context.route_from_har(har_path, not_found="fallback")
        elif cache_mode in {"auto", "new_episodes"}:
            if _is_valid_har_file(har_path):
                partial_path = f"{har_path}.{uuid.uuid4().hex}.partial.har"
                try:
                    context.route_from_har(har_path, not_found="fallback")
                    context.route_from_har(
                        partial_path,
                        update=True,
                        update_content="embed",
                        update_mode="minimal",
                        not_found="fallback",
                    )
                    self._pending_har = (har_path, partial_path)
                except Exception:
                    self._pending_har = None
            else:
                context.route_from_har(
                    har_path,
                    update=True,
                    update_content="embed",
                    update_mode="minimal",
                    not_found="fallback",
                )
                self._pending_har = (har_path, None)

    def _ensure_context_on_worker(self) -> "BrowserContext":
        browser = self._ensure_browser_on_worker()
        if self._context is not None:
            try:
                if self._context in browser.contexts:
                    return self._context
            except Exception:
                pass
            self._context = None
            self._active_page = None

        cache_mode = _get_playwright_cache_mode()
        context_kwargs: dict[str, Any] = {
            "user_agent": DESKTOP_CHROME_USER_AGENT,
            "viewport": DEFAULT_VIEWPORT,
            "locale": "en-US",
        }
        if cache_mode != "off":
            context_kwargs["service_workers"] = "block"

        context = browser.new_context(**context_kwargs)
        self._configure_har_on_worker(context, cache_mode)
        self._context = context
        return context

    def _ensure_page_on_worker(self) -> "Page":
        context = self._ensure_context_on_worker()
        if self._active_page is not None and not self._active_page.is_closed():
            return self._active_page

        open_pages = [page for page in context.pages if not page.is_closed()]
        self._active_page = open_pages[-1] if open_pages else context.new_page()
        return self._active_page

    def _wait_for_settle(self, page: "Page", dom_timeout_ms: int, net_timeout_ms: int) -> None:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        try:
            page.wait_for_load_state("domcontentloaded", timeout=dom_timeout_ms)
        except (PlaywrightTimeoutError, Exception):
            pass

        try:
            page.wait_for_load_state("networkidle", timeout=net_timeout_ms)
        except (PlaywrightTimeoutError, Exception):
            pass

    def _close_context_on_worker(self) -> None:
        pending_har = self._pending_har
        self._pending_har = None

        if self._context is not None:
            try:
                for page in list(self._context.pages):
                    try:
                        if not page.is_closed():
                            page.close()
                    except Exception:
                        pass
                self._context.close()
            except Exception:
                pass
            finally:
                self._context = None
                self._active_page = None

        if pending_har is not None:
            main_har, partial_har = pending_har
            if partial_har is None:
                _sanitize_har_file(main_har)
            else:
                try:
                    _merge_har_files(main_har, partial_har)
                finally:
                    if os.path.exists(partial_har):
                        try:
                            os.remove(partial_har)
                        except OSError:
                            pass

        if self._browser is not None:
            try:
                for ctx in list(self._browser.contexts):
                    try:
                        ctx.close()
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                if not self._browser.is_connected():
                    self._browser = None
            except Exception:
                self._browser = None

    def _close_all_on_worker(self) -> None:
        self._close_context_on_worker()
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            finally:
                self._browser = None

        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            finally:
                self._playwright = None

    def navigate(self, url: str) -> str:
        clean_url = url.strip()
        if not _is_valid_http_url(clean_url):
            return (
                f"Error: Invalid URL '{url}'. Only 'http://' and 'https://' URLs with a valid host are supported."
            )

        def _op() -> str:
            from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

            page = self._ensure_page_on_worker()
            try:
                response = page.goto(
                    clean_url,
                    wait_until="domcontentloaded",
                    timeout=NAVIGATE_TIMEOUT_MS,
                )
            except PlaywrightTimeoutError:
                return (
                    f"Navigation timed out after {NAVIGATE_TIMEOUT_MS}ms while loading {clean_url}.\n"
                    f"URL: {page.url}\n"
                    f"Status code: timeout\n"
                    f"Title: {_safe_page_title(page)}"
                )
            except Exception as e:
                return f"Error navigating to '{clean_url}': {e}"

            try:
                page.wait_for_load_state("networkidle", timeout=NAVIGATE_NETWORKIDLE_MS)
            except (PlaywrightTimeoutError, Exception):
                pass

            status = str(response.status) if response is not None else "unknown"
            return (
                f"Navigated to webpage.\n"
                f"URL: {page.url}\n"
                f"Status code: {status}\n"
                f"Title: {_safe_page_title(page)}"
            )

        return self._run_on_worker(_op)

    def extract_text(self, start_char: int = 0) -> str:
        if start_char < 0:
            return "Error: 'start_char' must be non-negative."

        def _op() -> str:
            page = self._ensure_page_on_worker()
            if page.url == "about:blank":
                return "No webpage loaded yet. Call 'navigate_browser' with a URL first."

            visible_text = ""
            try:
                raw_inner = page.inner_text("body", timeout=2000)
                lines = [line.strip() for line in raw_inner.splitlines() if line.strip()]
                visible_text = "\n".join(lines)
            except Exception:
                visible_text = ""

            if visible_text:
                return _format_text_window(
                    visible_text,
                    start_char=start_char,
                    max_chars=MAX_EXTRACTED_TEXT_CHARS,
                )

            try:
                html_content = page.content()
            except Exception as e:
                return f"Error extracting text from '{page.url}': {e}"

            text = _extract_clean_text_from_html(
                html_content,
                max_chars=MAX_EXTRACTED_TEXT_CHARS,
                start_char=start_char,
            )
            return text or "(Page loaded but contained no visible text.)"

        return self._run_on_worker(_op)

    def click(self, selector: str) -> str:
        clean_selector = selector.strip()
        if not clean_selector:
            return "Error: 'selector' must be a non-empty selector string."

        def _op() -> str:
            from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

            page = self._ensure_page_on_worker()
            if page.url == "about:blank":
                return "No webpage loaded yet. Call 'navigate_browser' with a URL first."

            context = page.context
            prev_pages = set(context.pages)
            prev_url = page.url
            opened_pages: list[Page] = []
            nav_responses: list[tuple[str, int, Any]] = []

            def _on_page(new_page: "Page") -> None:
                opened_pages.append(new_page)

            def _on_response(resp: "Response") -> None:
                try:
                    if not resp.request.is_navigation_request():
                        return
                    resp_page = None
                    try:
                        frame = resp.frame
                        if frame.parent_frame is not None:
                            return
                        resp_page = frame.page
                    except Exception:
                        resp_page = None
                    nav_responses.append((resp.url, resp.status, resp_page))
                except Exception:
                    pass

            context.on("page", _on_page)
            context.on("response", _on_response)
            try:
                try:
                    locator = page.locator(clean_selector).filter(visible=True).first
                    locator.click(timeout=CLICK_TIMEOUT_MS)
                except PlaywrightTimeoutError:
                    return (
                        f"Unable to click on element '{clean_selector}' (timed out after {CLICK_TIMEOUT_MS}ms).\n"
                        f"URL: {page.url}\n"
                        f"Status code: none\n"
                        f"Title: {_safe_page_title(page)}"
                    )
                except Exception as e:
                    return f"Error clicking element '{clean_selector}' on '{page.url}': {e}"

                if not opened_pages and not nav_responses and page.url == prev_url:
                    try:
                        popup_page = context.wait_for_event("page", timeout=POST_CLICK_EVENT_WAIT_MS)
                        if popup_page not in opened_pages:
                            opened_pages.append(popup_page)
                    except (PlaywrightTimeoutError, Exception):
                        pass

                new_open_pages = [
                    p
                    for p in (opened_pages or [p for p in context.pages if p not in prev_pages])
                    if not p.is_closed()
                ]
                opened_new_tab = bool(new_open_pages)
                target_page = new_open_pages[-1] if opened_new_tab else page
                if target_page.is_closed():
                    open_pages = [p for p in context.pages if not p.is_closed()]
                    target_page = open_pages[-1] if open_pages else context.new_page()
                self._active_page = target_page

                self._wait_for_settle(target_page, POST_CLICK_LOAD_MS, POST_CLICK_NETWORKIDLE_MS)
            finally:
                try:
                    context.remove_listener("page", _on_page)
                except Exception:
                    pass
                try:
                    context.remove_listener("response", _on_response)
                except Exception:
                    pass

            target_url = target_page.url
            matching_statuses = [
                status
                for (resp_url, status, resp_page) in nav_responses
                if resp_page == target_page or (resp_page is None and resp_url == target_url)
            ] or [status for (_, status, _) in nav_responses]
            status = (
                str(matching_statuses[-1])
                if matching_statuses
                else "no navigation (in-page DOM update)"
            )
            tab_note = " (switched to new tab)" if opened_new_tab else ""
            return (
                f"Clicked element '{clean_selector}'{tab_note}.\n"
                f"URL: {target_page.url}\n"
                f"Status code: {status}\n"
                f"Title: {_safe_page_title(target_page)}"
            )

        return self._run_on_worker(_op)

    def extract_links(self, absolute_urls: bool = True) -> str:
        def _op() -> str:
            page = self._ensure_page_on_worker()
            if page.url == "about:blank":
                return "No webpage loaded yet. Call 'navigate_browser' with a URL first."
            try:
                html_content = page.content()
            except Exception as e:
                return f"Error extracting hyperlinks from '{page.url}': {e}"

            return _extract_hyperlinks_from_html(
                html_content,
                base_url=page.url,
                absolute_urls=absolute_urls,
            )

        return self._run_on_worker(_op)

    def reset_session(self, session_id: str | None = None) -> None:
        with self._lock:
            self._session_id = session_id
            executor = self._executor
            if executor is None:
                return
            try:
                future = executor.submit(self._close_context_on_worker)
            except RuntimeError:
                return
        future.result(timeout=15.0)

    def close(self) -> None:
        with self._lock:
            executor = self._executor
            self._executor = None
            if executor is None:
                return
            try:
                future = executor.submit(self._close_all_on_worker)
            except RuntimeError:
                return
        try:
            future.result(timeout=15.0)
        except Exception:
            pass
        finally:
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass


_browser_manager = _PlaywrightBrowserManager()


class NavigateBrowserInput(BaseModel):
    url: str = Field(description="The http:// or https:// URL to open in the browser.")


class ClickElementInput(BaseModel):
    selector: str = Field(
        description="CSS selector or Playwright selector (e.g. 'button#submit', 'text=Next') of the visible element to click."
    )


class ExtractHyperlinksInput(BaseModel):
    absolute_urls: bool = Field(
        default=True,
        description="Resolve relative links into full absolute URLs (default True).",
    )


class ExtractTextInput(BaseModel):
    start_char: int = Field(
        default=0,
        description="0-indexed character offset for paginated reading of long pages (default 0).",
    )


@tool("navigate_browser", args_schema=NavigateBrowserInput)
def navigate_browser(url: str) -> str:
    """Open an http/https URL in a real Chromium browser and return the final URL, HTTP status code, and page title.

    Use this for JavaScript-rendered SPAs, interactive pages, or URLs where readable_webpage failed or returned partial text.
    """
    return _browser_manager.navigate(url)


@tool("extract_text", args_schema=ExtractTextInput)
def extract_text(start_char: int = 0) -> str:
    """Extract clean visible text from the currently open browser webpage (max 12,000 chars per call; pass start_char to continue).

    Call after 'navigate_browser' or 'click_element'.
    """
    return _browser_manager.extract_text(start_char=start_char)


@tool("click_element", args_schema=ClickElementInput)
def click_element(selector: str) -> str:
    """Click a visible element matching the selector on the current webpage and return the resulting URL, status, and title.

    Handles both in-page DOM updates and new tabs/popups automatically.
    """
    return _browser_manager.click(selector)


@tool("extract_hyperlinks", args_schema=ExtractHyperlinksInput)
def extract_hyperlinks(absolute_urls: bool = True) -> str:
    """Extract deduplicated hyperlinks in DOM order from the currently open browser webpage (capped for context safety).

    Call after 'navigate_browser' or 'click_element'.
    """
    return _browser_manager.extract_links(absolute_urls=absolute_urls)


BROWSER_TOOLS = [
    navigate_browser,
    extract_text,
    click_element,
    extract_hyperlinks,
]


def get_playwright_tools(headless: bool = True):
    """Configure lazy Playwright headless mode and return the static list of browser @tool objects."""
    _browser_manager.set_headless(headless)
    return list(BROWSER_TOOLS)


def reset_browser_session(session_id: str | None = None) -> None:
    """Close the active Playwright BrowserContext (cookies, storage, tabs) without killing Chromium."""
    _browser_manager.reset_session(session_id=session_id)


def close_browser() -> None:
    """Shut down the lazy Playwright browser process and worker thread cleanly."""
    _browser_manager.close()


atexit.register(close_browser)

_raw_wiki_run = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=4000)
)
tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
_raw_tavily_search = TavilySearch(max_results=5, topic="general", tavily_api_key=tavily_key)


@tool
@my_vcr.use_cassette("tavily_search.yaml")
def tavily_search(query: str) -> str:
    """Searches the web using Tavily and returns titles, snippets, and page URLs."""
    max_retries = 6
    for attempt in range(max_retries + 1):
        try:
            res = _raw_tavily_search.invoke({"query": query})
            break
        except Exception as e:
            if attempt == max_retries:
                raise
            print(f"[Tavily] Error ({e}), retrying in 45s ({attempt + 1}/{max_retries})...")
            time.sleep(45)
    if isinstance(res, dict):
        results = res.get("results", [])
        formatted = []
        for item in results:
            title = item.get("title", "")
            url = item.get("url", "")
            desc = item.get("content", "")[:200]
            formatted.append(f"Title: {title}\nSnippet: {desc}\nLink: {url}")
        return "\n\n".join(formatted) if formatted else "No results found."
    return str(res)


@tool
@my_vcr.use_cassette("wikipedia.yaml")
def wikipedia_tool(query: str) -> str:
    """Searches Wikipedia for the given query and returns page summaries."""
    return _raw_wiki_run.invoke(query)


@tool
@my_vcr.use_cassette("webpage_to_markdown.yaml")
def readable_webpage(url: str) -> str:
    """Fetches a static webpage URL and converts its content into clean, readable Markdown text and tables (max 12,000 chars).

    Prefer this first for static HTML/articles; use 'navigate_browser' if the page requires JavaScript or interaction.
    """
    try:
        clean_url = url.strip()
        result = _markitdown_web_converter.convert(clean_url)
        content = result.text_content or ""
        return content[:12000] if len(content) > 12000 else content
    except Exception as e:
        return f"Error converting webpage to markdown: {e}"


@tool
@my_vcr.use_cassette("file_downloads.yaml")
def file_from_url(url: str) -> str:
    """Downloads a file from a URL to the shared workspace directory and returns its path."""
    try:
        headers = {"User-Agent": DESKTOP_CHROME_USER_AGENT}
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
        _, ext = os.path.splitext(url.split("?")[0])
        with tempfile.NamedTemporaryFile(dir=SHARED_DIR, delete=False, suffix=ext or ".tmp") as tmp:
            tmp.write(response.content)
            tmp_path = tmp.name
        os.chmod(tmp_path, 0o666)
        return tmp_path
    except Exception as e:
        return f"Error downloading file: {e}"


WEB_SEARCH_TOOLS = [
    tavily_search,
    wikipedia_tool,
    readable_webpage,
    file_from_url,
    *BROWSER_TOOLS,
]

__all__ = [
    "WEB_SEARCH_TOOLS",
    "BROWSER_TOOLS",
    "get_playwright_tools",
    "navigate_browser",
    "extract_text",
    "click_element",
    "extract_hyperlinks",
    "reset_browser_session",
    "close_browser",
    "tavily_search",
    "wikipedia_tool",
    "readable_webpage",
    "file_from_url",
]
