import requests
from markitdown import MarkItDown

DESKTOP_CHROME_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_web_session = requests.Session()
_web_session.headers.update({"User-Agent": DESKTOP_CHROME_USER_AGENT})

# Single shared MarkItDown converter for files and web URLs
shared_markitdown = MarkItDown(requests_session=_web_session)

__all__ = ["DESKTOP_CHROME_USER_AGENT", "shared_markitdown"]
