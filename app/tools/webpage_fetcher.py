"""Safe webpage content fetcher using HTTPX and BeautifulSoup."""

import ipaddress
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")


def validate_public_url(url: str) -> str:
    """Validate that a URL uses HTTP(S) and resolves only to public IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only public HTTP(S) URLs are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not allowed.")

    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(BLOCKED_HOST_SUFFIXES):
        raise ValueError("Internal network destinations are blocked.")

    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addr_info = socket.getaddrinfo(host, None)
            addresses = [ipaddress.ip_address(item[4][0]) for item in addr_info]
        except socket.gaierror as exc:
            raise ValueError("URL host could not be resolved.") from exc

    if not addresses or any(not addr.is_global for addr in addresses):
        raise ValueError("Internal network destinations are blocked.")

    return url


async def fetch_page(url: str, timeout: float = 12.0, max_chars: int = 12000) -> dict:
    """Fetch a public HTML page and return cleaned readable text."""
    safe_url = validate_public_url(url)

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            headers={"User-Agent": "MarketPulseResearch/1.0"},
        ) as client:
            response = await client.get(safe_url)
            response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise TimeoutError(f"Page fetch timed out after {timeout}s.") from exc
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"Page fetch failed with HTTP {exc.response.status_code}.") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Page fetch network error: {exc}") from exc

    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type:
        raise ValueError("URL did not return an HTML page.")

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else safe_url
    cleaned_text = " ".join(soup.get_text(" ", strip=True).split())[:max_chars]
    if not cleaned_text:
        raise ValueError("Page contained no readable text.")

    return {
        "title": title[:300],
        "url": safe_url,
        "text": cleaned_text,
        "status": response.status_code,
    }
