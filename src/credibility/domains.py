"""URL -> registered domain (e.g. https://www.thestar.com.my/news -> thestar.com.my)."""
from urllib.parse import urlparse

import tldextract

# suffix_list_urls=() -> use the Public Suffix List snapshot bundled with tldextract (no network call)
_extract = tldextract.TLDExtract(suffix_list_urls=())


def hostname(url_or_host: str) -> str:
    s = str(url_or_host or "").strip().lower()
    if not s:
        return ""
    if "://" not in s:
        s = "http://" + s
    return (urlparse(s).hostname or "").removeprefix("www.")


def registered_domain(url_or_host: str) -> str:
    """Domain a publisher registered: handles www., sub-domains and two-part suffixes (.com.my, .co.uk)."""
    host = hostname(url_or_host)
    if not host:
        return ""
    r = _extract(host)
    return r.top_domain_under_public_suffix or host


def host_and_path(url: str) -> str:
    """'medium.com/some-blog' style key, for blocklist entries that cover only part of a site."""
    s = str(url or "").strip().lower()
    if "://" not in s:
        s = "http://" + s
    p = urlparse(s)
    return ((p.hostname or "").removeprefix("www.") + p.path).rstrip("/")
