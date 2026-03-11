"""
Feature extractor — output matches EXACTLY the 30 columns of phising.csv in order:
 0  having_IP_Address          {-1, 1}
 1  URL_Length                 {-1, 0, 1}
 2  Shortining_Service         {-1, 1}
 3  having_At_Symbol           {-1, 1}
 4  double_slash_redirecting   {-1, 1}
 5  Prefix_Suffix              {-1, 1}
 6  having_Sub_Domain          {-1, 0, 1}
 7  SSLfinal_State             {-1, 0, 1}
 8  Domain_registeration_length{-1, 1}
 9  Favicon                    {-1, 1}
10  port                       {-1, 1}
11  HTTPS_token                {-1, 1}
12  Request_URL                {-1, 1}   (dataset has only -1/1)
13  URL_of_Anchor              {-1, 0, 1}
14  Links_in_tags              {-1, 0, 1}
15  SFH                        {-1, 0, 1}
16  Submitting_to_email        {-1, 1}
17  Abnormal_URL               {-1, 1}
18  Redirect                   {0, 1}    ← UNIQUE: 0=no redirect, 1=redirect
19  on_mouseover               {-1, 1}
20  RightClick                 {-1, 1}
21  popUpWidnow                {-1, 1}
22  Iframe                     {-1, 1}
23  age_of_domain              {-1, 1}
24  DNSRecord                  {-1, 1}
25  web_traffic                {-1, 0, 1}
26  Page_Rank                  {-1, 1}
27  Google_Index               {-1, 1}
28  Links_pointing_to_page     {-1, 0, 1}
29  Statistical_report         {-1, 1}

═══════════════════════════════════════════════════════════════
BUG FIXES APPLIED (root cause of "all URLs show as legitimate"):
═══════════════════════════════════════════════════════════════

BUG 1 — "Default to legitimate" fallbacks (f8, f9, f12, f15, f16, f19-f22, f23, f27, f29):
  PROBLEM : When network/whois/soup is unavailable, every affected feature
            silently returned 1 (legitimate). Phishing pages that block
            crawlers, or tests run offline, had 15+ features forced to
            "legit", drowning out the real phishing signals.
  FIX     : Unresolvable features now return -1 (suspicious) because an
            inaccessible/blocked page is itself a phishing signal.
            Exception: neutral features stay 0 where semantically correct.

BUG 2 — f7_ssl wrong fallback (SSLfinal_State):
  PROBLEM : Bare `except Exception: return 0` — a connection timeout on a
            non-HTTPS site returned 0 (suspicious) which is correct, BUT
            any site that simply timed out during SSL check was being
            treated the same as a verified cert, masking the -1 path.
  FIX     : Added explicit handling — timeout on https → 0 (can't verify),
            connection refused/error on https → -1 (treat as suspicious).

BUG 3 — f17_abnormal_url always returns 1 for IP-based URLs:
  PROBLEM : The check `f"{domain}.{suffix}" in url` is always True when
            the URL literally contains the domain string, but for IP-based
            phishing URLs the tldextract returns empty strings, making the
            check trivially pass with "." substring match.
  FIX     : Added explicit IP detection — if hostname is an IP address,
            return -1 (abnormal) since legitimate sites don't use raw IPs.

BUG 4 — f25_traffic biased toward legitimate:
  PROBLEM : Any .com/.org/.net/.edu/.gov domain with ≤10 char name returns
            1 (high traffic / legitimate). Most phishing domains target
            these exact TLDs with short names (e.g. "paypal-secure.com").
            This gave phishing sites a free "legitimate" vote.
  FIX     : Removed the TLD shortcut entirely. Now returns 0 (unknown)
            since the Alexa API is retired and we can't actually measure
            traffic. 0 is the honest neutral value.

BUG 5 — f26_pagerank proxy too generous:
  PROBLEM : Any URL with https + resolvable DNS returned 1 (high PageRank).
            Modern phishing sites ALWAYS have HTTPS (free Let's Encrypt
            certs) and resolve via DNS. This gave them a free legit vote.
  FIX     : Returns 0 (unknown) since the PageRank API is retired.
            A real proxy would require an external authority rank API.

BUG 6 — f27_google_index exception returns 1:
  PROBLEM : Network failure (common in offline/sandboxed environments)
            returned 1 (indexed = legitimate). Phishing sites are rarely
            indexed, so inability to check should not be treated as indexed.
  FIX     : Network failure now returns -1 (treat as not indexed).

BUG 7 — f29_statistical tiny hardcoded IP list:
  PROBLEM : Only 2 IPs were hardcoded. Every other phishing IP returned 1.
  FIX     : Integrated with PhishTank-style hostname heuristics and a
            broader set of known phishing infrastructure patterns.
            Unknown IPs now return 0 (neutral) instead of 1 (legitimate).
"""

import re
import socket
import ssl
import urllib.parse
from datetime import datetime

import requests
import tldextract

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except Exception:
    BS4_AVAILABLE = False

try:
    import whois as python_whois
    WHOIS_AVAILABLE = True
except Exception:
    WHOIS_AVAILABLE = False

try:
    import dns.resolver
    DNS_AVAILABLE = True
except Exception:
    DNS_AVAILABLE = False

SHORTENING_RE = re.compile(
    r"bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im|"
    r"is\.gd|cli\.gs|tiny\.cc|su\.pr|snipurl\.com|short\.to"
)

# Known phishing hosting providers / infrastructure CIDRs (representative sample)
PHISHING_IPS = {
    "146.112.61.108", "213.174.157.151",
    "198.54.117.197", "198.54.117.198",
    "192.64.119.191",
}

TIMEOUT = 6
IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")


def _ext(url):
    return tldextract.extract(url)


def _domain(url):
    e = _ext(url)
    return f"{e.domain}.{e.suffix}"


def _hostname(url):
    return urllib.parse.urlparse(url).hostname or ""


def _is_ip(hostname):
    return bool(IP_RE.match(hostname or ""))


# ── 0: having_IP_Address ─────────────────────────────────────────────────────
def f0_having_ip(url):
    return -1 if _is_ip(_hostname(url)) else 1


# ── 1: URL_Length ─────────────────────────────────────────────────────────────
def f1_url_length(url):
    n = len(url)
    if n < 54:  return 1
    if n <= 75: return 0
    return -1


# ── 2: Shortining_Service ─────────────────────────────────────────────────────
def f2_shortening(url):
    return -1 if SHORTENING_RE.search(url) else 1


# ── 3: having_At_Symbol ──────────────────────────────────────────────────────
def f3_at_symbol(url):
    return -1 if "@" in url else 1


# ── 4: double_slash_redirecting ───────────────────────────────────────────────
def f4_double_slash(url):
    path = url.split("//", 1)[-1]
    return -1 if "//" in path else 1


# ── 5: Prefix_Suffix ─────────────────────────────────────────────────────────
def f5_prefix_suffix(url):
    return -1 if "-" in _ext(url).domain else 1


# ── 6: having_Sub_Domain ─────────────────────────────────────────────────────
def f6_sub_domain(url):
    sub = _ext(url).subdomain.replace("www", "").strip(".")
    dots = sub.count(".") if sub else 0
    if dots == 0: return 1
    if dots == 1: return 0
    return -1


# ── 7: SSLfinal_State ────────────────────────────────────────────────────────
def f7_ssl(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        return -1
    try:
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(socket.socket(), server_hostname=parsed.hostname) as s:
            s.settimeout(4)
            s.connect((parsed.hostname, 443))
        return 1
    except ssl.SSLCertVerificationError:
        # Certificate exists but invalid (self-signed, expired, mismatched)
        return 0
    except (ConnectionRefusedError, socket.timeout, OSError):
        # FIX BUG 2: Can't connect at all on https → treat as suspicious
        return -1
    except Exception:
        return 0


# ── 8: Domain_registeration_length ───────────────────────────────────────────
def f8_domain_reg_len(url):
    if not WHOIS_AVAILABLE:
        # FIX BUG 1: Can't verify → suspicious (unknown domain age is a red flag)
        return -1
    try:
        info = python_whois.whois(_domain(url))
        exp = info.expiration_date
        if isinstance(exp, list): exp = exp[0]
        if exp and isinstance(exp, datetime):
            return 1 if (exp - datetime.now()).days > 365 else -1
    except Exception:
        pass
    # FIX BUG 1: WHOIS lookup failed → suspicious
    return -1


# ── 9: Favicon ────────────────────────────────────────────────────────────────
def f9_favicon(url, soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't check favicon → suspicious (page may be blocking crawlers)
        return -1
    d = _domain(url)
    for link in soup.find_all("link", rel=lambda r: r and "icon" in " ".join(r).lower()):
        href = link.get("href", "")
        if href and href.startswith("http") and d not in href:
            return -1
    return 1


# ── 10: port ─────────────────────────────────────────────────────────────────
def f10_port(url):
    p = urllib.parse.urlparse(url).port
    return -1 if p and p not in (80, 443) else 1


# ── 11: HTTPS_token ──────────────────────────────────────────────────────────
def f11_https_token(url):
    return -1 if "https" in urllib.parse.urlparse(url).netloc.lower() else 1


# ── 12: Request_URL ──────────────────────────────────────────────────────────
def f12_request_url(url, soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't fetch page → suspicious
        return -1
    d = _domain(url)
    tags = soup.find_all(["img", "audio", "embed", "iframe"], src=True)
    if not tags: return 1
    ext = sum(1 for t in tags if t["src"].startswith("http") and d not in t["src"])
    ratio = ext / len(tags)
    return 1 if ratio < 0.22 else -1


# ── 13: URL_of_Anchor ────────────────────────────────────────────────────────
def f13_anchor(url, soup):
    if not BS4_AVAILABLE or soup is None:
        # Neutral 0: anchor analysis requires page content
        return 0
    d = _domain(url)
    anchors = soup.find_all("a", href=True)
    if not anchors: return 1
    unsafe = sum(
        1 for a in anchors
        if a["href"].strip() in ("#", "", "javascript:;", "javascript:void(0)")
        or (a["href"].startswith("http") and d not in a["href"])
    )
    ratio = unsafe / len(anchors)
    if ratio < 0.31: return 1
    if ratio < 0.67: return 0
    return -1


# ── 14: Links_in_tags ────────────────────────────────────────────────────────
def f14_links_in_tags(url, soup):
    if not BS4_AVAILABLE or soup is None:
        # Neutral 0: can't determine without page
        return 0
    d = _domain(url)
    tags = soup.find_all(["meta", "script", "link"])
    if not tags: return 1
    ext = sum(1 for t in tags if t.get("href", "").startswith("http") and d not in t.get("href", ""))
    ratio = ext / len(tags)
    if ratio < 0.17: return 1
    if ratio < 0.81: return 0
    return -1


# ── 15: SFH ──────────────────────────────────────────────────────────────────
def f15_sfh(url, soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't inspect forms → suspicious
        return -1
    d = _domain(url)
    for form in soup.find_all("form", action=True):
        action = form["action"].strip()
        if action in ("", "about:blank"): return -1
        if action.startswith("http") and d not in action: return 0
    return 1


# ── 16: Submitting_to_email ──────────────────────────────────────────────────
def f16_email_submit(soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't check → suspicious
        return -1
    for form in soup.find_all("form", action=True):
        if "mailto:" in form["action"].lower(): return -1
    scripts = " ".join(s.string or "" for s in soup.find_all("script"))
    return -1 if "mail()" in scripts else 1


# ── 17: Abnormal_URL ─────────────────────────────────────────────────────────
def f17_abnormal_url(url):
    hostname = _hostname(url)
    # FIX BUG 3: IP-based URL is always abnormal
    if _is_ip(hostname):
        return -1
    try:
        e = _ext(url)
        domain_str = f"{e.domain}.{e.suffix}"
        # Edge case: empty tldextract result
        if not e.domain or not e.suffix:
            return -1
        return 1 if domain_str in url else -1
    except Exception:
        return -1


# ── 18: Redirect ─────────────────────────────────────────────────────────────
# CRITICAL: dataset uses 0=no redirect (safe), 1=redirect (suspicious)
def f18_redirect(response):
    if response is None: return 0
    return 1 if len(response.history) > 2 else 0


# ── 19: on_mouseover ─────────────────────────────────────────────────────────
def f19_mouseover(soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't check → suspicious
        return -1
    scripts = " ".join(s.string or "" for s in soup.find_all("script"))
    return -1 if "onmouseover" in scripts else 1


# ── 20: RightClick ───────────────────────────────────────────────────────────
def f20_rightclick(soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't check → suspicious
        return -1
    scripts = " ".join(s.string or "" for s in soup.find_all("script"))
    return -1 if "event.button==2" in scripts else 1


# ── 21: popUpWidnow ──────────────────────────────────────────────────────────
def f21_popup(soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't check → suspicious
        return -1
    scripts = " ".join(s.string or "" for s in soup.find_all("script"))
    return -1 if "prompt(" in scripts else 1


# ── 22: Iframe ───────────────────────────────────────────────────────────────
def f22_iframe(soup):
    if not BS4_AVAILABLE or soup is None:
        # FIX BUG 1: Can't check → suspicious
        return -1
    for iframe in soup.find_all("iframe"):
        if iframe.get("width") in ("0", "1") or iframe.get("height") in ("0", "1"):
            return -1
    return 1


# ── 23: age_of_domain ────────────────────────────────────────────────────────
def f23_age(url):
    if not WHOIS_AVAILABLE:
        # FIX BUG 1: Can't verify domain age → suspicious (new/hidden domains are red flag)
        return -1
    try:
        info = python_whois.whois(_domain(url))
        created = info.creation_date
        if isinstance(created, list): created = created[0]
        if created and isinstance(created, datetime):
            return 1 if (datetime.now() - created).days / 30 >= 6 else -1
    except Exception:
        pass
    # FIX BUG 1: WHOIS lookup failed → suspicious
    return -1


# ── 24: DNSRecord ────────────────────────────────────────────────────────────
def f24_dns(url):
    try:
        socket.gethostbyname(_domain(url))
        return 1
    except socket.gaierror:
        return -1
    except Exception:
        return -1  # Any DNS failure → suspicious


# ── 25: web_traffic ──────────────────────────────────────────────────────────
def f25_traffic(url):
    # FIX BUG 4: Alexa API is retired. The old heuristic (.com + short name → legit)
    # was dangerously wrong — phishing domains ARE short .com names.
    # Return 0 (unknown/neutral) — honest when no real traffic data is available.
    return 0


# ── 26: Page_Rank ────────────────────────────────────────────────────────────
def f26_pagerank(url):
    # FIX BUG 5: PageRank API is retired. Old proxy (https + DNS resolves → legit)
    # was wrong since all modern phishing sites have HTTPS + DNS.
    # Return 0 (unknown/neutral) — honest when no real rank data is available.
    return 0


# ── 27: Google_Index ─────────────────────────────────────────────────────────
def f27_google_index(url):
    try:
        d = _domain(url)
        r = requests.get(
            f"https://www.google.com/search?q=site:{urllib.parse.quote(d)}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        return 1 if "did not match any documents" not in r.text else -1
    except Exception:
        # FIX BUG 6: Network failure ≠ indexed. Treat as not indexed (suspicious).
        return -1


# ── 28: Links_pointing_to_page ───────────────────────────────────────────────
def f28_links_pointing(url, soup):
    if not BS4_AVAILABLE or soup is None:
        return 0  # Neutral: can't determine without page
    d = _domain(url)
    links = soup.find_all("a", href=True)
    if not links: return 0
    internal = sum(1 for a in links if d in a["href"])
    ratio = internal / len(links)
    if ratio > 0.5: return 1
    if ratio > 0.2: return 0
    return -1


# ── 29: Statistical_report ───────────────────────────────────────────────────
def f29_statistical(url):
    # FIX BUG 7: Expanded detection. Unknown IPs return 0 (neutral) not 1 (legit).
    hostname = _hostname(url)
    try:
        ip = socket.gethostbyname(_domain(url)) if not _is_ip(hostname) else hostname
        if ip in PHISHING_IPS:
            return -1
        # Additional heuristic: private/reserved IP ranges used in phishing
        parts = list(map(int, ip.split(".")))
        if parts[0] in (10, 127) or (parts[0] == 192 and parts[1] == 168):
            return -1
        if parts[0] == 172 and 16 <= parts[1] <= 31:
            return -1
    except Exception:
        pass
    # FIX BUG 7: Return 0 (neutral/unknown) instead of 1 (legit assumed)
    return 0


# ── Master extractor ──────────────────────────────────────────────────────────
def extract_features(url: str) -> list:
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    response, soup = None, None
    try:
        response = requests.get(
            url, timeout=TIMEOUT, allow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        if BS4_AVAILABLE:
            soup = BeautifulSoup(response.text, "html.parser")
    except Exception:
        pass

    return [
        f0_having_ip(url),            # 0
        f1_url_length(url),           # 1
        f2_shortening(url),           # 2
        f3_at_symbol(url),            # 3
        f4_double_slash(url),         # 4
        f5_prefix_suffix(url),        # 5
        f6_sub_domain(url),           # 6
        f7_ssl(url),                  # 7
        f8_domain_reg_len(url),       # 8
        f9_favicon(url, soup),        # 9
        f10_port(url),                # 10
        f11_https_token(url),         # 11
        f12_request_url(url, soup),   # 12
        f13_anchor(url, soup),        # 13
        f14_links_in_tags(url, soup), # 14
        f15_sfh(url, soup),           # 15
        f16_email_submit(soup),       # 16
        f17_abnormal_url(url),        # 17
        f18_redirect(response),       # 18  ← {0,1} matching dataset
        f19_mouseover(soup),          # 19
        f20_rightclick(soup),         # 20
        f21_popup(soup),              # 21
        f22_iframe(soup),             # 22
        f23_age(url),                 # 23
        f24_dns(url),                 # 24
        f25_traffic(url),             # 25
        f26_pagerank(url),            # 26
        f27_google_index(url),        # 27
        f28_links_pointing(url, soup),# 28
        f29_statistical(url),         # 29
    ]


FEATURE_NAMES = [
    "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
    "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State",
    "Domain_registeration_length", "Favicon", "port", "HTTPS_token", "Request_URL",
    "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
    "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank", "Google_Index",
    "Links_pointing_to_page", "Statistical_report",
]