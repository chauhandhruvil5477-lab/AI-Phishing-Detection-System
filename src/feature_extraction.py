"""Safe, offline URL-only feature extraction for phishing detection.

This module extracts 19 numeric URL features that match the column names
used in PhiUSIIL_Phishing_URL_Dataset.csv.

Safety guarantee:
- It ONLY inspects the text of the URL string.
- It NEVER opens, visits, downloads, or resolves any website or DNS record.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse


# Ordered list of the 19 selected URL-only feature columns.
# Column names match PhiUSIIL_Phishing_URL_Dataset.csv exactly
# (including the original dataset spellings: "Degit" and "Spacial").
FEATURE_COLUMNS: list[str] = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

# Regex matching percent-encoded characters such as %20, %2F, %3A
_OBFUSCATION_PATTERN = re.compile(r"%[0-9a-fA-F]{2}")


def normalize_url(url: str) -> str:
    """Clean whitespace and ensure the URL has a scheme for safe parsing.

    Note: This only formats the string; it never sends any network request.
    """
    if not isinstance(url, str):
        raise ValueError("URL must be a non-empty string.")

    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL must be a non-empty string.")

    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"

    return cleaned


def _is_ip_address(hostname: str) -> int:
    """Return 1 if hostname is a valid IPv4 or IPv6 address, else 0."""
    if not hostname:
        return 0
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


def _longest_char_runs(text: str) -> float:
    """Compute PhiUSIIL's CharContinuationRate on the core domain name.

    Formula:
        (longest letter run + longest digit run + longest special-char run)
        / len(core_domain)

    Where core_domain is the domain without leading 'www.' and without the final TLD.
    """
    if not text:
        return 0.0

    max_alpha = max_digit = max_special = 0
    cur_alpha = cur_digit = cur_special = 0

    for ch in text:
        if ch.isalpha():
            cur_alpha += 1
            cur_digit = 0
            cur_special = 0
            if cur_alpha > max_alpha:
                max_alpha = cur_alpha
        elif ch.isdigit():
            cur_digit += 1
            cur_alpha = 0
            cur_special = 0
            if cur_digit > max_digit:
                max_digit = cur_digit
        else:
            cur_special += 1
            cur_alpha = 0
            cur_digit = 0
            if cur_special > max_special:
                max_special = cur_special

    return round((max_alpha + max_digit + max_special) / len(text), 6)


def extract_url_features(url: str) -> dict[str, int | float]:
    """Extract 19 safe URL-only features from a URL string.

    Returns a dictionary whose keys match FEATURE_COLUMNS in exact order.
    """
    normalized = normalize_url(url)
    parsed = urlparse(normalized)

    # Full normalized URL string (lowercase used only for scheme/host checks)
    raw_url = url.strip()
    url_length = len(raw_url)
    is_https = 1 if parsed.scheme.lower() == "https" else 0

    # Domain / hostname (already excludes port and IPv6 brackets)
    domain = (parsed.hostname or "").lower()
    domain_length = len(domain)
    is_domain_ip = _is_ip_address(domain)

    # TLD and subdomain count (matches dataset: dot_count - 1, minimum 0)
    dot_count = domain.count(".")
    if is_domain_ip:
        tld = domain.rsplit(".", 1)[-1] if dot_count > 0 else ""
        no_of_subdomains = max(0, dot_count - 1)
    elif dot_count > 0:
        tld = domain.rsplit(".", 1)[-1]
        no_of_subdomains = max(0, dot_count - 1)
    else:
        tld = ""
        no_of_subdomains = 0
    tld_length = len(tld)

    # Core domain without leading 'www.' and final '.tld' for CharContinuationRate
    core_domain = domain[4:] if domain.startswith("www.") else domain
    if "." in core_domain:
        core_domain = core_domain.rsplit(".", 1)[0]
    char_continuation_rate = _longest_char_runs(core_domain)

    # Body of the URL without scheme (http:// or https://) and leading 'www.'
    url_no_scheme = re.sub(r"^https?://", "", raw_url, flags=re.IGNORECASE)
    url_body = url_no_scheme[4:] if url_no_scheme.lower().startswith("www.") else url_no_scheme

    # Obfuscation detection (percent-encoded sequences like %20 count as 3 chars each)
    obfuscated_matches = _OBFUSCATION_PATTERN.findall(raw_url)
    no_of_obfuscated_char = sum(len(match) for match in obfuscated_matches)
    has_obfuscation = 1 if no_of_obfuscated_char > 0 else 0
    obfuscation_ratio = round(no_of_obfuscated_char / url_length, 3) if url_length else 0.0

    # Character counts on url_body (avoids inflating counts with "https://www.")
    no_of_letters = sum(1 for ch in url_body if ch.isalpha())
    no_of_digits = sum(1 for ch in url_body if ch.isdigit())
    no_of_equals = url_body.count("=")
    no_of_qmark = url_body.count("?")
    no_of_ampersand = url_body.count("&")
    no_of_other_special = sum(
        1
        for ch in url_body
        if not ch.isalpha() and not ch.isdigit() and ch not in {"=", "?", "&"}
    )

    letter_ratio = round(no_of_letters / url_length, 3) if url_length else 0.0
    digit_ratio = round(no_of_digits / url_length, 3) if url_length else 0.0
    special_char_ratio = round(no_of_other_special / url_length, 3) if url_length else 0.0

    features: dict[str, int | float] = {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_domain_ip,
        "CharContinuationRate": char_continuation_rate,
        "TLDLength": tld_length,
        "NoOfSubDomain": no_of_subdomains,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": no_of_obfuscated_char,
        "ObfuscationRatio": obfuscation_ratio,
        "NoOfLettersInURL": no_of_letters,
        "LetterRatioInURL": letter_ratio,
        "NoOfDegitsInURL": no_of_digits,
        "DegitRatioInURL": digit_ratio,
        "NoOfEqualsInURL": no_of_equals,
        "NoOfQMarkInURL": no_of_qmark,
        "NoOfAmpersandInURL": no_of_ampersand,
        "NoOfOtherSpecialCharsInURL": no_of_other_special,
        "SpacialCharRatioInURL": special_char_ratio,
        "IsHTTPS": is_https,
    }
    return features


if __name__ == "__main__":
    sample_urls = [
        "https://www.southbankmosaics.com",
        "https://www.uni-mainz.de",
        "http://43.134.167.94/servicelogin?passive=1209600&continue=https://accounts.google.com/",
        "https://s3.amazonaws.com/appforest_uf/index%20%284%29.html",
    ]
    for sample in sample_urls:
        print(f"\nURL: {sample}")
        for key, value in extract_url_features(sample).items():
            print(f"  {key}: {value}")
