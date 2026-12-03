"""Geocode public therapist directory locations for HackPrix.

This module geocodes provider-listed area/city locations only. It never receives
or stores the visitor's browser coordinates.

The default provider is public OpenStreetMap Nominatim. This implementation is
intended for a small, user-triggered local/demo directory: it serializes requests,
waits at least 1.1 seconds between requests, identifies the application, and
persists successful and unsuccessful lookups in an on-disk cache. Configure
THERAPIST_GEOCODER_BASE_URL to switch to a compatible geocoder if needed.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests

BASE_URL = os.getenv(
    "THERAPIST_GEOCODER_BASE_URL",
    "https://nominatim.openstreetmap.org",
).rstrip("/")
USER_AGENT = os.getenv(
    "THERAPIST_GEOCODER_USER_AGENT",
    "HackPrix Therapist Support/1.0 (local educational project)",
)
CACHE_PATH = Path(__file__).resolve().parent / "instance" / "therapist_geocode_cache.json"
REQUEST_INTERVAL_SECONDS = 1.1

_session = requests.Session()
_session.headers.update({
    "User-Agent": USER_AGENT,
    "Referer": os.getenv("THERAPIST_GEOCODER_REFERER", "http://127.0.0.1:5000/therapists"),
    "Accept": "application/json",
})
_lock = threading.Lock()
_last_request_started = 0.0
_cache: dict[str, dict[str, Any]] | None = None


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


# Canonical city suffixes used by TherapyRoute profile URL slugs. The longest
# suffix is checked first (e.g. new-delhi before delhi). This is a city-level
# identifier only; it must never be presented as a verified clinic address.
_PROFILE_CITY_SLUGS = {
    "new-delhi": "New Delhi",
    "delhi": "Delhi",
    "secunderabad": "Secunderabad",
    "hyderabad": "Hyderabad",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "noida": "Noida",
    "mumbai": "Mumbai",
    "pune": "Pune",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "ahmedabad": "Ahmedabad",
    "jaipur": "Jaipur",
    "lucknow": "Lucknow",
    "kochi": "Kochi",
    "vijayawada": "Vijayawada",
    "visakhapatnam": "Visakhapatnam",
    "indore": "Indore",
    "bhopal": "Bhopal",
    "patna": "Patna",
    "chandigarh": "Chandigarh",
    "coimbatore": "Coimbatore",
    "mysore": "Mysuru",
    "mangalore": "Mangaluru",
    "thiruvananthapuram": "Thiruvananthapuram",
    "trivandrum": "Thiruvananthapuram",
}


def _city_from_profile_url(profile_url: str | None) -> str | None:
    if not profile_url:
        return None
    slug = profile_url.rstrip("/").rsplit("/", 1)[-1].casefold()
    # TherapyRoute profile slugs commonly end in -<city>-india or -<city>-in.
    slug = re.sub(r"-(?:india|in)$", "", slug)
    for city_slug in sorted(_PROFILE_CITY_SLUGS, key=len, reverse=True):
        if slug.endswith("-" + city_slug) or slug == city_slug:
            return _PROFILE_CITY_SLUGS[city_slug]
    return None


def _clean_city(value: Any) -> str:
    city = _normalize(str(value or ""))
    if not city:
        return ""
    # Breadcrumb labels sometimes include country/state after the city.
    city = re.split(r",\s*(?:India|Telangana|Maharashtra|Karnataka|Delhi|Tamil Nadu|Kerala|Uttar Pradesh|Gujarat|West Bengal)\b", city, maxsplit=1, flags=re.I)[0]
    return city.strip(" ,")


def _profile_query(profile: dict[str, Any]) -> tuple[str | None, str]:
    """Build a cautious location query from source-listed profile fields.

    In-person providers use their listed area/city. Online-only providers can
    use an explicitly listed base city, but never an inferred service radius or
    a generic "online" location. All resulting points remain approximate.
    """
    details = profile.get("profile_details")
    if not isinstance(details, dict):
        details = {}

    url_city = _city_from_profile_url(profile.get("profile_url"))
    profile_city = _clean_city(details.get("city") or profile.get("city"))
    city = url_city or profile_city

    if profile.get("in_person") is not True:
        if profile.get("online_available") is not True:
            return None, "in_person_not_listed"

        # For online-only providers, use only an explicit, recognizable city.
        # Do not geocode phrases such as "Online to Hyderabad, Bangalore" as
        # though they were a physical clinic address.
        online_city_aliases = {
            "bangalore": "Bengaluru",
            "gurgaon": "Gurugram",
            "mysore": "Mysuru",
            "mangalore": "Mangaluru",
            "trivandrum": "Thiruvananthapuram",
        }
        canonical_city = None
        # Profile detail city may describe an online service area; try the
        # directory's separately listed city too before giving up.
        city_candidates = [
            url_city,
            _clean_city(details.get("city")),
            _clean_city(profile.get("city")),
        ]
        for candidate in city_candidates:
            city_key = re.sub(r"[^a-z]", "", str(candidate or "").casefold())
            if not city_key:
                continue
            canonical_city = online_city_aliases.get(city_key)
            if canonical_city is None:
                for known_city in set(_PROFILE_CITY_SLUGS.values()):
                    if city_key == re.sub(r"[^a-z]", "", known_city.casefold()):
                        canonical_city = known_city
                        break
            if canonical_city:
                break
        if not canonical_city:
            return None, "online_location_missing"
        return f"{canonical_city}, India", "online_city"

    area = _normalize(str(profile.get("area") or details.get("area") or ""))
    state = _normalize(str(profile.get("state") or profile.get("region") or ""))
    postal_code = _normalize(str(profile.get("postal_code") or details.get("postal_code") or ""))

    if re.search(r"\b(online|virtual|remote|telehealth)\b", area, re.I):
        area = ""

    # Avoid adding a city-level directory area that conflicts with the city
    # encoded by the provider's profile URL (e.g. area=Delhi, city=Hyderabad).
    area_city = _clean_city(area)
    if area and city:
        area_key = re.sub(r"[^a-z]", "", area_city.casefold())
        city_key = re.sub(r"[^a-z]", "", city.casefold())
        city_aliases = {
            "newdelhi": {"delhi", "newdelhi"},
            "delhi": {"delhi", "newdelhi"},
            "bengaluru": {"bangalore", "bengaluru"},
            "bangalore": {"bangalore", "bengaluru"},
            "gurugram": {"gurgaon", "gurugram"},
            "gurgaon": {"gurgaon", "gurugram"},
            "mysuru": {"mysore", "mysuru"},
            "mysore": {"mysore", "mysuru"},
            "mangaluru": {"mangalore", "mangaluru"},
            "mangalore": {"mangalore", "mangaluru"},
        }
        same_city = area_key == city_key or area_key in city_aliases.get(city_key, set())
        # Known city names in area field are not locality names. If they do not
        # match the profile city, omit them instead of creating a false match.
        known_area_city = any(
            area_key == re.sub(r"[^a-z]", "", known.casefold())
            for known in _PROFILE_CITY_SLUGS.values()
        )
        if same_city or known_area_city:
            area = ""

    if not city:
        # Do not fall back to the directory's default city when it is absent;
        # a city-less profile must remain unresolved for manual review.
        return None, "city_missing"

    parts: list[str] = []
    for part in (area, city, state, postal_code, "India"):
        if part and part.casefold() not in {p.casefold() for p in parts}:
            parts.append(part)

    precision = "area" if area else "city"
    return ", ".join(parts), precision


def _load_cache() -> dict[str, dict[str, Any]]:
    global _cache
    if _cache is not None:
        return _cache
    try:
        raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        _cache = raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        _cache = {}
    return _cache


def _save_cache(cache: dict[str, dict[str, Any]]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = CACHE_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(CACHE_PATH)


def _geocode_query(query: str) -> dict[str, Any]:
    """Return cached or geocoded coordinates. Requests are serialized/rate-limited."""
    global _last_request_started
    cache_key = _normalize(query).casefold()

    with _lock:
        cache = _load_cache()
        if cache_key in cache:
            return dict(cache[cache_key])

        wait = REQUEST_INTERVAL_SECONDS - (time.monotonic() - _last_request_started)
        if wait > 0:
            time.sleep(wait)

        _last_request_started = time.monotonic()
        response = _session.get(
            f"{BASE_URL}/search",
            params={
                "q": query,
                "format": "jsonv2",
                "limit": 1,
                "countrycodes": "in",
            },
            timeout=15,
        )

        # Do not retry immediately on a policy or rate-limit response.
        if response.status_code in (403, 429):
            raise RuntimeError(
                f"Geocoder returned HTTP {response.status_code}; stop and retry later."
            )
        response.raise_for_status()
        results = response.json()

        if results:
            result = results[0]
            record = {
                "latitude": float(result["lat"]),
                "longitude": float(result["lon"]),
                "status": "found",
                "display_name": result.get("display_name"),
                "place_type": result.get("type"),
                "place_rank": result.get("place_rank"),
                "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        else:
            record = {
                "latitude": None,
                "longitude": None,
                "status": "not_found",
                "display_name": None,
                "place_type": None,
                "place_rank": None,
                "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

        cache[cache_key] = record
        _save_cache(cache)
        return dict(record)


def _city_aliases(city: str) -> set[str]:
    key = re.sub(r"[^a-z]", "", city.casefold())
    aliases = {
        "newdelhi": {"newdelhi", "delhi"},
        "delhi": {"delhi", "newdelhi"},
        "bengaluru": {"bengaluru", "bangalore"},
        "bangalore": {"bengaluru", "bangalore"},
        "gurugram": {"gurugram", "gurgaon"},
        "gurgaon": {"gurugram", "gurgaon"},
        "secunderabad": {"secunderabad"},
        "hyderabad": {"hyderabad"},
        "mysuru": {"mysuru", "mysore"},
        "mysore": {"mysuru", "mysore"},
        "mangaluru": {"mangaluru", "mangalore"},
        "mangalore": {"mangaluru", "mangalore"},
    }
    return aliases.get(key, {key})


def _matches_profile_city(profile: dict[str, Any], result: dict[str, Any]) -> bool:
    """Reject geocoder results whose returned place is in another city."""
    details = profile.get("profile_details")
    if not isinstance(details, dict):
        details = {}
    url_city = _city_from_profile_url(profile.get("profile_url"))
    if profile.get("in_person") is True:
        city = url_city or _clean_city(details.get("city") or profile.get("city"))
        city_candidates = [city]
    else:
        # Online-only profiles may have a service-area phrase in profile
        # details; accept a match against a separately listed base city too.
        city_candidates = [
            url_city,
            _clean_city(details.get("city")),
            _clean_city(profile.get("city")),
        ]
    display = _normalize(str(result.get("display_name") or ""))
    if not display:
        return False
    display_key = re.sub(r"[^a-z]", "", display.casefold())
    return any(
        alias and alias in display_key
        for city in city_candidates if city
        for alias in _city_aliases(city)
    )

def geocode_therapist_locations(profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return lightweight provider location records for browser-side matching.

    Coordinates are approximate area/city geocodes, not verified clinic pins.
    Existing numeric coordinates from the profile data are preserved.
    """
    output: list[dict[str, Any]] = []
    for profile in profiles:
        profile_url = profile.get("profile_url")
        query, precision = _profile_query(profile)

        existing_lat = profile.get("latitude")
        existing_lon = profile.get("longitude")
        if isinstance(existing_lat, (int, float)) and isinstance(existing_lon, (int, float)):
            result = {
                "latitude": float(existing_lat),
                "longitude": float(existing_lon),
                "status": "source_coordinates",
                "display_name": None,
                "place_type": None,
                "place_rank": None,
            }
            precision = "source"
        elif not query:
            status = "in_person_not_listed" if precision == "in_person_not_listed" else "location_missing"
            result = {
                "latitude": None,
                "longitude": None,
                "status": status,
                "display_name": None,
                "place_type": None,
                "place_rank": None,
            }
        else:
            result = dict(_geocode_query(query))
            result["status"] = result.get("status", "unknown")
            if result.get("status") == "found" and not _matches_profile_city(profile, result):
                # Nominatim can return a same-named locality in a different
                # state/city. Never expose that as a usable provider coordinate.
                result["status"] = "location_mismatch"
                result["latitude"] = None
                result["longitude"] = None
        output.append({
            "profile_url": profile_url,
            "latitude": result.get("latitude"),
            "longitude": result.get("longitude"),
            "status": result.get("status"),
            "precision": precision,
            "approximate": precision in {"area", "city", "online_city"},
            "query": query,
            "display_name": result.get("display_name"),
            "place_type": result.get("place_type"),
            "place_rank": result.get("place_rank"),
            "source": "OpenStreetMap Nominatim" if result.get("status") == "found" else result.get("status"),
        })
    return output
