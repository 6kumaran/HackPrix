"""Conservative structured extractor for TherapyRoute therapist profile HTML.

This module is intentionally separate from the existing directory adapter.
It extracts only profile fields found in their corresponding DOM sections.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

THERAPYROUTE_BASE = "https://www.therapyroute.com"


def clean_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _heading(soup: BeautifulSoup, tag_names: tuple[str, ...], title: str) -> Tag | None:
    target = clean_text(title).casefold()
    return soup.find(
        lambda tag: isinstance(tag, Tag)
        and tag.name in tag_names
        and clean_text(tag.get_text(" ", strip=True)).casefold() == target
    )


def _next_content(heading: Tag | None, expected: tuple[str, ...] = ()) -> Tag | None:
    if not heading:
        return None
    sibling = heading.find_next_sibling()
    if sibling and (not expected or sibling.name in expected):
        return sibling
    return None


def _section(soup: BeautifulSoup, title: str) -> Tag | None:
    heading = _heading(soup, ("h2",), title)
    return heading.parent if heading and isinstance(heading.parent, Tag) else None


def _subheading(section: Tag | None, title: str) -> Tag | None:
    if not section:
        return None
    target = clean_text(title).casefold()
    return section.find(
        lambda tag: isinstance(tag, Tag)
        and tag.name in ("h3", "h4")
        and clean_text(tag.get_text(" ", strip=True)).casefold() == target
    )


def _list_values(heading: Tag | None) -> list[str]:
    ul = _next_content(heading, ("ul",))
    if not ul:
        return []
    values = []
    for li in ul.find_all("li", recursive=False):
        # Details/accordion entries: title is the summary, not the full li text.
        details = li.find("details")
        if details:
            summary = details.find("summary")
            value = clean_text(summary.get_text(" ", strip=True)) if summary else ""
        else:
            value = clean_text(li.get_text(" ", strip=True))
            # Remove bullet-only presentation text, if present.
            value = re.sub(r"^[•▪◦\-–—\s]+", "", value)
        if value and value not in values:
            values.append(value)
    return values


def _list_entries_with_descriptions(heading: Tag | None) -> list[dict[str, str]]:
    ul = _next_content(heading, ("ul",))
    if not ul:
        return []
    entries: list[dict[str, str]] = []
    for li in ul.find_all("li", recursive=False):
        details = li.find("details")
        if not details:
            name = clean_text(li.get_text(" ", strip=True))
            if name:
                entries.append({"name": re.sub(r"^[•▪◦\-–—\s]+", "", name), "description": ""})
            continue
        summary = details.find("summary")
        name = clean_text(summary.get_text(" ", strip=True)) if summary else ""
        description_node = details.find("p")
        description = clean_text(description_node.get_text(" ", strip=True)) if description_node else ""
        if name:
            entries.append({"name": name, "description": description})
    return entries


def _content_scope(section: Tag | None) -> str:
    if not section:
        return ""
    scope = section.select_one(".tr-content-scope")
    return clean_text(scope.get_text(" ", strip=True)) if scope else ""


def _qualification_entries(heading: Tag | None) -> list[dict[str, Any]]:
    container = _next_content(heading, ("div",))
    if not container:
        return []
    records = []
    for item in container.find_all("div", class_="flex items-start", recursive=False):
        # Source markup may use a flex class list; select by classes below if exact match differs.
        title_node = item.select_one("span.text-lg.font-semibold")
        if not title_node:
            title_node = item.find("span", class_=lambda c: c and "text-lg" in c and "font-semibold" in c)
        title = clean_text(title_node.get_text(" ", strip=True)) if title_node else ""
        if not title:
            continue
        paragraphs = [clean_text(p.get_text(" ", strip=True)) for p in item.find_all("p")]
        institution = next((p for p in paragraphs if p and not re.match(r"^Year:\s*\d{4}$", p, re.I)), "")
        year_match = next((re.search(r"\b(19\d{2}|20\d{2})\b", p) for p in paragraphs if re.search(r"\b(19\d{2}|20\d{2})\b", p)), None)
        verified = bool(item.select_one('[aria-label="Verified"], [title*="Supporting documentation reviewed"]'))
        records.append({"title": title, "institution": institution, "year": year_match.group(1) if year_match else None, "source_verified": verified})
    return records


def _membership_entries(heading: Tag | None) -> list[str]:
    container = _next_content(heading, ("div",))
    if not container:
        return []
    values = []
    for item in container.find_all("div", recursive=False):
        title_node = item.select_one("span.text-lg.font-semibold")
        if not title_node:
            title_node = item.find("span", class_=lambda c: c and "text-lg" in c and "font-semibold" in c)
        value = clean_text(title_node.get_text(" ", strip=True)) if title_node else ""
        if value and value not in values:
            values.append(value)
    return values


def _service_area_entries(section: Tag | None) -> list[dict[str, Any]]:
    if not section:
        return []
    grid = section.select_one("div.grid")
    if not grid:
        return []
    entries = []
    for card in grid.select("div.mb-4"):
        title_node = card.find("p", class_=lambda c: c and "font-medium" in c)
        title = clean_text(title_node.get_text(" ", strip=True)) if title_node else ""
        if not title:
            continue
        mode_node = card.find("span")
        mode = clean_text(mode_node.get_text(" ", strip=True)) if mode_node else ""
        # Areas are linked labels in the card's location paragraph; country is separate.
        area_paragraphs = card.find_all("p", class_=lambda c: c and "text-lg" in c)
        areas = []
        country = None
        for paragraph in area_paragraphs:
            links = [clean_text(a.get_text(" ", strip=True)) for a in paragraph.find_all("a")]
            if links:
                if len(links) == 1 and links[0].casefold() in {"india", "pakistan", "bangladesh", "nepal", "sri lanka"}:
                    country = links[0]
                else:
                    for value in links:
                        if value and value not in areas:
                            areas.append(value)
        entries.append({"title": title, "mode": mode, "areas": areas, "country": country})
    return entries


def extract_profile(html: str, profile_url: str | None = None) -> dict[str, Any]:
    """Parse one TherapyRoute profile page into a normalized dictionary."""
    soup = BeautifulSoup(html, "html.parser")

    h1 = soup.find("h1")
    name = clean_text(h1.get_text(" ", strip=True)) if h1 else ""

    # Profile role is in the header metadata, not inferred from credentials.
    professional_title = ""
    if h1:
        # In the inspected profile template, the role is the h2 in the
        # immediate metadata row following the h1 (not the next outer block).
        header_meta = h1.find_next_sibling("div")
        role_node = header_meta.find("h2", recursive=False) if header_meta else None
        if role_node:
            professional_title = clean_text(role_node.get_text(" ", strip=True))

    about_section = _section(soup, "About Me")
    approach_section = _section(soup, "Approach")
    services_section = _section(soup, "Services")
    expertise_section = _section(soup, "Area of Expertise")
    credentials_section = _section(soup, "Credentials")
    areas_section = _section(soup, "Service Areas")

    services_heading = _subheading(services_section, "Services Offered:")
    works_heading = _subheading(services_section, "Works With:")
    scope_heading = _subheading(expertise_section, "Scope of Practice:")
    title_heading = _subheading(expertise_section, "Professional Title:")
    qualifications_heading = _subheading(credentials_section, "Qualifications")
    memberships_heading = _subheading(credentials_section, "Memberships")

    # Profile city comes from the profile breadcrumb, not the service-area cards.
    city = None
    for link in soup.select("nav a[href]"):
        href = link.get("href", "")
        text = clean_text(link.get_text(" ", strip=True))
        if "/therapists/india/" in href and text and text.casefold() not in {"india"}:
            city = text

    service_areas = _service_area_entries(areas_section)
    modes = [entry["mode"].casefold() for entry in service_areas if entry.get("mode")]
    in_person = True if any("in person" in mode or "in-person" in mode for mode in modes) else (False if modes and all("online only" in mode for mode in modes) else None)
    online = True if any("online" in mode for mode in modes) else (False if modes and all("in person" in mode or "in-person" in mode for mode in modes) else None)

    return {
        "name": name,
        "professional_title": professional_title,
        "about": _content_scope(about_section),
        "approach": _content_scope(approach_section),
        "services_summary": _content_scope(services_section),
        "services_offered": _list_entries_with_descriptions(services_heading),
        "works_with": _list_values(works_heading),
        "scope_of_practice": _list_entries_with_descriptions(scope_heading),
        "professional_titles": _list_entries_with_descriptions(title_heading),
        "qualifications": _qualification_entries(qualifications_heading),
        "memberships": _membership_entries(memberships_heading),
        "service_areas": service_areas,
        "city": city,
        "area": None,
        "postal_code": None,
        "in_person": in_person,
        "online_available": online,
        "profile_url": profile_url or "",
        "source": "TherapyRoute",
    }


def extract_profile_url(profile_url: str, timeout: int = 20) -> dict[str, Any]:
    """Fetch and extract a profile URL. Requires requests to be installed."""
    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/140.0 Safari/537.36"
    }
    response = requests.get(profile_url, headers=headers, timeout=timeout)
    response.raise_for_status()
    return extract_profile(response.text, profile_url=urljoin(THERAPYROUTE_BASE, profile_url))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Extract structured fields from a saved TherapyRoute profile HTML file.")
    parser.add_argument("html_file", nargs="?", default="jignesh_raw.html", help="Path to saved profile HTML")
    parser.add_argument("--url", default="", help="Original profile URL for the saved HTML")
    parser.add_argument("--fetch-url", default="", help="Fetch and extract this public profile URL directly")
    parser.add_argument("--output", default="", help="Optional JSON output path")
    args = parser.parse_args()

    if args.fetch_url:
        result = extract_profile_url(args.fetch_url)
    else:
        html_path = Path(args.html_file)
        result = extract_profile(html_path.read_text(encoding="utf-8", errors="replace"), args.url or None)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved extracted profile to {args.output}")
    else:
        print(rendered)
