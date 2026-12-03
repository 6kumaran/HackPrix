import re
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from therapist_profile_extractor import extract_profile_url as fetch_therapyroute_profile


THERAPYROUTE_URL = (
    "https://www.therapyroute.com/therapists/india"
)

THERAPYROUTE_BASE = "https://www.therapyroute.com"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/140.0 Safari/537.36"
    )
}


class TherapyRouteAdapter:
    """
    Fetch and normalize therapist information from TherapyRoute's India-wide
    directory. This adapter only extracts source-listed fields; missing
    information remains None.
    """

    source_name = "TherapyRoute"

    def __init__(self, timeout=20):
        self.timeout = timeout

    def fetch(self):
        response = requests.get(
            THERAPYROUTE_URL,
            headers=HEADERS,
            timeout=self.timeout,
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser",
        )

        return soup

    @staticmethod
    def _clean_text(value):
        if not value:
            return ""

        return re.sub(
            r"\s+",
            " ",
            value,
        ).strip()

    @staticmethod
    def _split_items(value):
        """
        Convert comma-separated source text into a list.

        Example:
            "English, Hindi/Urdu, Gujarati"
        becomes:
            ["English", "Hindi/Urdu", "Gujarati"]
        """

        if not value:
            return []

        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]

    @staticmethod
    def _get_name_and_qualification(heading):
        """
        Extract the therapist's name and qualification from the H2.

        Example source:
            Jignesh Ahir Ph.D. PhD

        Returns:
            ("Jignesh Ahir Ph.D.", "PhD")
        """

        qualification = None

        qualification_span = heading.find("span")

        if qualification_span:
            qualification = (
                qualification_span.get_text(
                    " ",
                    strip=True,
                )
                or None
            )

            # Remove qualification span from the heading
            qualification_span.extract()

        name = heading.get_text(
            " ",
            strip=True,
        )

        return name, qualification

    @staticmethod
    def _extract_ordered_detail(card, order_number):
        """
        Extract one of the therapist's detail fields.

        TherapyRoute currently uses md:order-* classes for:
            1 = approaches
            3 = concerns
            5 = languages
        """

        element = card.find(
            lambda tag: (
                tag.name == "div"
                and f"md:order-{order_number}"
                in tag.get("class", [])
            )
        )

        if not element:
            return None

        value = element.get_text(
            " ",
            strip=True,
        )

        # Remove the leading dash used by TherapyRoute.
        value = re.sub(
            r"^\s*[–—-]\s*",
            "",
            value,
        )

        # Remove the "+N" count shown after truncated lists.
        value = re.sub(
            r"\s*\+\s*\d+\s*$",
            "",
            value,
        )

        return value.strip() or None

    @staticmethod
    def _extract_availability(card):
        """
        Determine whether the provider offers:
            - in-person
            - online
            - both
        """

        text = card.get_text(
            " ",
            strip=True,
        ).lower()

        if "in person & online" in text:
            return True, True

        if "in person" in text and "online" in text:
            return True, True

        if "online" in text:
            return False, True

        if "in person" in text:
            return True, False

        return False, False

    @staticmethod
    def _extract_location(card):
        """
        Extract the location from the map-pin section.
        """

        map_pin = card.find(
            "svg",
            class_=lambda classes: (
                classes
                and "lucide-map-pin" in classes
            ),
        )

        if not map_pin:
            return None

        parent = map_pin.parent

        if not parent:
            return None

        text = parent.get_text(
            " ",
            strip=True,
        )

        return text or None

    @classmethod
    def _parse_location(cls, location):
        """Split a source-listed location into locality and city, if possible.

        The directory may show values such as "Madhapur, Hyderabad, India" or
        "Hyderabad, Telangana, India". These are provider area labels, not
        verified street addresses.
        """
        text = cls._clean_text(location)
        if not text:
            return None, None

        parts = [part.strip() for part in text.split(",") if part.strip()]
        parts = [part for part in parts if part.casefold() not in {"india", "online", "in person"}]
        if not parts:
            return None, None

        state_names = {
            "andhra pradesh", "arunachal pradesh", "assam", "bihar",
            "chhattisgarh", "goa", "gujarat", "haryana", "himachal pradesh",
            "jharkhand", "karnataka", "kerala", "madhya pradesh",
            "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland",
            "odisha", "punjab", "rajasthan", "sikkim", "tamil nadu",
            "telangana", "tripura", "uttar pradesh", "uttarakhand",
            "west bengal", "delhi", "jammu and kashmir", "ladakh"
        }
        if parts and parts[-1].casefold() in state_names:
            parts.pop()

        if not parts:
            return None, None
        city = parts[-1]
        area = ", ".join(parts[:-1]) or None
        return area, city

    @staticmethod
    def _extract_description(card):
        """
        Extract the short therapist description.
        """

        paragraphs = card.find_all("p")

        for paragraph in paragraphs:
            classes = paragraph.get("class", [])

            if "line-clamp-3" in classes:
                return paragraph.get_text(
                    " ",
                    strip=True,
                )

        return None

    @staticmethod
    def _extract_profile_url(card):
        """
        Extract the therapist's profile URL.
        """

        link = card.find(
            "a",
            href=lambda href: (
                href
                and "/therapist/" in href.lower()
            ),
        )

        if not link:
            return None

        return urljoin(
            THERAPYROUTE_BASE,
            link["href"],
        )

    def parse(self, soup):
        therapists = []

        cards = soup.find_all(
            "div",
            attrs={"data-slot": "card"},
        )

        for card in cards:

            heading = card.find("h2")

            if not heading:
                continue

            profile_url = self._extract_profile_url(card)

            # Ignore non-therapist cards.
            if not profile_url:
                continue

            name, qualification = (
                self._get_name_and_qualification(
                    heading
                )
            )

            profession_element = heading.find_next(
                "p"
            )

            profession = None

            if profession_element:
                profession = self._clean_text(
                    profession_element.get_text(
                        " ",
                        strip=True,
                    )
                )

            in_person, online = (
                self._extract_availability(card)
            )

            approaches = (
                self._extract_ordered_detail(
                    card,
                    1,
                )
            )

            concerns = (
                self._extract_ordered_detail(
                    card,
                    3,
                )
            )

            languages = (
                self._extract_ordered_detail(
                    card,
                    5,
                )
            )

            location = self._extract_location(
                card
            )

            description = (
                self._extract_description(card)
            )
            area, city = self._parse_location(location)

            therapist = {
                "name": name,
                "qualification": qualification,
                "profession": profession,
                "specializations": self._split_items(
                    concerns
                ),
                "approaches": self._split_items(
                    approaches
                ),
                "languages": self._split_items(
                    languages
                ),
                "city": city,
                "area": area,
                "latitude": None,
                "longitude": None,
                "in_person": in_person,
                "online_available": online,
                "experience_years": None,
                "rating": None,
                "review_count": None,
                "fee": None,
                "description": description,
                "profile_url": profile_url,
                "source": self.source_name,
                "verified_by_source": None,
            }

            therapists.append(therapist)

        return self._deduplicate(therapists)

    @staticmethod
    def _deduplicate(therapists):
        """
        Remove duplicate profiles using their profile URL.
        """

        unique = {}

        for therapist in therapists:
            key = therapist.get("profile_url")

            if key:
                unique[key] = therapist

        return list(unique.values())

    def enrich_profile(self, therapist):
        """Enrich one directory record with structured profile details.

        Directory fields remain available. Profile-derived details are kept
        under explicit keys; service areas are not treated as street addresses.
        """
        profile_url = therapist.get("profile_url")
        if not profile_url:
            return dict(therapist)

        profile = fetch_therapyroute_profile(
            profile_url,
            timeout=self.timeout,
        )
        enriched = dict(therapist)
        enriched["profile_details"] = profile
        enriched["services"] = profile.get("services_offered", [])
        enriched["works_with"] = profile.get("works_with", [])
        enriched["area_of_expertise"] = profile.get("scope_of_practice", [])
        enriched["professional_titles"] = profile.get("professional_titles", [])
        enriched["qualifications"] = profile.get("qualifications", [])
        enriched["memberships"] = profile.get("memberships", [])
        enriched["service_areas"] = profile.get("service_areas", [])
        enriched["about"] = profile.get("about", "")
        enriched["profile_approach"] = profile.get("approach", "")

        # Only apply availability when the profile's service-area cards
        # provide an explicit True/False result. None means unknown.
        if profile.get("in_person") is not None:
            enriched["in_person"] = profile["in_person"]
        if profile.get("online_available") is not None:
            enriched["online_available"] = profile["online_available"]
        if profile.get("city"):
            enriched["city"] = profile["city"]

        return enriched

    def enrich_profiles(self, therapists, delay=1.0):
        """Enrich directory records sequentially; preserve records on errors."""
        enriched = []
        for index, therapist in enumerate(therapists):
            record = dict(therapist)
            try:
                record = self.enrich_profile(record)
            except requests.RequestException as exc:
                record["profile_enrichment_error"] = str(exc)
            enriched.append(record)
            if delay and index < len(therapists) - 1:
                time.sleep(max(0.0, float(delay)))
        return enriched

    def get_therapists(self, enrich_profiles=False, delay=1.0):
        """Fetch directory listings; profile enrichment is opt-in."""
        therapists = self.parse(self.fetch())
        if enrich_profiles:
            return self.enrich_profiles(therapists, delay=delay)
        return therapists

def inspect_profile(profile_url):
    print()
    print("=" * 70)
    print("THERAPIST PROFILE INSPECTION")
    print("=" * 70)

    print(f"URL: {profile_url}")

    response = requests.get(
        profile_url,
        headers=HEADERS,
        timeout=20,
    )

    print(f"HTTP status: {response.status_code}")
    print(f"HTML size  : {len(response.text):,} characters")

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser",
    )

    print()
    print("TITLE")
    print("-" * 70)

    if soup.title:
        print(
            soup.title.get_text(
                " ",
                strip=True,
            )
        )

    print()
    print("HEADINGS")
    print("-" * 70)

    for heading in soup.find_all(
        ["h1", "h2", "h3", "h4"]
    )[:40]:

        text = heading.get_text(
            " ",
            strip=True,
        )

        if text:
            print(
                f"{heading.name.upper():<4} "
                f"{text[:150]}"
            )

    print()
    print("LOCATION / ADDRESS TEXT")
    print("-" * 70)

    page_text = soup.get_text(
        "\n",
        strip=True,
    )

    location_keywords = [
        "Hyderabad",
        "India",
        "Address",
        "Location",
        "clinic",
        "office",
    ]

    lines = page_text.splitlines()

    for index, line in enumerate(lines):

        if any(
            keyword.lower() in line.lower()
            for keyword in location_keywords
        ):

            start = max(
                0,
                index - 2,
            )

            end = min(
                len(lines),
                index + 4,
            )

            print(
                "\n".join(lines[start:end])
            )

            print("-" * 50)

    print()
    print("LINKS")
    print("-" * 70)

    for link in soup.find_all(
        "a",
        href=True,
    ):

        text = link.get_text(
            " ",
            strip=True,
        )

        href = link["href"]

        if (
            text
            or "map" in href.lower()
            or "location" in href.lower()
        ):
            if any(
                word in (
                    text + " " + href
                ).lower()
                for word in [
                    "map",
                    "location",
                    "address",
                    "whatsapp",
                    "call",
                ]
            ):
                print(
                    f"{text[:100]} -> {href}"
                )

    print()
    print("=" * 70)
    print("PROFILE INSPECTION COMPLETE")
    print("=" * 70)

def print_results(therapists):
    print()
    print("=" * 70)
    print(
        f"THERAPYROUTE: {len(therapists)} "
        "THERAPISTS PARSED"
    )
    print("=" * 70)

    for index, therapist in enumerate(
        therapists,
        start=1,
    ):
        print()
        print(
            f"[{index}] "
            f"{therapist['name']}"
        )

        print(
            f"    Qualification : "
            f"{therapist['qualification']}"
        )

        print(
            f"    Profession    : "
            f"{therapist['profession']}"
        )

        print(
            f"    Availability  : "
            f"in-person={therapist['in_person']}, "
            f"online={therapist['online_available']}"
        )

        print(
            f"    Approaches    : "
            f"{', '.join(therapist['approaches'])}"
        )

        print(
            f"    Languages     : "
            f"{', '.join(therapist['languages'])}"
        )

        print(
            f"    Concerns      : "
            f"{', '.join(therapist['specializations'])}"
        )

        print(
            f"    Location      : "
            f"{therapist['area']}"
        )

        print(
            f"    Profile       : "
            f"{therapist['profile_url']}"
        )

        print("-" * 70)


if __name__ == "__main__":
    adapter = TherapyRouteAdapter()

    try:
        therapists = adapter.get_therapists()

        print_results(therapists)

        if therapists:
            inspect_profile(
                therapists[0]["profile_url"]
            )

    except requests.RequestException as exc:
        print()
        print("ERROR: Could not fetch TherapyRoute.")
        print(exc)