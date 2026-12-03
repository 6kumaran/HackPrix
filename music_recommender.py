"""
HackPrix - Real-World Music Recommendation
-------------------------------------------
Free music discovery using Apple's public iTunes Search API.

HackPrix DOES NOT play music.

It only:
    1. Finds real-world songs.
    2. Filters poor-quality catalog results.
    3. Ranks/diversifies recommendations.
    4. Generates external listening links.

Supported destinations:
    - Spotify
    - YouTube
    - Apple Music
"""

from functools import lru_cache
from urllib.parse import quote_plus

import requests


# ============================================================
# Configuration
# ============================================================

ITUNES_SEARCH_URL = "https://itunes.apple.com/search"

COUNTRY = "IN"

RESULTS_PER_SEARCH = 50


# ============================================================
# Emotion → Music Strategy
# ============================================================

EMOTION_SEARCH_TERMS = {

    "Happy": [
        "happy Bollywood songs",
        "feel good Bollywood",
        "happy Hindi songs",
        "upbeat pop songs",
        "feel good songs",
        "energetic songs",
    ],

    "Sad": [
        "sad Bollywood songs",
        "emotional Hindi songs",
        "heartbreak Bollywood",
        "sad acoustic songs",
        "emotional songs",
        "comforting songs",
    ],

    "Angry": [
        "calm Bollywood songs",
        "relaxing Hindi songs",
        "calm pop songs",
        "stress relief music",
        "peaceful songs",
        "chill songs",
    ],

    "Fear": [
        "calming Bollywood songs",
        "peaceful Hindi songs",
        "soothing songs",
        "calm acoustic songs",
        "reassuring songs",
        "peaceful music",
    ],

    "Disgust": [
        "chill Bollywood songs",
        "relaxing Hindi songs",
        "mellow songs",
        "calm pop songs",
        "chill music",
        "feel good songs",
    ],

    "Surprise": [
        "energetic Bollywood songs",
        "exciting Hindi songs",
        "upbeat Bollywood",
        "energetic pop songs",
        "party songs",
        "feel good songs",
    ],

    "Neutral": [
        "popular Bollywood songs",
        "popular Hindi songs",
        "feel good songs",
        "chill pop songs",
        "popular songs",
        "upbeat songs",
    ],
}


# ============================================================
# Words that usually indicate poor recommendation candidates
# ============================================================

JUNK_TERMS = {
    "sleep music",
    "sleep sounds",
    "sleep meditation",
    "alpha waves",
    "delta waves",
    "theta waves",
    "healing frequency",
    "healing frequencies",
    "brain waves",
    "relaxation sounds",
    "nature sounds",
    "background music",
    "study music",
    "meditation music",
    "white noise",
    "rain sounds",
    "ocean sounds",
    "asmr",
    "binaural",
    "spa music",
    "ambient sounds",
}


# ============================================================
# Generic / low-value artist indicators
# ============================================================

LOW_VALUE_ARTIST_TERMS = {
    "sleepy",
    "relaxation",
    "meditation",
    "nature sounds",
    "study music",
    "background music",
    "healing",
    "white noise",
}


# ============================================================
# API Search
# ============================================================

@lru_cache(maxsize=64)
def _search_itunes(term):
    """
    Search Apple's public music catalog.

    Results are cached so repeated emotion requests don't
    continuously hit the external service.
    """

    params = {
        "term": term,
        "country": COUNTRY,
        "media": "music",
        "entity": "song",
        "limit": RESULTS_PER_SEARCH,
        "explicit": "No",
    }

    try:

        response = requests.get(
            ITUNES_SEARCH_URL,
            params=params,
            timeout=8,
        )

        response.raise_for_status()

        data = response.json()

        return data.get("results", [])

    except requests.RequestException as exc:

        print(
            f"[Music] Search failed for '{term}': {exc}"
        )

        return []


# ============================================================
# Filtering
# ============================================================

def _normalise(value):
    return " ".join(
        str(value or "")
        .lower()
        .strip()
        .split()
    )


def _is_junk(result):
    """
    Reject obvious non-song / low-value catalog results.
    """

    track = _normalise(result.get("trackName"))
    artist = _normalise(result.get("artistName"))
    album = _normalise(result.get("collectionName"))

    combined = f"{track} {artist} {album}"

    # Reject obvious generic music products.
    for term in JUNK_TERMS:

        if term in combined:
            return True

    # Reject generic artist names.
    for term in LOW_VALUE_ARTIST_TERMS:

        if term in artist:
            return True

    return False


def _clean_track(result):
    """
    Convert Apple's result into HackPrix format.
    """

    name = result.get("trackName", "Unknown")
    artist = result.get("artistName", "Unknown")

    query = quote_plus(
        f"{name} {artist}"
    )

    return {
        "name": name,
        "artist": artist,
        "album": result.get(
            "collectionName",
            ""
        ),
        "genre": result.get(
            "primaryGenreName",
            ""
        ),
        "artwork": result.get(
            "artworkUrl100",
            ""
        ),

        # Exact Apple Music result when available.
        "apple_music_url": result.get(
            "trackViewUrl",
            ""
        ),

        # Search destinations — no API required.
        "spotify_url": (
            "https://open.spotify.com/search/"
            + query
        ),

        "youtube_url": (
            "https://www.youtube.com/results?search_query="
            + query
        ),
    }


# ============================================================
# Recommendation Ranking
# ============================================================

def _score_track(result, emotion):
    """
    Lightweight quality score.

    This is intentionally conservative. We don't pretend that
    the catalog API provides reliable emotion scores.
    """

    score = 0

    track = _normalise(
        result.get("trackName")
    )

    artist = _normalise(
        result.get("artistName")
    )

    genre = _normalise(
        result.get("primaryGenreName")
    )

    combined = f"{track} {artist} {genre}"

    # Prefer recognizable / conventional song results.
    if result.get("trackViewUrl"):
        score += 2

    if result.get("artistName"):
        score += 2

    if result.get("collectionName"):
        score += 1

    # Prefer actual common music genres.
    useful_genres = {
        "pop",
        "bollywood",
        "indian",
        "rock",
        "alternative",
        "hip-hop",
        "r&b",
        "electronic",
        "dance",
        "soundtrack",
    }

    for g in useful_genres:

        if g in genre:

            score += 2
            break

    # Emotion-specific keywords.
    positive_terms = {

        "Happy": [
            "happy",
            "love",
            "life",
            "sun",
            "dance",
            "party",
            "good",
        ],

        "Sad": [
            "sad",
            "love",
            "heart",
            "lonely",
            "broken",
            "memory",
            "rain",
        ],

        "Angry": [
            "calm",
            "peace",
            "relax",
            "chill",
            "love",
        ],

        "Fear": [
            "calm",
            "peace",
            "safe",
            "love",
            "hope",
            "light",
        ],

        "Disgust": [
            "calm",
            "chill",
            "relax",
            "love",
            "good",
        ],

        "Surprise": [
            "dance",
            "party",
            "energy",
            "love",
            "happy",
            "exciting",
        ],

        "Neutral": [
            "love",
            "life",
            "good",
            "summer",
            "dance",
        ],
    }

    for term in positive_terms.get(
        emotion,
        []
    ):

        if term in combined:

            score += 1

    return score


# ============================================================
# Public Recommendation Function
# ============================================================

def recommend_songs(
    emotion,
    count=5,
):
    """
    Return real-world recommendations for the detected emotion.

    Each result contains:

        name
        artist
        album
        genre
        artwork
        spotify_url
        youtube_url
        apple_music_url
    """

    if not emotion:

        return []

    emotion = emotion.strip().capitalize()

    # Normalize detector naming to recommender naming.
    emotion_aliases = {
        "Surprised": "Surprise",
    }

    emotion = emotion_aliases.get(
        emotion,
        emotion
    )

    search_terms = EMOTION_SEARCH_TERMS.get(
        emotion,
        EMOTION_SEARCH_TERMS["Neutral"],
    )

    candidates = []

    seen = set()

    # --------------------------------------------------------
    # Search multiple targeted queries
    # --------------------------------------------------------

    for term in search_terms:

        results = _search_itunes(term)

        for result in results:

            if _is_junk(result):
                continue

            name = result.get(
                "trackName"
            )

            artist = result.get(
                "artistName"
            )

            url = result.get(
                "trackViewUrl"
            )

            if not name or not artist or not url:
                continue

            key = (
                _normalise(name),
                _normalise(artist),
            )

            if key in seen:
                continue

            seen.add(key)

            score = _score_track(
                result,
                emotion,
            )

            candidates.append(
                (
                    score,
                    result,
                )
            )

    # --------------------------------------------------------
    # Rank
    # --------------------------------------------------------

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    # --------------------------------------------------------
    # Diversity control
    #
    # Avoid returning five songs by the same artist.
    # --------------------------------------------------------

    recommendations = []

    artist_counts = {}

    for score, result in candidates:

        artist = _normalise(
            result.get("artistName")
        )

        current_count = artist_counts.get(
            artist,
            0,
        )

        if current_count >= 2:
            continue

        artist_counts[artist] = (
            current_count + 1
        )

        recommendations.append(
            _clean_track(result)
        )

        if len(recommendations) >= count:
            break

    return recommendations


# ============================================================
# Cache Control
# ============================================================

def clear_music_cache():
    """
    Clear cached searches.

    Useful during development.
    """

    _search_itunes.cache_clear()


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print(
        "HackPrix Real-World Music Recommendation Test"
    )

    print(
        "Source: Apple's public music catalog"
    )

    print(
        "Playback: External only\n"
    )

    test_emotions = [
        "Happy",
        "Sad",
        "Angry",
        "Fear",
        "Disgust",
        "Surprise",
        "Neutral",
    ]

    for emotion in test_emotions:

        print(
            f"\n{'=' * 60}"
        )

        print(
            f"EMOTION: {emotion}"
        )

        print(
            f"{'=' * 60}"
        )

        songs = recommend_songs(
            emotion,
            count=5,
        )

        if not songs:

            print(
                "No recommendations found."
            )

            continue

        for index, song in enumerate(
            songs,
            start=1,
        ):

            print(
                f"\n{index}. "
                f"{song['name']}"
            )

            print(
                f"   Artist : {song['artist']}"
            )

            print(
                f"   Genre  : {song['genre']}"
            )

            print(
                f"   Spotify: {song['spotify_url']}"
            )

            print(
                f"   YouTube: {song['youtube_url']}"
            )

            print(
                f"   Apple  : {song['apple_music_url']}"
            )