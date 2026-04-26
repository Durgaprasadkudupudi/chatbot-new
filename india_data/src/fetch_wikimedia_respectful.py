"""
Fetch media (photos, videos, audio) from Wikimedia Commons - RESPECTFUL VERSION.

Uses throttling, retries, and thumbnail URLs to avoid rate limiting.
Only fetches missing modalities.
"""

import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
API_URL = "https://commons.wikimedia.org/w/api.php"
HEADERS = {
    "User-Agent": "IndiaMultimodalCorpus/1.0 (educational research project; local development)",
}

# Throttle settings
MIN_SLEEP = 2.0          # seconds between API calls
DOWNLOAD_SLEEP = 3.0     # seconds between file downloads
MAX_RETRIES = 3

# Already have photos - skip if 15 exist
HAVE_PHOTOS = len(list((DATA_DIR / "photos").glob("*"))) >= 15


def commons_api(params: dict) -> dict:
    """Make a GET request to the Wikimedia Commons API."""
    default_params = {"format": "json"}
    default_params.update(params)
    resp = requests.get(API_URL, params=default_params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def search_files(query: str, namespace: int = 6, limit: int = 20) -> list:
    """Search Commons for files matching a query."""
    data = commons_api({
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srnamespace": namespace,
        "srlimit": limit,
    })
    return data.get("query", {}).get("search", [])


def get_file_info(titles: list) -> dict:
    """Get detailed file info including thumbnail URLs."""
    if not titles:
        return {}
    data = commons_api({
        "action": "query",
        "titles": "|".join(titles),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|user|extmetadata|canonicaltitle",
        "iiurlwidth": 1280,
    })
    pages = data.get("query", {}).get("pages", {})
    result = {}
    for page_id, page_data in pages.items():
        title = page_data.get("title", "")
        info = (page_data.get("imageinfo") or [{}])[0]
        result[title] = info
    return result


def download_file(url: str, dest: Path, retries: int = MAX_RETRIES) -> bool:
    """Download a file with retry logic for 429 errors."""
    for attempt in range(retries):
        try:
            time.sleep(DOWNLOAD_SLEEP)
            resp = requests.get(url, stream=True, headers=HEADERS, timeout=60)
            if resp.status_code == 429:
                wait = (attempt + 1) * 5
                print(f"    [429] Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
        except Exception as e:
            print(f"    [ERROR] Attempt {attempt+1}/{retries}: {e}")
            time.sleep(2)
    return False


def extract_license(extmetadata: dict) -> tuple:
    """Extract license name and URL from extmetadata."""
    license_data = extmetadata.get("License", {})
    license_name = license_data.get("value", "Unknown")
    license_short = extmetadata.get("LicenseShortName", {}).get("value", "")
    if license_short:
        license_name = license_short
    license_url = extmetadata.get("LicenseUrl", {}).get("value", "")
    if not license_url:
        license_map = {
            "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
            "CC0 1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
            "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
            "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
            "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
            "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
            "Public domain": "https://commons.wikimedia.org/wiki/Template:PD",
        }
        license_url = license_map.get(license_name, "")
    return license_name, license_url


def extract_metadata(info: dict, title: str, topic: str, modality: str) -> dict:
    """Build a metadata record from Wikimedia file info."""
    extmetadata = info.get("extmetadata", {})
    license_name, license_url = extract_license(extmetadata)
    artist = extmetadata.get("Artist", {}).get("value", "Unknown")
    description = extmetadata.get("ImageDescription", {}).get("value", "")
    date = extmetadata.get("DateTimeOriginal", {}).get("value", "")
    if not date:
        date = extmetadata.get("DateTime", {}).get("value", "")

    return {
        "id": f"ind_{modality[:3]}_{topic.lower().replace(' ', '_').replace('-', '_')}",
        "modality": modality,
        "title": title.replace("File:", "").replace("_", " ").rsplit(".", 1)[0],
        "description": description[:500] if description else f"Media about {topic}",
        "topic": topic,
        "tags": topic.lower().split(),
        "source_url": info.get("descriptionurl", ""),
        "file_url": info.get("url", ""),
        "license": license_name,
        "license_url": license_url,
        "creator": artist[:200] if artist else "Unknown",
        "date_created": date[:50] if date else "",
        "mime": info.get("mime", ""),
        "size_bytes": info.get("size", 0),
        "width": info.get("width", None),
        "height": info.get("height", None),
    }


def is_good_license(license_name: str) -> bool:
    """Check if license is permissive enough for our use."""
    name = license_name.upper()
    good = ["CC0", "CC BY", "CC-BY", "PUBLIC DOMAIN", "PD"]
    return any(g in name for g in good)


VIDEO_TOPICS = [
    "Ganga aarti Varanasi ceremony",
    "Kathakali dance performance Kerala",
    "Indian train railway station",
    "India city traffic street",
    "Indian street food cooking",
    "Kerala rain monsoon India",
    "Delhi metro train India",
    "Indian saree weaving textile",
    "Indian elephant wildlife sanctuary",
    "India cricket match stadium",
    "Indian wedding procession baraat",
    "Indian market vendor street",
]

AUDIO_TOPICS = [
    "sitar raga Indian classical music",
    "tabla solo Indian percussion",
    "Sanskrit chant mantra India",
    "temple bells India Hindu",
    "Indian street vendor call",
    "monsoon rain India thunder",
    "Hindi poetry recitation India",
    "dhol drum Punjabi India",
    "bansuri flute Indian classical",
    "Indian folk music traditional",
    "Indian railway train announcement",
    "Indian cooking spices grinding",
]


def fetch_modality(topics: list, modality: str, target_count: int, file_exts: tuple) -> list:
    """Fetch files for a given modality from Commons."""
    collected = []
    print(f"\n{'='*60}")
    print(f"Fetching {modality.upper()} (target: {target_count})")
    print(f"{'='*60}")

    for topic in topics:
        if len(collected) >= target_count:
            break

        print(f"\n[Query] {topic}")
        time.sleep(MIN_SLEEP)
        results = search_files(f"{topic} filetype:{modality}", limit=15)

        for result in results:
            if len(collected) >= target_count:
                break

            title = result.get("title", "")
            if not title.startswith("File:"):
                continue

            # Skip if already downloaded
            safe_topic = topic.lower().replace(" ", "_")[:30]
            dest_dir = DATA_DIR / modality_map[modality]
            existing = list(dest_dir.glob("*"))
            if len(existing) >= target_count:
                print(f"  [SKIP] Already have enough {modality} files")
                break

            # Get detailed file info
            time.sleep(MIN_SLEEP)
            info_map = get_file_info([title])
            info = info_map.get(title, {})

            if not info:
                continue

            # Check MIME type
            mime = info.get("mime", "").lower()
            if modality == "video" and not mime.startswith("video/"):
                continue
            if modality == "audio" and not (mime.startswith("audio/") or mime.startswith("application/ogg")):
                continue

            # Check file extension
            url = info.get("url", "")
            if not any(url.lower().endswith(ext) for ext in file_exts):
                continue

            # Check license
            extmetadata = info.get("extmetadata", {})
            license_name, _ = extract_license(extmetadata)
            if not is_good_license(license_name):
                print(f"  [SKIP] {title} -- license '{license_name}' not permissive")
                continue

            # Build filename
            file_name = title.replace("File:", "").replace(" ", "_")
            file_name = "".join(c for c in file_name if c.isalnum() or c in "._-").rstrip(".")
            if not file_name:
                file_name = f"{safe_topic}_{len(collected)+1}.webm"

            dest_path = dest_dir / file_name

            # Skip if already exists
            if dest_path.exists():
                print(f"  [SKIP] Already have {file_name}")
                continue

            print(f"  [DOWNLOAD] {file_name} ({license_name})")
            if download_file(url, dest_path):
                meta = extract_metadata(info, title, topic, modality_map[modality])
                meta["filename"] = f"{modality_map[modality]}/{file_name}"
                meta["local_path"] = str(dest_path.relative_to(BASE_DIR))
                collected.append(meta)
                print(f"  [OK] Saved ({meta['size_bytes']:,} bytes)")
            else:
                print(f"  [FAIL] Download failed")

    print(f"\n[RESULT] Collected {len(collected)} {modality} files")
    return collected


modality_map = {
    "video": "videos",
    "audio": "audio",
}


def main():
    all_metadata = []

    # Load existing metadata if present
    metadata_path = BASE_DIR / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            all_metadata = json.load(f)
        # Keep only photo metadata
        all_metadata = [m for m in all_metadata if m.get("modality") == "photos"]
        print(f"[INFO] Keeping {len(all_metadata)} existing photo records")

    # Fetch videos (skip if already have 12)
    have_videos = len(list((DATA_DIR / "videos").glob("*")))
    if have_videos < 12:
        videos = fetch_modality(
            VIDEO_TOPICS, "video", 12 - have_videos,
            file_exts=(".mp4", ".webm", ".ogv")
        )
        all_metadata.extend(videos)
    else:
        print("\n[INFO] Already have 12+ videos, skipping")

    # Fetch audio (skip if already have 12)
    have_audio = len(list((DATA_DIR / "audio").glob("*")))
    if have_audio < 12:
        audio = fetch_modality(
            AUDIO_TOPICS, "audio", 12 - have_audio,
            file_exts=(".mp3", ".ogg", ".oga", ".wav", ".flac", ".opus")
        )
        all_metadata.extend(audio)
    else:
        print("\n[INFO] Already have 12+ audio, skipping")

    # Save metadata
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"TOTAL COLLECTED: {len(all_metadata)} items")
    print(f"  Photos: {len([m for m in all_metadata if m.get('modality') == 'photos'])}")
    print(f"  Videos: {len([m for m in all_metadata if m.get('modality') == 'videos'])}")
    print(f"  Audio:  {len([m for m in all_metadata if m.get('modality') == 'audio'])}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
