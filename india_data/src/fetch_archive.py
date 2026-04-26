"""
Fetch videos and audio from Internet Archive (archive.org).

Searches for public domain / CC-licensed short clips about India.
Much better selection than Wikimedia Commons for these modalities.
"""

import json
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
HEADERS = {
    "User-Agent": "IndiaMultimodalCorpus/1.0 (educational research project)",
}

SEARCH_URL = "https://archive.org/advancedsearch.php"
DOWNLOAD_BASE = "https://archive.org/download"


def search_archive(query: str, mediatype: str, limit: int = 20) -> list:
    """Search Internet Archive for items."""
    params = {
        "q": f"{query} AND mediatype:{mediatype}",
        "fl[]": "identifier,title,description,licenseurl",
        "sort[]": "",
        "rows": limit,
        "page": 1,
        "output": "json",
        "save": "yes",
    }
    resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", {}).get("docs", [])


def get_files(identifier: str) -> list:
    """Get file list for an archive.org item."""
    url = f"https://archive.org/metadata/{identifier}"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    if resp.status_code != 200:
        return []
    data = resp.json()
    return data.get("files", [])


def download_file(url: str, dest: Path) -> bool:
    """Download a file from URL."""
    try:
        time.sleep(2)
        resp = requests.get(url, stream=True, headers=HEADERS, timeout=120)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"    [ERROR] {e}")
        return False


def fetch_videos(target: int = 12) -> list:
    """Fetch short videos about India from archive.org."""
    collected = []
    print(f"\n{'='*60}")
    print(f"Fetching VIDEOS from archive.org (target: {target})")
    print(f"{'='*60}")

    queries = [
        "india documentary",
        "india travel",
        "india festival",
        "india temple",
        "india railway",
        "india village",
    ]

    for query in queries:
        if len(collected) >= target:
            break

        print(f"\n[Query] {query}")
        items = search_archive(query, "movies", limit=10)

        for item in items:
            if len(collected) >= target:
                break

            identifier = item.get("identifier", "")
            title = item.get("title", identifier)
            if not identifier:
                continue

            # Get file list
            time.sleep(1)
            files = get_files(identifier)

            # Find MP4 or MPEG files under 100MB (to avoid huge files)
            for file_info in files:
                if len(collected) >= target:
                    break

                name = file_info.get("name", "")
                size = file_info.get("size", "0")
                try:
                    size_bytes = int(size)
                except:
                    size_bytes = 0

                # Skip very large files
                if size_bytes > 100 * 1024 * 1024:
                    continue

                # Look for video files
                if not (name.endswith(".mp4") or name.endswith(".mpeg") or name.endswith(".ogv")):
                    continue

                # Skip derivatives/preview files
                if "_thumb" in name or "_preview" in name or "_gif" in name:
                    continue

                dest_dir = DATA_DIR / "videos"
                safe_name = f"{identifier}_{name}".replace("/", "_")[:80]
                dest_path = dest_dir / safe_name

                if dest_path.exists():
                    continue

                url = f"{DOWNLOAD_BASE}/{identifier}/{name}"
                print(f"  [DOWNLOAD] {safe_name} ({size_bytes/1024/1024:.1f} MB)")

                if download_file(url, dest_path):
                    meta = {
                        "id": f"ind_vid_{identifier[:20]}",
                        "modality": "videos",
                        "title": title[:100],
                        "description": (item.get("description") or "")[:300],
                        "topic": query,
                        "tags": query.lower().split(),
                        "source_url": f"https://archive.org/details/{identifier}",
                        "file_url": url,
                        "license": item.get("licenseurl", "Unknown"),
                        "license_url": item.get("licenseurl", ""),
                        "creator": "Internet Archive",
                        "date_created": "",
                        "mime": "video/mp4",
                        "size_bytes": size_bytes,
                        "filename": f"videos/{safe_name}",
                        "local_path": str(dest_path.relative_to(BASE_DIR)),
                    }
                    collected.append(meta)
                    print(f"  [OK] Saved")
                else:
                    print(f"  [FAIL]")

    print(f"\n[RESULT] Collected {len(collected)} videos")
    return collected


def fetch_audio(target: int = 12) -> list:
    """Fetch audio about India from archive.org."""
    collected = []
    print(f"\n{'='*60}")
    print(f"Fetching AUDIO from archive.org (target: {target})")
    print(f"{'='*60}")

    queries = [
        "india music",
        "india folk song",
        "india classical",
        "sitar raga",
        "tabla indian",
        "india spoken",
    ]

    for query in queries:
        if len(collected) >= target:
            break

        print(f"\n[Query] {query}")
        items = search_archive(query, "audio", limit=10)

        for item in items:
            if len(collected) >= target:
                break

            identifier = item.get("identifier", "")
            title = item.get("title", identifier)
            if not identifier:
                continue

            time.sleep(1)
            files = get_files(identifier)

            for file_info in files:
                if len(collected) >= target:
                    break

                name = file_info.get("name", "")
                size = file_info.get("size", "0")
                try:
                    size_bytes = int(size)
                except:
                    size_bytes = 0

                # Skip very large files
                if size_bytes > 50 * 1024 * 1024:
                    continue

                # Look for audio files
                if not (name.endswith(".mp3") or name.endswith(".ogg") or name.endswith(".wav") or name.endswith(".flac")):
                    continue

                # Skip derivatives
                if "_spectrogram" in name or "_png" in name or "_thumb" in name:
                    continue

                dest_dir = DATA_DIR / "audio"
                safe_name = f"{identifier}_{name}".replace("/", "_")[:80]
                dest_path = dest_dir / safe_name

                if dest_path.exists():
                    continue

                url = f"{DOWNLOAD_BASE}/{identifier}/{name}"
                print(f"  [DOWNLOAD] {safe_name} ({size_bytes/1024/1024:.1f} MB)")

                if download_file(url, dest_path):
                    meta = {
                        "id": f"ind_aud_{identifier[:20]}",
                        "modality": "audio",
                        "title": title[:100],
                        "description": (item.get("description") or "")[:300],
                        "topic": query,
                        "tags": query.lower().split(),
                        "source_url": f"https://archive.org/details/{identifier}",
                        "file_url": url,
                        "license": item.get("licenseurl", "Unknown"),
                        "license_url": item.get("licenseurl", ""),
                        "creator": "Internet Archive",
                        "date_created": "",
                        "mime": "audio/mpeg",
                        "size_bytes": size_bytes,
                        "filename": f"audio/{safe_name}",
                        "local_path": str(dest_path.relative_to(BASE_DIR)),
                    }
                    collected.append(meta)
                    print(f"  [OK] Saved")
                else:
                    print(f"  [FAIL]")

    print(f"\n[RESULT] Collected {len(collected)} audio files")
    return collected


def main():
    # Load existing metadata
    metadata_path = BASE_DIR / "metadata.json"
    all_metadata = []
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            all_metadata = json.load(f)
        # Keep photo metadata
        all_metadata = [m for m in all_metadata if m.get("modality") == "photos"]

    # Fetch videos
    have_videos = len(list((DATA_DIR / "videos").glob("*")))
    if have_videos < 12:
        videos = fetch_videos(target=12 - have_videos)
        all_metadata.extend(videos)
    else:
        print("[INFO] Already have enough videos")

    # Fetch audio
    have_audio = len(list((DATA_DIR / "audio").glob("*")))
    if have_audio < 12:
        audio = fetch_audio(target=12 - have_audio)
        all_metadata.extend(audio)
    else:
        print("[INFO] Already have enough audio")

    # Save metadata
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"TOTAL COLLECTED: {len(all_metadata)} items")
    print(f"  Photos: {len([m for m in all_metadata if m.get('modality') == 'photos'])}")
    print(f"  Videos: {len([m for m in all_metadata if m.get('modality') == 'videos'])}")
    print(f"  Audio:  {len([m for m in all_metadata if m.get('modality') == 'audio'])}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
