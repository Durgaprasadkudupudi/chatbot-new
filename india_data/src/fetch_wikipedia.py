"""
Fetch text articles about India from Wikipedia.

Downloads plain-text extracts of Wikipedia articles and saves them
as .txt files in data/text/.
"""

import json
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "data" / "text"
TEXT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "IndiaMultimodalCorpus/1.0 (educational research project; local development)",
}

TEXT_TOPICS = [
    "Taj Mahal",
    "Indian cuisine",
    "Holi",
    "Kathak",
    "Indian Railways",
    "Kerala",
    "Varanasi",
    "Bengal tiger",
    "Indian classical music",
    "Mughal architecture",
    "Ayurveda",
    "Cricket in India",
    "Bollywood",
    "Spices of India",
    "Monsoon of India",
]


def fetch_article(title: str) -> dict:
    """Fetch a Wikipedia article as plain text."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": True,
        "exlimit": 1,
        "titles": title,
    }
    resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    pages = data.get("query", {}).get("pages", {})
    for page_id, page_data in pages.items():
        return {
            "title": page_data.get("title", title),
            "extract": page_data.get("extract", ""),
            "pageid": page_id,
        }
    return {"title": title, "extract": "", "pageid": ""}


def fetch_page_info(title: str) -> dict:
    """Fetch additional page metadata."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "info|categories",
        "inprop": "url",
        "titles": title,
    }
    resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    pages = data.get("query", {}).get("pages", {})
    for page_id, page_data in pages.items():
        categories = [
            c.get("title", "").replace("Category:", "")
            for c in page_data.get("categories", [])
        ]
        return {
            "url": page_data.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
            "categories": categories,
        }
    return {"url": "", "categories": []}


def main():
    metadata = []
    print(f"\n{'='*60}")
    print("Fetching Wikipedia articles about India")
    print(f"{'='*60}")

    for topic in TEXT_TOPICS:
        safe_name = topic.lower().replace(" ", "_").replace("-", "_")
        txt_path = TEXT_DIR / f"{safe_name}.txt"

        print(f"\n[Query] {topic}")

        article = fetch_article(topic)
        extract = article.get("extract", "")

        if not extract or len(extract) < 100:
            print(f"  [WARN] Empty or very short extract for '{topic}'")
            continue

        info = fetch_page_info(topic)

        # Write text file
        header = f"""Title: {article['title']}
Source: {info['url']}
License: CC-BY-SA 4.0 (Wikipedia)
Date Accessed: {time.strftime('%Y-%m-%d')}

{'='*70}

"""
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(header + extract)

        # Build metadata
        meta = {
            "id": f"ind_txt_{safe_name}",
            "modality": "text",
            "title": article["title"],
            "description": extract[:300].replace("\n", " "),
            "topic": topic,
            "tags": topic.lower().split() + [t.lower() for t in info["categories"][:5]],
            "source_url": info["url"],
            "license": "CC-BY-SA 4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "creator": "Wikipedia contributors",
            "date_created": "",
            "mime": "text/plain",
            "size_bytes": txt_path.stat().st_size if txt_path.exists() else 0,
            "filename": f"text/{safe_name}.txt",
            "local_path": str(txt_path.relative_to(BASE_DIR)),
        }
        metadata.append(meta)

        print(f"  [OK] Saved {txt_path.name} ({len(extract):,} chars)")
        time.sleep(0.5)

    # Save metadata
    metadata_path = BASE_DIR / "metadata_text.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"TOTAL TEXT ARTICLES: {len(metadata)}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
