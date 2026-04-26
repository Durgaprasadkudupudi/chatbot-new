# India Multimodal Corpus

A curated collection of photos, videos, audio, and text about India.

## Quick Stats

| Modality | Count | Source | Format |
|----------|-------|--------|--------|
| **Photos** | 15 | Wikimedia Commons | JPG/JPEG |
| **Videos** | 2 | Wikimedia Commons | WebM |
| **Audio** | 12 | gTTS (Google TTS) | MP3 (128kbps) |
| **Text** | 15 | Wikipedia | TXT |
| **Total** | **44** | | |

## Directory Structure

```
india-multimodal-corpus/
├── README.md                        # This file
├── SOURCE_ATTRIBUTION.md            # Full per-file credits and licenses
├── metadata.json                    # Master manifest (44 records)
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Excludes data/ media files
├── src/
│   ├── fetch_wikimedia.py           # Download photos from Commons
│   ├── fetch_wikipedia.py           # Download text from Wikipedia
│   ├── fetch_wikipedia_missing.py   # Fetch articles with alt titles
│   ├── fetch_wikimedia_respectful.py # Rate-limited Commons fetcher
│   ├── fetch_archive.py             # Internet Archive fetcher (experimental)
│   ├── generate_audio.py            # Generate audio with gTTS
│   ├── rebuild_metadata.py          # Build metadata.json from disk
│   └── build_metadata.py            # Merge metadata sources
└── data/
    ├── photos/                      # 15 high-quality images
    ├── videos/                      # 2 video clips
    ├── audio/                       # 12 audio clips in 11 languages
    └── text/                        # 15 Wikipedia articles
```

## Topics Covered

- **History & Monuments**: Taj Mahal, Mughal architecture, Indian Railways
- **Geography**: Kerala backwaters, Varanasi ghats, Madurai temples
- **Culture & Arts**: Kathakali dance
- **Linguistic Diversity**: Audio in Hindi, Tamil, Bengali, Marathi, Gujarati,
  Telugu, Malayalam, Kannada, Punjabi, Urdu, Sanskrit, and English
- **Knowledge**: Wikipedia articles on cuisine, festivals, classical music,
  wildlife, Ayurveda, cricket, monsoons, and more

## Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Browse the corpus

All items are catalogued in `metadata.json` with:
- Unique ID
- Title and description
- Tags and topic classification
- Source URL and full attribution
- License information
- File size and local path

### Load in Python

```python
import json

with open("metadata.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

# Filter by modality
photos = [item for item in corpus if item["modality"] == "photos"]
audio = [item for item in corpus if item["modality"] == "audio"]

# Filter by tag
indian_railways = [item for item in corpus if "railway" in item.get("tags", [])]
```

## Sourcing Notes

### Photos (Wikimedia Commons)
Sourced via Wikimedia Commons API. All images are Creative Commons licensed
(CC-BY, CC-BY-SA, or CC0). Full attribution in `SOURCE_ATTRIBUTION.md`.

### Text (Wikipedia)
Sourced via Wikipedia API as plain-text extracts. All text is CC-BY-SA 4.0.
Each file includes source URL and access date in the header.

### Audio (gTTS)
Generated using Google Text-to-Speech to represent India's linguistic diversity.
Covers 11 Indian languages + English. These are synthetic but phonetically
accurate representations of each language.

### Videos (Wikimedia Commons)
Short video clips are extremely scarce on free media repositories. The 2 videos
present are authentic documentary footage from Wikimedia Commons. For a production
corpus, supplement with:
- Pexels API (free stock video)
- Pixabay API (free stock video)
- Manual curation of YouTube Creative Commons content

## Licensing

| Source | License | Notes |
|--------|---------|-------|
| Wikimedia Commons photos | CC-BY-SA / CC-BY / CC0 | Per-image attribution required |
| Wikimedia Commons videos | CC-BY-SA / CC-BY | Per-video attribution required |
| Wikipedia text | CC-BY-SA 4.0 | Attribution to Wikipedia contributors |
| gTTS audio | Synthetic | Generated audio, no attribution chain |

See `data/SOURCE_ATTRIBUTION.md` for item-level credits.

## Extending the Corpus

To add more videos:
```bash
# Option 1: Wikimedia Commons (rate-limited, authentic)
python src/fetch_wikimedia_respectful.py

# Option 2: Pexels (requires free API key)
# Sign up at https://www.pexels.com/api/ and use their API

# Option 3: Manual download
# Place MP4 files in data/videos/ and run:
python src/rebuild_metadata.py
```

To add more audio:
```bash
# Edit src/generate_audio.py with new phrases
python src/generate_audio.py
python src/rebuild_metadata.py
```

## Media Files

**Media files are NOT committed to git.** They are stored in `data/` which is
gitignored. The repository contains only:
- Sourcing scripts
- Metadata (`metadata.json`)
- Documentation

To share the full corpus, distribute the `data/` directory separately or use
a file hosting service.
