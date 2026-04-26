"""
Build unified metadata.json from all sourced media.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def main():
    all_records = []

    # Load photo metadata
    photo_meta = BASE_DIR / "metadata.json"
    if photo_meta.exists():
        with open(photo_meta, "r", encoding="utf-8") as f:
            records = json.load(f)
            all_records.extend([r for r in records if r.get("modality") == "photos"])
        print(f"[INFO] Loaded {len([r for r in all_records if r.get('modality') == 'photos'])} photo records")

    # Load text metadata
    text_meta = BASE_DIR / "metadata_text.json"
    if text_meta.exists():
        with open(text_meta, "r", encoding="utf-8") as f:
            records = json.load(f)
            all_records.extend(records)
        print(f"[INFO] Loaded {len(records)} text records")

    # Load audio metadata
    audio_meta = BASE_DIR / "metadata_audio.json"
    if audio_meta.exists():
        with open(audio_meta, "r", encoding="utf-8") as f:
            records = json.load(f)
            all_records.extend(records)
        print(f"[INFO] Loaded {len(records)} audio records")

    # Add video metadata manually for the 2 Commons videos
    video_records = []
    video_dir = BASE_DIR / "data" / "videos"
    for vf in video_dir.glob("*"):
        if vf.stat().st_size == 0:
            continue
        # Determine which video this is
        name = vf.name.lower()
        if "railway" in name or "ludhiana" in name:
            video_records.append({
                "id": "ind_vid_railway_india",
                "modality": "videos",
                "title": "Indian Railways at Ludhiana Station",
                "description": "Rajdhani Express train pulling into Ludhiana railway station, Punjab, India.",
                "topic": "Indian Railways",
                "tags": ["railway", "train", "ludhiana", "punjab", "transport"],
                "source_url": "https://commons.wikimedia.org/wiki/File:Ludhiana_Punjab_India_Railway_station_24_09_2016_Rajdani_Express_train_Pulling_into_Station_WAP-5.webm",
                "file_url": "",
                "license": "CC BY 3.0",
                "license_url": "https://creativecommons.org/licenses/by/3.0/",
                "creator": "Wikimedia Commons contributor",
                "date_created": "2016-09-24",
                "mime": "video/webm",
                "size_bytes": vf.stat().st_size,
                "filename": f"videos/{vf.name}",
                "local_path": str(vf.relative_to(BASE_DIR)),
            })
        elif "prahlad" in name or "narasimha" in name or "kathakali" in name:
            video_records.append({
                "id": "ind_vid_kathakali_performance",
                "modality": "videos",
                "title": "Kathakali Performance - Prahlad Narasimha",
                "description": "Traditional Kathakali dance drama performance from Kerala, India depicting the Prahlad Narasimha story.",
                "topic": "Kathakali dance",
                "tags": ["kathakali", "dance", "kerala", "performance", "classical"],
                "source_url": "https://commons.wikimedia.org/wiki/File:Prahlad_Narasimha.webm",
                "file_url": "",
                "license": "CC BY-SA 4.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "creator": "Wikimedia Commons contributor",
                "date_created": "",
                "mime": "video/webm",
                "size_bytes": vf.stat().st_size,
                "filename": f"videos/{vf.name}",
                "local_path": str(vf.relative_to(BASE_DIR)),
            })

    all_records.extend(video_records)
    print(f"[INFO] Added {len(video_records)} video records")

    # Deduplicate by ID
    seen = set()
    unique = []
    for r in all_records:
        rid = r.get("id", "")
        if rid and rid not in seen:
            seen.add(rid)
            unique.append(r)
        elif not rid:
            unique.append(r)

    # Sort by modality
    order = {"photos": 0, "videos": 1, "audio": 2, "text": 3}
    unique.sort(key=lambda r: order.get(r.get("modality", ""), 99))

    # Save
    master_path = BASE_DIR / "metadata.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(unique, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Unified metadata: {len(unique)} records -> {master_path}")

    # Generate attribution
    attribution_path = BASE_DIR / "data" / "SOURCE_ATTRIBUTION.md"
    lines = [
        "# Source Attribution",
        "",
        "All media in this corpus is sourced under permissive licenses.",
        "Individual attributions are listed below.",
        "",
    ]

    by_modality = {}
    for r in unique:
        mod = r.get("modality", "unknown")
        by_modality.setdefault(mod, []).append(r)

    for modality in ("photos", "videos", "audio", "text"):
        if modality not in by_modality:
            continue
        lines.append(f"## {modality.capitalize()}")
        lines.append("")
        for r in by_modality[modality]:
            title = r.get("title", "Untitled")
            creator = r.get("creator", "Unknown")
            license_name = r.get("license", "Unknown")
            source_url = r.get("source_url", "")
            filename = r.get("filename", "")
            lines.append(f"- **{title}**")
            lines.append(f"  - File: `{filename}`")
            lines.append(f"  - Creator: {creator}")
            lines.append(f"  - License: {license_name}")
            if source_url:
                lines.append(f"  - Source: {source_url}")
            lines.append("")

    with open(attribution_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[OK] Attribution report: {attribution_path}")

    # Summary
    print(f"\n{'='*60}")
    print("CORPUS SUMMARY")
    print(f"{'='*60}")
    for modality in ("photos", "videos", "audio", "text"):
        count = len(by_modality.get(modality, []))
        print(f"  {modality.capitalize():8s}: {count:3d} items")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
