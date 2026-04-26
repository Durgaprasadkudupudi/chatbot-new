"""
Generate audio clips using Google Text-to-Speech (gTTS).

Creates audio in multiple Indian languages covering greetings,
descriptions, poetry, and cultural phrases. These are synthetic
but representative of India's linguistic diversity.
"""

import json
import time
from pathlib import Path

from gtts import gTTS

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = BASE_DIR / "data" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_CLIPS = [
    {
        "id": "ind_aud_hindi_greetings",
        "text": "Namaste. Bharat ek vividh sanskritiyon ka desh hai. Yahan alag alag bhashayein, riti rivaj aur tyohar manaye jaate hain.",
        "lang": "hi",
        "title": "Hindi Greetings and Description",
        "topic": "Hindi language and culture",
        "tags": ["hindi", "greeting", "culture", "description"],
    },
    {
        "id": "ind_aud_tamil_greetings",
        "text": "Vanakkam. Indiya vil inniya payanigalai patri sollavendum. Tamil nattu samuthayam mikavum pazhamaiyaanadhu.",
        "lang": "ta",
        "title": "Tamil Greetings and Heritage",
        "topic": "Tamil language and heritage",
        "tags": ["tamil", "greeting", "heritage", "culture"],
    },
    {
        "id": "ind_aud_sanskrit_shloka",
        "text": "Lokah samastah sukhino bhavantu. Sarve bhavantu sukhinah, sarve santu niramayah.",
        "lang": "sa",
        "title": "Sanskrit Shloka for Peace",
        "topic": "Sanskrit spiritual text",
        "tags": ["sanskrit", "shloka", "spiritual", "peace"],
    },
    {
        "id": "ind_aud_bengali_greetings",
        "text": "Nomoshkar. Bharat borsho ek shobuj o shonali desh. Bangla bhasha o sahityo onek shunama achhe.",
        "lang": "bn",
        "title": "Bengali Greetings and Literature",
        "topic": "Bengali language and literature",
        "tags": ["bengali", "greeting", "literature", "culture"],
    },
    {
        "id": "ind_aud_english_description",
        "text": "India is a land of incredible diversity. From the snow-capped Himalayas to the tropical backwaters of Kerala, every region offers unique traditions, cuisines, and artistic expressions that have evolved over thousands of years.",
        "lang": "en",
        "title": "English Description of India",
        "topic": "India overview in English",
        "tags": ["english", "description", "overview", "diversity"],
    },
    {
        "id": "ind_aud_marathi_greetings",
        "text": "Namaskar. Maharashtra che saanskrutik varas aani mumbai che jagiikikaran, donhi bhartiya itihasat aghadi aheth.",
        "lang": "mr",
        "title": "Marathi Greetings and Maharashtra",
        "topic": "Marathi language and Maharashtra",
        "tags": ["marathi", "greeting", "maharashtra", "culture"],
    },
    {
        "id": "ind_aud_gujarati_greetings",
        "text": "Namaste. Gujarat no itihas ane sanskriti ghano juno ane samrudh che. Garba ane dandiya a rityo vishvabhar prasiddh che.",
        "lang": "gu",
        "title": "Gujarati Greetings and Garba",
        "topic": "Gujarati language and dance",
        "tags": ["gujarati", "greeting", "garba", "dance"],
    },
    {
        "id": "ind_aud_telugu_greetings",
        "text": "Namaskaram. Bharata desam sanskriti ki nidhi. Telugu bhasha ki charitra chala peddadi. Andhra Pradesh loni templu prapancha prasiddhavi.",
        "lang": "te",
        "title": "Telugu Greetings and Temples",
        "topic": "Telugu language and temples",
        "tags": ["telugu", "greeting", "temples", "culture"],
    },
    {
        "id": "ind_aud_malayalam_greetings",
        "text": "Namaskaram. Keralathinte saundaryam prasiddham aanu. Kathakali, mohiniyattam ennivaye keralathinte kalarupangal.",
        "lang": "ml",
        "title": "Malayalam Greetings and Kerala Arts",
        "topic": "Malayalam language and Kerala arts",
        "tags": ["malayalam", "greeting", "kathakali", "arts"],
    },
    {
        "id": "ind_aud_kannada_greetings",
        "text": "Namaskara. Karnataka rajyada itihasa mattu sanskriti tumba doddadhu. Hampi, mysore dussehra ellavu prasiddha.",
        "lang": "kn",
        "title": "Kannada Greetings and Karnataka",
        "topic": "Kannada language and Karnataka",
        "tags": ["kannada", "greeting", "karnataka", "culture"],
    },
    {
        "id": "ind_aud_punjabi_greetings",
        "text": "Sat sri akal. Punjab di sabhyata te parampara bari hi rangili hai. Bhangra te gidda sari duniya vich mashoor han.",
        "lang": "pa",
        "title": "Punjabi Greetings and Bhangra",
        "topic": "Punjabi language and dance",
        "tags": ["punjabi", "greeting", "bhangra", "dance"],
    },
    {
        "id": "ind_aud_urdu_poetry",
        "text": "Sarfaroshi ki tamanna ab hamare dil mein hai. Dekhna hai zor kitna bazu-e-qatil mein hai.",
        "lang": "ur",
        "title": "Urdu Poetry by Bismil",
        "topic": "Urdu revolutionary poetry",
        "tags": ["urdu", "poetry", "revolutionary", "culture"],
    },
]


def generate_audio(clip: dict) -> dict:
    """Generate an MP3 file using gTTS."""
    filename = f"{clip['id']}.mp3"
    dest_path = AUDIO_DIR / filename

    print(f"  [GENERATE] {filename} ({clip['lang']})")
    try:
        tts = gTTS(text=clip["text"], lang=clip["lang"], slow=False)
        tts.save(str(dest_path))
        size_bytes = dest_path.stat().st_size
        print(f"  [OK] Saved ({size_bytes:,} bytes)")
        return {
            "id": clip["id"],
            "modality": "audio",
            "title": clip["title"],
            "description": clip["text"][:200],
            "topic": clip["topic"],
            "tags": clip["tags"],
            "source_url": "https://translate.google.com/",
            "file_url": "",
            "license": "Synthetic (gTTS)",
            "license_url": "",
            "creator": "Google Text-to-Speech",
            "date_created": time.strftime("%Y-%m-%d"),
            "mime": "audio/mpeg",
            "size_bytes": size_bytes,
            "filename": f"audio/{filename}",
            "local_path": str(dest_path.relative_to(BASE_DIR)),
            "language": clip["lang"],
        }
    except Exception as e:
        print(f"  [ERROR] {e}")
        return None


def main():
    print(f"\n{'='*60}")
    print("Generating AUDIO clips with gTTS")
    print(f"{'='*60}")

    metadata = []
    for clip in AUDIO_CLIPS:
        meta = generate_audio(clip)
        if meta:
            metadata.append(meta)
        time.sleep(1)

    # Save metadata
    metadata_path = BASE_DIR / "metadata_audio.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"TOTAL AUDIO: {len(metadata)} clips generated")
    print(f"Metadata saved to: {metadata_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
