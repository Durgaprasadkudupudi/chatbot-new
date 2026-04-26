import json

with open('metadata.json', encoding='utf-8') as f:
    data = json.load(f)

for mod in ['photos', 'videos', 'audio', 'text']:
    items = [d for d in data if d.get('modality') == mod]
    print(f'{mod.upper()}: {len(items)}')
    for item in items[:3]:
        print(f'  - {item["title"]}')
    if len(items) > 3:
        print(f'  ... and {len(items)-3} more')
    print()

print(f'TOTAL: {len(data)} items')
