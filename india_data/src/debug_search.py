import requests, time

HEADERS = {'User-Agent': 'IndiaMultimodalCorpus/1.0 (research)'}
API = 'https://commons.wikimedia.org/w/api.php'

queries = [
    'Category:India category:video',
    'Category:Delhi category:video', 
    'Category:Mumbai category:video',
    'Category:Holi category:video',
    'Category:Varanasi category:video',
]

for q in queries:
    params = {
        'action': 'query',
        'list': 'search',
        'srsearch': q,
        'srnamespace': 6,
        'srlimit': 5,
        'format': 'json',
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    data = r.json()
    docs = data.get('query', {}).get('search', [])
    print(f'Query: {q}')
    print(f'  Found: {len(docs)}')
    for d in docs[:2]:
        print(f'    - {d.get("title")}')
    time.sleep(2)
