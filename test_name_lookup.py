from app import extract_customer_name, query_customer_from_db

queries = [
    'order status of sahitha',
    'what is the status of sahitha order',
    'sahithas order',
    'sahitha',
    'status sahitha'
]

for q in queries:
    name = extract_customer_name(q)
    db = query_customer_from_db(name) if name else None
    print(f"Query: {q!r} -> extracted: {name!r}, db: {db}")
