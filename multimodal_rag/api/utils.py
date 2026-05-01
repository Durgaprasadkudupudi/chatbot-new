import re
import json
logging = __import__('logging')
from pathlib import Path

logger = logging.getLogger(__name__)

# Lightweight intent detection using keywords
CS_KEYWORDS = {
    'order', 'refund', 'billing', 'account', 'password', 'shipping', 'status',
    'booking', 'invoice', 'subscription', 'cancel', 'track', 'payment', 'support',
    'complaint', 'customer', 'order_id', 'order number'
}


def is_customer_service_intent(query: str) -> bool:
    if not query:
        return False
    q = query.lower()
    for kw in CS_KEYWORDS:
        if kw in q:
            return True
    return False


EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
ORDER_RE = re.compile(r"\b(?:order\s*#?:?\s*)?(ord|order)?\s*([0-9]{4,})\b", re.I)


def extract_identifier_from_text(text: str):
    """Try to extract email or numeric order id from text."""
    if not text:
        return None
    m = EMAIL_RE.search(text)
    if m:
        return {'email': m.group(0)}
    m2 = ORDER_RE.search(text)
    if m2:
        # prefer the numeric group if present
        for g in m2.groups()[::-1]:
            if g and any(ch.isdigit() for ch in g):
                return {'order_id': re.sub(r"\D", "", g)}
    # fallback: look for standalone 6-12 digit identifiers
    m3 = re.search(r"\b(\d{6,12})\b", text)
    if m3:
        return {'id': m3.group(1)}
    return None


def _find_metadata_path():
    repo_dir = Path(__file__).resolve().parent.parent
    workspace_root = repo_dir.parent
    candidates = [
        workspace_root / "india_data" / "metadata.json",
        workspace_root / "data" / "metadata.json",
        repo_dir / "data" / "metadata.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def user_exists(identifier: dict) -> bool:
    """Check local metadata for a matching identifier (email, order_id, id)."""
    if not identifier:
        return False
    md_path = _find_metadata_path()
    if not md_path:
        logger.info("No metadata.json found for user existence check")
        return False

    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            records = json.load(f)
    except Exception as e:
        logger.error(f"Error loading metadata for user_exists: {e}")
        return False

    key, val = next(iter(identifier.items()))
    val_str = str(val).lower()
    for rec in records:
        try:
            # check common fields
            for fld in ('id', 'order_id', 'email', 'filename', 'source_url', 'local_path', 'title', 'topic'):
                if fld in rec and rec.get(fld) and val_str in str(rec.get(fld)).lower():
                    return True
            # also search tags and tags-like lists
            if 'tags' in rec and isinstance(rec['tags'], list):
                if any(val_str in str(t).lower() for t in rec['tags']):
                    return True
        except Exception:
            continue

    return False


def user_requested_media(query: str) -> bool:
    if not query:
        return False
    q = query.lower()
    media_kw = ('image', 'photo', 'picture', 'video', 'audio', 'text', 'document')
    return any(k in q for k in media_kw)


def is_faq_intent(query: str) -> bool:
    """Heuristic to detect FAQ-like queries (general informational questions)."""
    if not query:
        return False
    q = query.lower()
    # common question words often indicate FAQ intent
    if any(q.startswith(w + ' ') or (' ' + w + ' ') in q for w in ('how', 'what', 'where', 'why', 'when', 'who')):
        return True
    if 'faq' in q or 'frequently asked' in q:
        return True
    # short patterns
    if q.strip().endswith('?'):
        return True
    return False
