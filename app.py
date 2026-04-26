from flask import Flask, request, send_from_directory, render_template_string
import sqlite3
import sys
import os

# Add parent directory to path for RAG imports
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# MCP imports - Used for LLM-based agent decision making and tool execution
from mcp.agent import agent_decision  # MCP agent using Llama/Ollama LLM for intelligent decision making
from mcp.executor import execute_tool  # MCP executor to run skills

# RAG imports - For FAQ-based retrieval and LLM answer generation
try:
    from Rag.simple_faq import get_faq_answer
    RAG_ENABLED = True
    print("FAQ System ENABLED")
except ImportError as e:
    RAG_ENABLED = False
    print(f"FAQ System DISABLED: {e}")
except Exception as e:
    RAG_ENABLED = False
    print(f"FAQ System ERROR: {e}")
    import traceback
    traceback.print_exc()

app = Flask(__name__)

# 🔹 MEDIA SERVING ROUTE
@app.route('/media/<path:filename>')
def serve_media(filename):
    """Serve media files from the india_data/data directory"""
    media_dir = os.path.abspath(os.path.join(os.getcwd(), "india_data"))
    return send_from_directory(media_dir, filename)

# 🔹 CHAT HISTORY
chat_history = []

# 🔹 INIT DATABASE
def init_db():
    conn = sqlite3.connect("orders.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        id INTEGER,
        name TEXT,
        status TEXT
    )
    """)

    cursor.execute("SELECT COUNT(*) FROM customers")
    count = cursor.fetchone()[0]

    if count == 0:
        cursor.execute("INSERT INTO customers VALUES (101, 'Sahitha', 'Delivered')")
        cursor.execute("INSERT INTO customers VALUES (102, 'Rahul', 'Pending')")
        cursor.execute("INSERT INTO customers VALUES (103, 'Ananya', 'Shipped')")

    conn.commit()
    conn.close()

init_db()

# 🔹 DATABASE QUERY FUNCTION
def query_customer_from_db(customer_name):
    """Query SQLite database for customer information"""
    try:
        conn = sqlite3.connect("orders.db")
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM customers WHERE LOWER(name) = LOWER(?)", (customer_name,))
        result = cursor.fetchone()
        conn.close()
        return result
    except Exception as e:
        print(f"Database error: {e}")
        return None

def extract_customer_name(query):
    """Extract customer name from query by checking database"""
    conn = sqlite3.connect("orders.db")
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM customers")
    customers = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    # Convert query to lowercase for matching
    query_lower = query.lower()
    
    # Check if any customer name appears in the query (case-insensitive)
    for customer in customers:
        if customer.lower() in query_lower:
            return customer
    
    return None

def detect_name_in_query(query):
    """Detect if a name-like word appears in the query"""
    query_lower = query.lower()
    india_keywords = ['india', 'taj', 'mahal', 'kerala', 'varanasi', 'madurai', 'holi', 'kathak', 'railway', 'cuisine', 'audio', 'video', 'photo']
    if any(k in query_lower for k in india_keywords):
        return None

    # Common keywords that are NOT names (expanded list)
    non_name_words = {
        'my', 'your', 'order', 'status', 'please', 'hello', 'hi', 'what', 
        'is', 'the', 'for', 'of', 'and', 'a', 'to', 'check', 'get', 'show',
        'tell', 'give', 'have', 'has', 'can', 'do', 'does', 'will', 'i', 'me',
        'delivery', 'tracking', 'payment', 'refund', 'return', 'shipping',
        'track', 'process', 'how', 'where', 'when', 'why', 'with', 'as', 'by',
        'from', 'on', 'in', 'at', 'that', 'this', 'be', 'an', 'it', 'help',
        'cancel', 'exchange', 'replace', 'money', 'about', 'during', 'after',
        'india', 'taj', 'mahal', 'kerala', 'varanasi', 'madurai', 'holi', 'kathak', 'railway', 'cuisine', 'audio', 'video', 'photo'
    }
    
    words = query.lower().split()
    
    # Look for words before keywords like "order", "status", "delivery"
    name_keywords = ['order', 'status', 'delivery', 'tracking', 'payment', 'refund', 'return']
    
    for i, word in enumerate(words):
        cleaned_word = word.rstrip('.,!?;:')
        
        # If this word is a name keyword, check the previous word
        if cleaned_word in name_keywords and i > 0:
            prev_word = words[i-1].rstrip('.,!?;:')
            if prev_word not in non_name_words and len(prev_word) > 1:
                return prev_word.capitalize()
    
    # Also check for capitalized words (like "Balu", "Rahul")
    for word in query.split():
        cleaned_word = word.rstrip('.,!?;:')
        if len(cleaned_word) > 1 and cleaned_word[0].isupper():
            if cleaned_word.lower() not in non_name_words:
                return cleaned_word
    
    return None

# 🔹 CUSTOMER SERVICE CLASSIFIER
def is_customer_service_question(query):
    """Detect if question is related to customer service or the India corpus"""
    keywords = [
        'order', 'shipping', 'delivery', 'payment', 'refund', 'return', 'exchange',
        'track', 'status', 'cancellation', 'discount', 'coupon', 'promo', 'billing',
        'invoice', 'receipt', 'account', 'password', 'login', 'help', 'support',
        'warranty', 'price', 'cost', 'offer', 'sale', 'deal', 'how long', 'when',
        'where is', 'how to', 'can i', 'do you', 'customer', 'order status', 'delivery time',
        'how much', 'charges', 'fee', 'tax', 'shipping fee', 'contact', 'address',
        'phone', 'email', 'replacement', 'broken', 'damaged', 'defective', 'faulty',
        'india', 'taj', 'mahal', 'kerala', 'varanasi', 'madurai', 'holi', 'kathak', 'railway', 
        'cuisine', 'audio', 'video', 'photo', 'image', 'picture', 'monument', 'temple', 'vanakkam', 'namaste'
    ]
    
    query_lower = query.lower().strip()
    
    # Check if any keyword is in the query
    if any(k in query_lower for k in keywords):
        return True
            
    # Also check if it's a name query
    if detect_name_in_query(query):
        return True
    
    return False

# 🔹 MAIN ROUTE
@app.route("/", methods=["GET", "POST"])
def home():
    global chat_history

    if request.method == "POST":
        user_input = request.form["message"]

        reply = None
        status_code = 200
        
        # 🔹 STEP 0: Customer Service Check
        if not is_customer_service_question(user_input):
            reply = "❌ Access Denied: This query is not related to customer service. I can only assist with orders, shipping, and support topics."
            status_code = 403
        
        # 🔹 STEP 1: Customer Database Query (Name-based)
        if reply is None:
            # Check if user is asking about a specific person
            detected_name = detect_name_in_query(user_input)
            
            # Also try the exact name extractor from current DB
            db_name = extract_customer_name(user_input)
            
            # Use whichever name we found
            lookup_name = db_name or detected_name
            
            if lookup_name:
                customer_data = query_customer_from_db(lookup_name)
                if customer_data:
                    customer_id, name, status = customer_data
                    reply = f"{name}'s order status is: {status}"
                # 🔹 REMOVED: Immediate "User not found" return. 
                # Instead, if it's not in the DB, we continue to check if it's an India Knowledge question.
        
        # 🔹 STEP 2: FAQ Retrieval via RAG (General queries)
        if reply is None and RAG_ENABLED:
            try:
                # Retrieve FAQ answer directly (includes Mistral generation)
                faq_answer = get_faq_answer(user_input, top_k=3)
                
                if faq_answer:
                    reply = faq_answer
            except Exception as e:
                print(f"FAQ error: {e}")
                reply = None
        
        # 🔹 STEP 3: MCP Agent Fallback (Complex customer-service questions)
        if reply is None:
            decision = agent_decision(user_input)
            
            if "response" in decision:
                reply = decision["response"]
            elif "tool" in decision:
                reply = execute_tool(decision["tool"], decision["args"])
            else:
                reply = "I'm a customer service assistant. I can only help with checking customer order statuses or answering support questions."

        # 💬 Save chat
        chat_history.append(("user", user_input))
        chat_history.append(("bot", reply))

        if status_code == 403:
             # If it's a 403, we still want to show the message in the UI, 
             # but we'll return it with the correct status code if it's an API.
             # In this Flask app, we'll just continue to render the template.
             pass

    # 🔹 Build chat UI
    chat_html = ""
    for sender, message in chat_history:
        # Convert newlines to HTML line breaks and format markdown-style text
        formatted_message = message.replace('\n', '<br>')
        formatted_message = formatted_message.replace('**', '<strong>').replace('• ', '&nbsp;&nbsp;• ')
        
        # 🔹 Multimodal Rendering Logic
        # Detect media file links like (File: /media/photos/...)
        import re
        
        # Images
        formatted_message = re.sub(
            r'\(File: (/media/data/photos/[^)]+)\)', 
            r'<br><img src="\1" style="width:100%; border-radius:8px; margin-top:8px; box-shadow:0 4px 12px rgba(0,0,0,0.3);">', 
            formatted_message
        )
        
        # Audio
        formatted_message = re.sub(
            r'\(File: (/media/data/audio/[^)]+)\)', 
            r'<br><audio controls style="width:100%; margin-top:8px;"><source src="\1" type="audio/mpeg">Your browser does not support the audio element.</audio>', 
            formatted_message
        )
        
        # Video
        formatted_message = re.sub(
            r'\(File: (/media/data/videos/[^)]+)\)', 
            r'<br><video controls style="width:100%; border-radius:8px; margin-top:8px;"><source src="\1" type="video/webm">Your browser does not support the video tag.</video>', 
            formatted_message
        )
        
        if sender == "user":
            chat_html += f'<div class="message user"><div class="bubble">{formatted_message}</div></div>'
        else:
            chat_html += f'<div class="message bot"><div class="bubble">{formatted_message}</div></div>'

    return f"""
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
:root {{
    --bg-1: #071126;
    --bg-2: #0f172a;
    --card: #071226;
    --muted: #9ca3af;
    --accent: #6366f1;
    --accent-2: #06b6d4;
}}
/* Light theme variables applied when <body class="light"> */
body.light {{
    --bg-1: #f3f4f6;
    --bg-2: #ffffff;
    --card: #ffffff;
    --muted: #6b7280;
    --accent: #4f46e5;
    --accent-2: #06b6d4;
    color: #0b1220;
}}
* {{box-sizing: border-box;}}
body {{
    margin: 0;
    font-family: Inter,system-ui,Segoe UI,Arial;
    background: linear-gradient(135deg,var(--bg-1),var(--bg-2));
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100vh;
    color: #e6eef8;
}}
.chat-shell {{
    width: 480px;
    max-width: 96%;
    max-height: 90vh;
    height: auto;
    min-height: 520px;
    background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
    border-radius: 12px;
    box-shadow: 0 12px 40px rgba(2,6,23,0.6);
    display: flex;
    flex-direction: column;
    overflow: hidden;
}}
.header {{
    display: flex;
    gap: 12px;
    align-items: center;
    padding: 16px;
    border-bottom: 1px solid rgba(255,255,255,0.03);
}}
.logo {{
    width: 46px;
    height: 46px;
    border-radius: 10px;
    background: linear-gradient(135deg,var(--accent),var(--accent-2));
    display:flex;align-items:center;justify-content:center;font-weight:700;color:white;font-size:16px;
}}
.header .title {{font-size:16px;font-weight:700;}}
.header .subtitle {{font-size:12px;color:var(--muted);}}
.chat-box {{
    padding: 18px;
    flex: 1 1 auto;
    min-height: 0; /* allow the box to shrink and scroll correctly */
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
    background: transparent;
}}
.message {{
    display: flex;
    align-items: flex-end;
    gap: 10px;
    max-width: 82%;
}}
.message.bot {{
    margin-right: auto;
}}
.message.user {{
    margin-left: auto;
    flex-direction: row-reverse;
}}
.avatar {{
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: rgba(255,255,255,0.03);
    display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:14px;
}}
.bubble {{
    padding: 10px 14px;
    border-radius: 14px;
    background: rgba(255,255,255,0.03);
    color: #e6eef8;
    white-space: pre-wrap;
    word-break: break-word;
    box-shadow: 0 6px 18px rgba(2,6,23,0.45);
}}
.message.user .bubble {{
    background: linear-gradient(90deg,#06b6d4,#10b981);
    color: #04202a;
}}
.message.bot .bubble {{
    background: linear-gradient(90deg,#0b1220,var(--accent));
    color: #fff;
}}
.input-area {{
    padding: 14px;
    border-top: 1px solid rgba(255,255,255,0.03);
    display: flex;
    gap: 10px;
    align-items: center;
}}
.input-area input[type="text"] {{
    flex: 1;
    padding: 12px 14px;
    border-radius: 10px;
    border: none;
    background: rgba(255,255,255,0.02);
    color: #e6eef8;
    outline: none;
}}
.input-area button {{
    padding: 10px 14px;
    border-radius: 10px;
    border: none;
    background: var(--accent);
    color: white;
    font-weight: 600;
    cursor: pointer;
}}
@media (max-width:480px) {{
    .chat-shell {{height: 85vh;}}
}}
</style>
</head>

<body>
<div class="chat-shell">
    <div class="header">
        <div class="logo">AI</div>
        <div style="flex:1;">
            <div class="title"> Customer Assistant</div>
            <div class="subtitle">Quickly check order statuses — private & local</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
            <button id="themeToggle" title="Toggle theme" style="padding:8px 10px;border-radius:8px;border:none;cursor:pointer;background:rgba(255,255,255,0.03);color:var(--muted);">🌙</button>
        </div>
    </div>

    <div class="chat-box">
        {chat_html}
    </div>

    <form method="POST" class="input-area">
        <input name="message" placeholder="Type a message (e.g. 'Rahul')" type="text" required />
        <button type="submit">Send</button>
    </form>
</div>

<script>
    // Auto-scroll chat to bottom on load
    window.addEventListener('load', function() {{
        const box = document.querySelector('.chat-box');
        if (box) {{ box.scrollTop = box.scrollHeight; }}
    }});

    // Allow Enter to submit when focused in input
    const input = document.querySelector('input[name="message"]');
    if (input) {{
        input.addEventListener('keydown', function(e) {{ if (e.key === 'Enter') {{ e.preventDefault(); this.form.submit(); }} }});
    }}

    // Theme toggle: persist choice in localStorage
    const themeToggle = document.getElementById('themeToggle');
    function applyTheme(isLight) {{
        if (isLight) {{
            document.body.classList.add('light');
            themeToggle.textContent = '🌞';
        }} else {{
            document.body.classList.remove('light');
            themeToggle.textContent = '🌙';
        }}
    }}

    // initialize from localStorage
    const stored = localStorage.getItem('mcp_theme');
    applyTheme(stored === 'light');

    if (themeToggle) {{
        themeToggle.addEventListener('click', function() {{
            const isLight = document.body.classList.toggle('light');
            localStorage.setItem('mcp_theme', isLight ? 'light' : 'dark');
            applyTheme(isLight);
        }});
    }}
</script>

</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=False)