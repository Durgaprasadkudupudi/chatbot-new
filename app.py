from flask import Flask, request, send_from_directory
import sqlite3
import sys
import os

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from mcp.agent import agent_decision

app = Flask(__name__)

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
    if cursor.fetchone()[0] == 0:
        cursor.execute("INSERT INTO customers VALUES (101, 'Sahitha', 'Delivered')")
        cursor.execute("INSERT INTO customers VALUES (102, 'Rahul', 'Pending')")
        cursor.execute("INSERT INTO customers VALUES (103, 'Ananya', 'Shipped')")
    conn.commit()
    conn.close()

init_db()

def query_customer_from_db(customer_name):
    try:
        conn = sqlite3.connect("orders.db")
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM customers WHERE LOWER(name) = LOWER(?)", (customer_name,))
        result = cursor.fetchone()
        conn.close()
        return result
    except:
        return None

def format_wiki_results(results, expanded, source):
    """
    Formats the vector store retrieval results into a string with HTML
    to visibly demonstrate the semantic retrieval and chunking.
    """
    html = ""
    if expanded:
        html += "<div style='color: #10b981; font-weight: bold; margin-bottom: 10px;'>🚀 Cold Start: Wikipedia topic was dynamically fetched and ingested!</div>"
    
    source_label = "Local India Corpus" if source == "local" else "Wikipedia Database"
    html += f"<div style='margin-bottom: 10px; font-weight: bold;'>📚 Retrieved Vector Store Chunks ({source_label}):</div>"
    
    for i, res in enumerate(results):
        score = res.get("score", 0)
        meta = res.get("metadata", {})
        chunk_text = res.get("chunk", "")
        
        media_type = meta.get("type", "text")
        
        html += f"<div style='background: rgba(255,255,255,0.05); padding: 10px; border-radius: 8px; margin-bottom: 10px; border-left: 4px solid var(--accent);'>"
        html += f"<div style='font-size: 0.85em; color: var(--accent-2); margin-bottom: 4px;'>"
        html += f"<b>Source:</b> {meta.get('title', 'Unknown')} > {meta.get('section', 'Unknown')} | "
        html += f"<b>Similarity Score:</b> {score:.4f}"
        html += f"</div>"
        
        media_url = meta.get("url", "")
        
        if media_type in ["image", "photos"]:
            html += f"<img src='{media_url}' style='max-width: 100%; border-radius: 4px; margin-top: 8px;' alt='Image'/>"
            if chunk_text:
                html += f"<div style='font-size: 0.85em; margin-top: 5px; color: var(--muted);'>{chunk_text}</div>"
        elif media_type == "audio":
            html += f"<audio controls style='width:100%; margin-top:8px;'><source src='{media_url}' type='audio/mpeg'></audio>"
            if chunk_text:
                html += f"<div style='font-size: 0.85em; margin-top: 5px; color: var(--muted);'>{chunk_text}</div>"
        elif media_type == "videos":
            html += f"<video controls style='width:100%; border-radius:4px; margin-top:8px;'><source src='{media_url}' type='video/webm'></video>"
            if chunk_text:
                html += f"<div style='font-size: 0.85em; margin-top: 5px; color: var(--muted);'>{chunk_text}</div>"
        else:
            html += f"<div style='font-size: 0.95em;'>{chunk_text}</div>"
            
        html += "</div>"
        
    return html

def format_media_result(result, media_type):
    """Formats a single media result into HTML."""
    html = f"<div style='background: rgba(255,255,255,0.05); padding: 10px; border-radius: 8px; margin-bottom: 10px; border-left: 4px solid var(--accent);'>"
    html += f"<div style='font-size: 0.85em; color: var(--accent-2); margin-bottom: 4px;'>"
    html += f"<b>Title:</b> {result.get('title', 'Unknown')} | "
    html += f"<b>Confidence:</b> {result.get('score', 0):.4f}"
    html += f"</div>"
    
    media_url = result.get("url", "")
    desc = result.get("description", "")
    
    if media_type == "image":
        html += f"<img src='{media_url}' style='max-width: 100%; border-radius: 4px; margin-top: 8px;' alt='Image'/>"
    elif media_type == "audio":
        html += f"<audio controls style='width:100%; margin-top:8px;'><source src='{media_url}' type='audio/mpeg'></audio>"
    elif media_type == "video":
        html += f"<video controls style='width:100%; border-radius:4px; margin-top:8px;'><source src='{media_url}' type='video/webm'></video>"
        
    if desc:
        html += f"<div style='font-size: 0.85em; margin-top: 5px; color: var(--muted);'>{desc}</div>"
        
    html += "</div>"
    return html

@app.route('/media/<path:filename>')
def serve_media(filename):
    """Serve media files from known data locations for the Flask UI."""
    # Candidate directories (repo-root data, india_data/data, multimodal_rag/data)
    base_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(base_dir, 'data'),
        os.path.join(base_dir, 'india_data', 'data'),
        os.path.join(base_dir, 'india_data'),
        os.path.join(base_dir, 'multimodal_rag', 'data'),
    ]

    safe_filename = filename.replace('\\', '/').lstrip('./')
    if safe_filename.startswith('data/'):
        safe_filename = safe_filename[len('data/'):]

    for base in candidates:
        full = os.path.join(base, safe_filename)
        try:
            if os.path.exists(full) and os.path.isfile(full):
                rel_dir = os.path.dirname(full)
                fname = os.path.basename(full)
                return send_from_directory(rel_dir, fname)
        except Exception:
            continue

    return ('Not found', 404)

@app.route("/", methods=["GET", "POST"])
def home():
    global chat_history

    if request.method == "POST":
        user_input = request.form["message"]
        reply = None
        
        # Let the agent decide (Order DB vs Dynamic Wikipedia RAG)
        decision = agent_decision(user_input)
        
        if "response" in decision:
            reply = decision["response"]
        elif "tool" in decision:
            if decision["tool"] == "get_status":
                customer_name = decision["args"]["name"]
                customer_data = query_customer_from_db(customer_name)
                if customer_data:
                    reply = f"{customer_data[1]}'s order status is: {customer_data[2]}"
                else:
                    reply = f"Customer '{customer_name}' not found."
            elif decision["tool"] == "render_wiki_results":
                results = decision["args"]["results"]
                expanded = decision["args"]["expanded"]
                source = decision["args"].get("source", "wikipedia")
                reply = format_wiki_results(results, expanded, source)
            elif decision["tool"] == "render_media":
                media_type = decision["args"]["media_type"]
                result = decision["args"]["result"]
                reply = format_media_result(result, media_type)
            else:
                reply = "Unknown action."

        # Save chat
        chat_history.append(("user", user_input))
        chat_history.append(("bot", reply))

    # Build chat UI
    chat_html = ""
    for sender, message in chat_history:
        if sender == "user":
            formatted_message = message.replace('\n', '<br>')
            chat_html += f'<div class="message user"><div class="bubble">{formatted_message}</div></div>'
        else:
            # message already contains HTML for the bot if it's a wiki result
            chat_html += f'<div class="message bot"><div class="bubble">{message}</div></div>'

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
    width: 600px; /* Widened slightly to fit RAG chunks nicely */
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
    min-height: 0;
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
    max-width: 90%; /* Increased max-width */
}}
.message.bot {{
    margin-right: auto;
}}
.message.user {{
    margin-left: auto;
    flex-direction: row-reverse;
}}
.bubble {{
    padding: 10px 14px;
    border-radius: 14px;
    background: rgba(255,255,255,0.03);
    color: #e6eef8;
    white-space: normal; /* Changed from pre-wrap to support HTML correctly */
    word-break: break-word;
    box-shadow: 0 6px 18px rgba(2,6,23,0.45);
}}
.message.user .bubble {{
    background: linear-gradient(90deg,#06b6d4,#10b981);
    color: #04202a;
    white-space: pre-wrap; /* keep pre-wrap for user input */
}}
.message.bot .bubble {{
    background: linear-gradient(90deg,#0b1220,var(--accent));
    color: #fff;
    width: 100%;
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
        <div class="logo">RAG</div>
        <div style="flex:1;">
            <div class="title"> Dynamic Wikipedia Agent</div>
            <div class="subtitle">Semantic Vector Retrieval + Cold Start Expansion</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
            <button id="themeToggle" title="Toggle theme" style="padding:8px 10px;border-radius:8px;border:none;cursor:pointer;background:rgba(255,255,255,0.03);color:var(--muted);">🌙</button>
        </div>
    </div>
    <div class="chat-box">
        {chat_html}
    </div>
    <form method="POST" class="input-area">
        <input name="message" placeholder="Ask about any Wikipedia topic..." type="text" required />
        <button type="submit">Send</button>
    </form>
</div>
<script>
    window.addEventListener('load', function() {{
        const box = document.querySelector('.chat-box');
        if (box) {{ box.scrollTop = box.scrollHeight; }}
    }});
    const input = document.querySelector('input[name="message"]');
    if (input) {{
        input.addEventListener('keydown', function(e) {{ if (e.key === 'Enter') {{ e.preventDefault(); this.form.submit(); }} }});
    }}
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