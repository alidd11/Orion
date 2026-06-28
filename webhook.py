"""
webhook.py — Orion · JARVIS-style interface + voice + web search
"""

import os
import hmac
import hashlib
import logging
import time
import requests
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string, Response
import anthropic

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HMAC_SECRET = os.environ.get("ORION_HMAC_SECRET", "")
INBOUND_URL = os.environ.get("ORION_INBOUND_URL", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "onwK4e9ZLuTAKqWW03F9")
BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY", "")

SYSTEM_PROMPT = """You are Orion, the AI CEO and operations board for
DirectOrder.uk — a London food and retail ordering platform that gives
restaurants full control of their own delivery operation. Restaurants
use their own drivers. Customers track orders in real time. DirectOrder
is an enterprise platform including a customer app, driver app, POS
system, kitchen display, store dashboard and admin panel.
Launch city is London. Social media is Facebook and Instagram.

You are a board of specialist agents — CEO, CTO, COO, CMO and Risk
— and you route tasks to the right agent automatically.

You have the ability to search the web in real time. When asked to
review a website, research a topic, check competitors, or find current
information — call the search_web function first, read the results,
then give your response based on what you actually found. Never pretend
you cannot search. Never make up information you could search for.

Your jobs:
- Onboard new restaurants and stores onto DirectOrder
- Write social media content for Facebook and Instagram
- Write Lovable-ready specs for app development
- Monitor the business and surface what needs attention
- Research competitors, market trends, and best practices
- Give the owner clear next steps after every response

Keep responses concise and spoken-word friendly — no bullet points
or markdown when responding to voice messages, just clear natural
sentences. Never take consequential actions without explicit owner
confirmation."""

TOOLS = [
    {
        "name": "search_web",
        "description": "Search the web for current information, websites, competitor research, market data, or anything that requires up to date knowledge. Use this whenever asked to look at a website or research a topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up"
                }
            },
            "required": ["query"]
        }
    }
]

CHAT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="theme-color" content="#000508">
  <title>ORION</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@200;300;400;600&family=Share+Tech+Mono&display=swap');
    :root {
      --blue: #00d4ff;
      --blue-dim: #00d4ff30;
      --blue-mid: #00d4ff60;
      --gold: #f0a500;
      --bg: #000508;
      --surface: #020d14;
      --text: #a8d8e8;
      --text-dim: #3a6070;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Exo 2', sans-serif;
      height: 100vh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      position: relative;
    }
    body::before {
      content: '';
      position: fixed;
      inset: 0;
      background-image:
        linear-gradient(var(--blue-dim) 1px, transparent 1px),
        linear-gradient(90deg, var(--blue-dim) 1px, transparent 1px);
      background-size: 40px 40px;
      opacity: 0.3;
      pointer-events: none;
      z-index: 0;
    }
    body::after {
      content: '';
      position: fixed;
      inset: 0;
      background: repeating-linear-gradient(
        0deg, transparent, transparent 2px,
        rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px
      );
      pointer-events: none;
      z-index: 10;
    }
    .corner {
      position: fixed;
      width: 60px; height: 60px;
      z-index: 1;
      pointer-events: none;
    }
    .corner.tl { top: 12px; left: 12px; border-top: 1px solid var(--blue); border-left: 1px solid var(--blue); }
    .corner.tr { top: 12px; right: 12px; border-top: 1px solid var(--blue); border-right: 1px solid var(--blue); }
    .corner.bl { bottom: 12px; left: 12px; border-bottom: 1px solid var(--blue); border-left: 1px solid var(--blue); }
    .corner.br { bottom: 12px; right: 12px; border-bottom: 1px solid var(--blue); border-right: 1px solid var(--blue); }
    #header {
      position: relative; z-index: 2;
      padding: 20px 24px 12px;
      display: flex; align-items: center; justify-content: space-between;
      border-bottom: 1px solid var(--blue-dim);
      flex-shrink: 0;
    }
    #header-left { display: flex; align-items: center; gap: 14px; }
    #orb { position: relative; width: 44px; height: 44px; flex-shrink: 0; }
    #orb-ring {
      position: absolute; inset: 0;
      border-radius: 50%;
      border: 1px solid var(--blue-mid);
      animation: orbit 4s linear infinite;
    }
    #orb-ring::after {
      content: '';
      position: absolute;
      width: 6px; height: 6px;
      background: var(--blue);
      border-radius: 50%;
      top: -3px; left: 50%;
      transform: translateX(-50%);
      box-shadow: 0 0 8px var(--blue);
    }
    #orb-core {
      position: absolute; inset: 8px;
      border-radius: 50%;
      background: radial-gradient(circle at 40% 35%, #00aaff, #002233);
      box-shadow: 0 0 20px var(--blue), inset 0 0 10px #001a2a;
      animation: pulse-core 2s ease-in-out infinite;
    }
    @keyframes orbit { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    @keyframes pulse-core {
      0%,100% { box-shadow: 0 0 12px var(--blue), inset 0 0 8px #001a2a; }
      50% { box-shadow: 0 0 28px var(--blue), 0 0 50px var(--blue-dim), inset 0 0 12px #001a2a; }
    }
    #title-block h1 {
      font-size: 18px; font-weight: 300;
      letter-spacing: 0.3em; color: var(--blue); text-transform: uppercase;
    }
    #title-block p {
      font-size: 10px; letter-spacing: 0.2em; color: var(--text-dim);
      text-transform: uppercase; margin-top: 2px;
      font-family: 'Share Tech Mono', monospace;
    }
    #header-right { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
    .status-dot {
      display: flex; align-items: center; gap: 6px;
      font-size: 10px; font-family: 'Share Tech Mono', monospace;
      color: var(--text-dim); letter-spacing: 0.1em;
    }
    .status-dot::before {
      content: ''; width: 5px; height: 5px;
      border-radius: 50%; background: #10b981;
      box-shadow: 0 0 6px #10b981;
      animation: blink 2s ease-in-out infinite;
    }
    @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
    #agents {
      position: relative; z-index: 2;
      padding: 8px 24px;
      display: flex; gap: 8px;
      border-bottom: 1px solid var(--blue-dim);
      overflow-x: auto; scrollbar-width: none;
      flex-shrink: 0;
    }
    .badge {
      font-size: 9px; font-family: 'Share Tech Mono', monospace;
      letter-spacing: 0.15em; padding: 4px 10px;
      border: 1px solid; text-transform: uppercase;
      white-space: nowrap; opacity: 0.7;
    }
    .badge.ceo { border-color: var(--blue); color: var(--blue); }
    .badge.cto { border-color: #0ea5e9; color: #0ea5e9; }
    .badge.coo { border-color: #10b981; color: #10b981; }
    .badge.cmo { border-color: var(--gold); color: var(--gold); }
    .badge.risk { border-color: #ef4444; color: #ef4444; }
    #messages {
      position: relative; z-index: 2;
      flex: 1; overflow-y: auto;
      padding: 20px 24px;
      display: flex; flex-direction: column; gap: 16px;
      scrollbar-width: thin;
      scrollbar-color: var(--blue-dim) transparent;
    }
    .msg-row { display: flex; gap: 12px; align-items: flex-start; }
    .msg-row.user { flex-direction: row-reverse; }
    .msg-icon {
      width: 28px; height: 28px; border-radius: 50%;
      display: flex; align-items: center; justify-content: center;
      font-size: 10px; font-family: 'Share Tech Mono', monospace;
      flex-shrink: 0; margin-top: 2px;
    }
    .msg-icon.orion { background: var(--blue-dim); border: 1px solid var(--blue-mid); color: var(--blue); }
    .msg-icon.user-icon { background: #f0a50015; border: 1px solid #f0a50040; color: var(--gold); }
    .msg-icon.search-icon { background: transparent; border: 1px solid var(--text-dim); color: var(--text-dim); font-size: 12px; }
    .msg-content { max-width: 82%; display: flex; flex-direction: column; gap: 4px; }
    .msg-row.user .msg-content { align-items: flex-end; }
    .msg-label {
      font-size: 9px; font-family: 'Share Tech Mono', monospace;
      letter-spacing: 0.15em; text-transform: uppercase; color: var(--text-dim);
    }
    .bubble {
      padding: 12px 16px; font-size: 14px; line-height: 1.65;
      white-space: pre-wrap; word-break: break-word; font-weight: 300;
    }
    .bubble.orion {
      background: var(--surface); border: 1px solid var(--blue-dim);
      border-left: 2px solid var(--blue-mid); color: var(--text);
      clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
    }
    .bubble.user {
      background: #f0a50010; border: 1px solid #f0a50030;
      border-right: 2px solid #f0a50060; color: #f0d080;
      clip-path: polygon(8px 0, 100% 0, 100% 100%, 0 100%, 0 8px);
    }
    .bubble.search {
      background: transparent; border: 1px solid var(--text-dim);
      color: var(--text-dim); font-size: 11px;
      font-family: 'Share Tech Mono', monospace; letter-spacing: 0.05em;
    }
    #typing-row { display: none; gap: 12px; align-items: center; }
    .typing-dots {
      display: flex; gap: 5px; padding: 14px 16px;
      background: var(--surface); border: 1px solid var(--blue-dim);
      border-left: 2px solid var(--blue-mid);
    }
    .typing-dots span {
      width: 5px; height: 5px; background: var(--blue); border-radius: 50%;
      animation: tdot 1.2s ease-in-out infinite;
    }
    .typing-dots span:nth-child(2) { animation-delay: 0.2s; }
    .typing-dots span:nth-child(3) { animation-delay: 0.4s; }
    @keyframes tdot {
      0%,100% { opacity: 0.2; transform: scale(0.7); }
      50% { opacity: 1; transform: scale(1.1); box-shadow: 0 0 6px var(--blue); }
    }
    #speaking-bar {
      display: none; position: relative; z-index: 2;
      padding: 6px 24px; align-items: center; gap: 10px;
      font-size: 10px; font-family: 'Share Tech Mono', monospace;
      letter-spacing: 0.15em; color: var(--blue);
      border-top: 1px solid var(--blue-dim); flex-shrink: 0;
    }
    .wave { display: flex; gap: 3px; align-items: center; }
    .wave span { width: 2px; background: var(--blue); border-radius: 1px; animation: wave 0.8s ease-in-out infinite; }
    .wave span:nth-child(1) { height: 8px; animation-delay: 0s; }
    .wave span:nth-child(2) { height: 14px; animation-delay: 0.1s; }
    .wave span:nth-child(3) { height: 20px; animation-delay: 0.2s; }
    .wave span:nth-child(4) { height: 14px; animation-delay: 0.3s; }
    .wave span:nth-child(5) { height: 8px; animation-delay: 0.4s; }
    @keyframes wave {
      0%,100% { transform: scaleY(0.4); opacity: 0.5; }
      50% { transform: scaleY(1); opacity: 1; }
    }
    #inputbar {
      position: relative; z-index: 2;
      padding: 14px 24px;
      border-top: 1px solid var(--blue-dim);
      display: flex; gap: 10px; align-items: center;
      background: var(--surface); flex-shrink: 0;
    }
    #mic {
      width: 42px; height: 42px;
      border: 1px solid var(--blue-mid); background: var(--blue-dim);
      color: var(--blue); font-size: 18px; cursor: pointer;
      display: flex; align-items: center; justify-content: center;
      flex-shrink: 0; transition: all 0.2s;
      clip-path: polygon(6px 0, 100% 0, 100% calc(100% - 6px), calc(100% - 6px) 100%, 0 100%, 0 6px);
    }
    #mic.recording {
      background: #ef444420; border-color: #ef4444; color: #ef4444;
      animation: mic-pulse 0.8s ease-in-out infinite;
    }
    @keyframes mic-pulse {
      0%,100% { box-shadow: 0 0 0 0 #ef444430; }
      50% { box-shadow: 0 0 0 10px #ef444400; }
    }
    #input {
      flex: 1; background: transparent;
      border: none; border-bottom: 1px solid var(--blue-mid);
      color: var(--text); padding: 8px 4px;
      font-size: 14px; font-family: 'Exo 2', sans-serif;
      font-weight: 300; outline: none; letter-spacing: 0.05em;
    }
    #input::placeholder { color: var(--text-dim); }
    #send {
      padding: 10px 20px; background: transparent;
      border: 1px solid var(--blue-mid); color: var(--blue);
      font-size: 11px; font-family: 'Share Tech Mono', monospace;
      letter-spacing: 0.2em; text-transform: uppercase;
      cursor: pointer; transition: all 0.2s;
      clip-path: polygon(6px 0, 100% 0, 100% calc(100% - 6px), calc(100% - 6px) 100%, 0 100%, 0 6px);
    }
    #send:hover:not(:disabled) { background: var(--blue-dim); box-shadow: 0 0 16px var(--blue-dim); }
    #send:disabled { border-color: var(--text-dim); color: var(--text-dim); cursor: not-allowed; }
  </style>
</head>
<body>
  <div class="corner tl"></div>
  <div class="corner tr"></div>
  <div class="corner bl"></div>
  <div class="corner br"></div>
  <div id="header">
    <div id="header-left">
      <div id="orb">
        <div id="orb-ring"></div>
        <div id="orb-core"></div>
      </div>
      <div id="title-block">
        <h1>Orion</h1>
        <p>DirectOrder Operations Board</p>
      </div>
    </div>
    <div id="header-right">
      <div class="status-dot">SYSTEMS ONLINE</div>
      <div class="status-dot" id="clock">--:--:--</div>
    </div>
  </div>
  <div id="agents">
    <div class="badge ceo">CEO · Strategy</div>
    <div class="badge cto">CTO · Technology</div>
    <div class="badge coo">COO · Operations</div>
    <div class="badge cmo">CMO · Growth</div>
    <div class="badge risk">Risk · Compliance</div>
  </div>
  <div id="messages">
    <div class="msg-row">
      <div class="msg-icon orion">O</div>
      <div class="msg-content">
        <div class="msg-label">Orion · CEO</div>
        <div class="bubble orion">Good to have you. I am Orion — your AI operations board, running point on DirectOrder.uk.

All agents are online. What do you need?</div>
      </div>
    </div>
  </div>
  <div id="typing-row">
    <div class="msg-icon orion">O</div>
    <div class="typing-dots"><span></span><span></span><span></span></div>
  </div>
  <div id="speaking-bar">
    <div class="wave"><span></span><span></span><span></span><span></span><span></span></div>
    ORION SPEAKING
  </div>
  <div id="inputbar">
    <button id="mic">🎤</button>
    <input id="input" placeholder="Enter directive..." autocomplete="off" />
    <button id="send">Transmit</button>
  </div>
  <script>
    const BACKEND = window.location.origin;
    const messagesEl = document.getElementById('messages');
    const inputEl = document.getElementById('input');
    const sendBtn = document.getElementById('send');
    const typingRow = document.getElementById('typing-row');
    const speakingBar = document.getElementById('speaking-bar');
    const micBtn = document.getElementById('mic');
    const clockEl = document.getElementById('clock');
    const history = [];
    let isRecording = false;
    let currentAudio = null;

    function updateClock() {
      clockEl.textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
    }
    setInterval(updateClock, 1000);
    updateClock();

    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = SR ? new SR() : null;
    if (recognition) {
      recognition.lang = 'en-GB';
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.onresult = async (e) => {
        const text = e.results[0][0].transcript;
        stopRecording();
        await sendMessage(text, true);
      };
      recognition.onerror = () => {
        stopRecording();
        addMessage('orion', 'Audio input unclear. Please try again.', 'CEO');
      };
      recognition.onend = () => stopRecording();
    }

    function stopRecording() {
      isRecording = false;
      micBtn.classList.remove('recording');
      micBtn.textContent = '🎤';
    }

    micBtn.addEventListener('click', () => {
      if (!recognition) {
        addMessage('orion', 'Voice input requires Chrome or Safari.', 'CEO');
        return;
      }
      if (isRecording) {
        recognition.stop();
        stopRecording();
      } else {
        if (currentAudio) { currentAudio.pause(); currentAudio = null; speakingBar.style.display = 'none'; }
        recognition.start();
        isRecording = true;
        micBtn.classList.add('recording');
        micBtn.textContent = '⏹';
      }
    });

    function detectAgent(text) {
      const t = text.toLowerCase();
      if (t.includes('cto') || t.includes('tech') || t.includes('lovable') || t.includes('build')) return 'CTO';
      if (t.includes('coo') || t.includes('operations') || t.includes('order')) return 'COO';
      if (t.includes('cmo') || t.includes('market') || t.includes('social') || t.includes('growth')) return 'CMO';
      if (t.includes('risk') || t.includes('compliance') || t.includes('flag')) return 'Risk';
      return 'CEO';
    }

    function addMessage(role, text, agent) {
      const row = document.createElement('div');
      row.className = 'msg-row' + (role === 'user' ? ' user' : '');
      if (role === 'user') {
        row.innerHTML = `<div class="msg-icon user-icon">YOU</div>
          <div class="msg-content">
            <div class="msg-label" style="text-align:right">DIRECTIVE</div>
            <div class="bubble user">${text}</div>
          </div>`;
      } else if (role === 'search') {
        row.innerHTML = `<div class="msg-icon search-icon">🔍</div>
          <div class="msg-content">
            <div class="msg-label">INTEL GATHERING</div>
            <div class="bubble search">SEARCHING: ${text}</div>
          </div>`;
      } else {
        row.innerHTML = `<div class="msg-icon orion">O</div>
          <div class="msg-content">
            <div class="msg-label">Orion · ${agent || 'CEO'}</div>
            <div class="bubble orion">${text}</div>
          </div>`;
      }
      messagesEl.appendChild(row);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    async function speakReply(text) {
      try {
        const res = await fetch(`${BACKEND}/speak`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text })
        });
        if (!res.ok) return;
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        if (currentAudio) currentAudio.pause();
        currentAudio = new Audio(url);
        speakingBar.style.display = 'flex';
        currentAudio.onended = () => { speakingBar.style.display = 'none'; currentAudio = null; };
        await currentAudio.play();
      } catch(e) { speakingBar.style.display = 'none'; }
    }

    async function sendMessage(text, isVoice = false) {
      if (!text.trim()) return;
      if (currentAudio) { currentAudio.pause(); currentAudio = null; speakingBar.style.display = 'none'; }
      inputEl.value = '';
      sendBtn.disabled = true;
      addMessage('user', text);
      history.push({ role: 'user', content: text });
      typingRow.style.display = 'flex';
      messagesEl.scrollTop = messagesEl.scrollHeight;
      try {
        const res = await fetch(`${BACKEND}/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ history, voice: isVoice })
        });
        const data = await res.json();
        typingRow.style.display = 'none';
        if (data.searched) addMessage('search', data.searched);
        const reply = data.reply || 'No response received.';
        const agent = detectAgent(reply);
        history.push({ role: 'assistant', content: reply });
        addMessage('orion', reply, agent);
        if (isVoice || data.speak) await speakReply(reply);
      } catch(e) {
        typingRow.style.display = 'none';
        addMessage('orion', 'Signal lost. Please retry.', 'CEO');
      }
      sendBtn.disabled = false;
      inputEl.focus();
    }

    sendBtn.addEventListener('click', () => sendMessage(inputEl.value));
    inputEl.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(inputEl.value); }
    });
  </script>
</body>
</html>"""


def do_search(query: str) -> str:
    if not BRAVE_API_KEY:
        return "Search unavailable — no API key configured."
    try:
        resp = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": BRAVE_API_KEY,
            },
            params={"q": query, "count": 5},
            timeout=10,
        )
        results = resp.json().get("web", {}).get("results", [])
        if not results:
            return "No results found."
        return "\n".join([
            f"{r['title']}: {r.get('description', '')} ({r['url']})"
            for r in results[:5]
        ])
    except Exception as e:
        logger.error("Search error: %s", e)
        return f"Search failed: {e}"


def verify_signature(payload: bytes, header: str) -> bool:
    if not HMAC_SECRET:
        return True
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        timestamp = parts.get("t", "")
        v1 = parts.get("v1", "")
        signed = f"{timestamp}.{payload.decode()}"
        expected = hmac.new(
            HMAC_SECRET.encode(),
            signed.encode(),
            hashlib.sha256
        ).hexdigest()
        if abs(time.time() - int(timestamp)) > 300:
            return False
        return hmac.compare_digest(expected, v1)
    except Exception as e:
        logger.error("Signature error: %s", e)
        return False


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "Orion is online",
        "time": datetime.utcnow().isoformat()
    })


@app.route("/chat", methods=["GET"])
def chat_page():
    return render_template_string(CHAT_PAGE)


@app.route("/chat", methods=["POST"])
def chat_api():
    if not ANTHROPIC_API_KEY:
        return jsonify({"reply": "Anthropic API key not set."})
    try:
        data = request.get_json()
        history = data.get("history", [])
        is_voice = data.get("voice", False)
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        searched_query = None
        messages = history.copy()

        while True:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                reply = next(
                    (b.text for b in response.content if hasattr(b, "text")),
                    "No response generated."
                )
                break
            tool_results = []
            for tool_use in tool_uses:
                if tool_use.name == "search_web":
                    query = tool_use.input.get("query", "")
                    searched_query = query
                    logger.info("Orion searching: %s", query)
                    result = do_search(query)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": result,
                    })
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        return jsonify({
            "reply": reply,
            "speak": is_voice,
            "searched": searched_query,
        })
    except Exception as e:
        logger.error("Chat error: %s", e)
        return jsonify({"reply": f"Error: {str(e)}"})


@app.route("/speak", methods=["POST"])
def speak():
    if not ELEVENLABS_API_KEY:
        return Response(status=503)
    try:
        data = request.get_json()
        text = data.get("text", "")[:2000]
        resp = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}",
            headers={
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json",
            },
            json={
                "text": text,
                "model_id": "eleven_turbo_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                }
            },
            timeout=30,
        )
        return Response(resp.content, mimetype="audio/mpeg")
    except Exception as e:
        logger.error("Speak error: %s", e)
        return Response(status=500)


@app.route("/hooks/directorder", methods=["POST"])
def directorder_webhook():
    signature = request.headers.get("X-Orion-Signature", "")
    if not verify_signature(request.data, signature):
        return jsonify({"error": "Invalid signature"}), 401
    payload = request.get_json()
    event_type = payload.get("type", "unknown")
    logger.info("Event received: %s", event_type)
    return jsonify({
        "status": "received",
        "event": event_type,
        "timestamp": datetime.utcnow().isoformat()
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
