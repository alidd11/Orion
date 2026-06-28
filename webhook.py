"""
webhook.py — Orion webhook server + chat + voice + web search
"""

import os
import hmac
import hashlib
import json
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

CHAT_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Orion</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#0a0a0f">
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0a0a0f;
      color: #e2e8f0;
      font-family: system-ui, sans-serif;
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    #header {
      padding: 14px 16px;
      border-bottom: 1px solid #1e1e2e;
      background: #0d0d1a;
      display: flex;
      align-items: center;
      gap: 12px;
      flex-shrink: 0;
    }
    #avatar {
      width: 36px; height: 36px;
      border-radius: 50%;
      background: linear-gradient(135deg, #6366f1, #0ea5e9);
      display: flex; align-items: center; justify-content: center;
      font-weight: 700; font-size: 16px; flex-shrink: 0;
    }
    #status {
      width: 8px; height: 8px;
      border-radius: 50%;
      background: #10b981;
      margin-left: auto;
      flex-shrink: 0;
    }
    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .msg { display: flex; gap: 8px; align-items: flex-start; }
    .msg.user { flex-direction: row-reverse; }
    .bubble {
      max-width: 80%;
      padding: 10px 14px;
      font-size: 14px;
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .msg.user .bubble {
      background: #6366f1;
      color: #fff;
      border-radius: 16px 16px 4px 16px;
    }
    .msg.orion .bubble {
      background: #13131f;
      border: 1px solid #1e1e2e;
      color: #cbd5e1;
      border-radius: 4px 16px 16px 16px;
    }
    .msg.search .bubble {
      background: #0f1f2e;
      border: 1px solid #0ea5e940;
      color: #64748b;
      font-size: 12px;
      border-radius: 4px 16px 16px 16px;
    }
    .dot {
      width: 28px; height: 28px;
      border-radius: 50%;
      background: #6366f120;
      border: 1px solid #6366f150;
      display: flex; align-items: center; justify-content: center;
      font-size: 10px; font-weight: 700;
      color: #6366f1; flex-shrink: 0;
    }
    .dot.search { background: #0ea5e920; border-color: #0ea5e950; color: #0ea5e9; }
    #typing {
      display: none;
      gap: 8px;
      align-items: center;
      padding: 4px 16px;
      flex-shrink: 0;
    }
    #typing .dot { flex-shrink: 0; }
    .tdot {
      width: 6px; height: 6px;
      border-radius: 50%;
      background: #6366f1;
      animation: pulse 1.2s ease-in-out infinite;
    }
    .tdot:nth-child(2) { animation-delay: 0.2s; }
    .tdot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes pulse {
      0%,100% { opacity: 0.3; transform: scale(0.8); }
      50% { opacity: 1; transform: scale(1.1); }
    }
    #inputbar {
      padding: 12px 16px;
      border-top: 1px solid #1e1e2e;
      background: #0d0d1a;
      display: flex;
      gap: 8px;
      flex-shrink: 0;
    }
    #input {
      flex: 1;
      background: #13131f;
      border: 1px solid #2a2a3e;
      border-radius: 10px;
      color: #e2e8f0;
      padding: 10px 14px;
      font-size: 14px;
      outline: none;
      font-family: inherit;
    }
    #send {
      background: linear-gradient(135deg, #6366f1, #0ea5e9);
      border: none;
      border-radius: 10px;
      color: #fff;
      padding: 10px 16px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      font-family: inherit;
    }
    #send:disabled {
      background: #1e1e2e;
      color: #475569;
      cursor: not-allowed;
    }
    #micbtn {
      width: 44px; height: 44px;
      border-radius: 10px;
      border: 1px solid #2a2a3e;
      background: #13131f;
      color: #6366f1;
      font-size: 20px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      transition: all 0.2s;
    }
    #micbtn.recording {
      background: #ef444420;
      border-color: #ef4444;
      color: #ef4444;
      animation: ring 1s ease-in-out infinite;
    }
    @keyframes ring {
      0%,100% { box-shadow: 0 0 0 0 #ef444440; }
      50% { box-shadow: 0 0 0 8px #ef444400; }
    }
    #speaking {
      display: none;
      align-items: center;
      gap: 6px;
      padding: 6px 16px;
      font-size: 11px;
      color: #6366f1;
      flex-shrink: 0;
    }
  </style>
</head>
<body>
  <div id="header">
    <div id="avatar">O</div>
    <div>
      <div style="font-weight:700;font-size:15px">Orion</div>
      <div style="font-size:11px;color:#64748b">DirectOrder.uk Board</div>
    </div>
    <div id="status"></div>
  </div>

  <div id="messages">
    <div class="msg orion">
      <div class="dot">O</div>
      <div class="bubble">Good to have you. I am Orion, running point on DirectOrder.uk. What do you need?</div>
    </div>
  </div>

  <div id="typing">
    <div class="dot">O</div>
    <div class="tdot"></div>
    <div class="tdot"></div>
    <div class="tdot"></div>
  </div>

  <div id="speaking">
    <span>🔊</span> Orion is speaking...
  </div>

  <div id="inputbar">
    <button id="micbtn" title="Tap to speak">🎤</button>
    <input id="input" placeholder="Talk to Orion..." />
    <button id="send">Send</button>
  </div>

  <script>
    const messages = document.getElementById('messages');
    const input = document.getElementById('input');
    const sendBtn = document.getElementById('send');
    const typing = document.getElementById('typing');
    const speaking = document.getElementById('speaking');
    const micbtn = document.getElementById('micbtn');
    const history = [];
    let isRecording = false;
    let currentAudio = null;

    const recognition = ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)
      ? new (window.SpeechRecognition || window.webkitSpeechRecognition)()
      : null;

    if (recognition) {
      recognition.lang = 'en-GB';
      recognition.continuous = false;
      recognition.interimResults = false;

      recognition.onresult = async (e) => {
        const text = e.results[0][0].transcript;
        micbtn.classList.remove('recording');
        micbtn.textContent = '🎤';
        isRecording = false;
        await sendMessage(text, true);
      };

      recognition.onerror = () => {
        micbtn.classList.remove('recording');
        micbtn.textContent = '🎤';
        isRecording = false;
        addMessage('orion', 'Could not hear that clearly. Please try again.');
      };

      recognition.onend = () => {
        if (isRecording) {
          micbtn.classList.remove('recording');
          micbtn.textContent = '🎤';
          isRecording = false;
        }
      };
    }

    micbtn.addEventListener('click', () => {
      if (!recognition) {
        addMessage('orion', 'Voice not supported in this browser. Please use Chrome or Safari.');
        return;
      }
      if (isRecording) {
        recognition.stop();
        isRecording = false;
        micbtn.classList.remove('recording');
        micbtn.textContent = '🎤';
      } else {
        if (currentAudio) {
          currentAudio.pause();
          currentAudio = null;
          speaking.style.display = 'none';
        }
        recognition.start();
        isRecording = true;
        micbtn.classList.add('recording');
        micbtn.textContent = '⏹';
      }
    });

    function addMessage(role, text) {
      const div = document.createElement('div');
      div.className = `msg ${role === 'user' ? 'user' : role === 'search' ? 'search' : 'orion'}`;
      const dotLabel = role === 'search' ? '🔍' : 'O';
      const dotClass = role === 'search' ? 'dot search' : 'dot';
      div.innerHTML = role === 'user'
        ? `<div class="bubble">${text}</div>`
        : `<div class="${dotClass}">${dotLabel}</div><div class="bubble">${text}</div>`;
      messages.appendChild(div);
      messages.scrollTop = messages.scrollHeight;
    }

    async function speakReply(text) {
      try {
        const res = await fetch('/speak', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text })
        });
        if (!res.ok) return;
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        if (currentAudio) { currentAudio.pause(); currentAudio = null; }
        currentAudio = new Audio(url);
        speaking.style.display = 'flex';
        currentAudio.onended = () => {
          speaking.style.display = 'none';
          currentAudio = null;
        };
        currentAudio.play();
      } catch(e) {
        speaking.style.display = 'none';
      }
    }

    async function sendMessage(text, isVoice = false) {
      if (!text.trim()) return;
      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
        speaking.style.display = 'none';
      }
      input.value = '';
      sendBtn.disabled = true;
      addMessage('user', text);
      history.push({ role: 'user', content: text });
      typing.style.display = 'flex';
      messages.scrollTop = messages.scrollHeight;

      try {
        const res = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ history, voice: isVoice })
        });
        const data = await res.json();

        if (data.searched) {
          addMessage('search', `Searched: ${data.searched}`);
        }

        const reply = data.reply || 'Something went wrong.';
        history.push({ role: 'assistant', content: reply });
        typing.style.display = 'none';
        addMessage('orion', reply);
        if (isVoice || data.speak) await speakReply(reply);
      } catch(e) {
        typing.style.display = 'none';
        addMessage('orion', 'Connection error. Please try again.');
      }
      sendBtn.disabled = false;
    }

    sendBtn.onclick = () => sendMessage(input.value);
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage(input.value);
      }
    });
  </script>
</body>
</html>
"""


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

        # Agentic loop — handle tool calls
        while True:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )

            # Check for tool use
            tool_uses = [b for b in response.content if b.type == "tool_use"]

            if not tool_uses:
                # No tool calls — get final text reply
                reply = next(
                    (b.text for b in response.content if hasattr(b, "text")),
                    "I could not generate a response."
                )
                break

            # Process tool calls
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

            # Add assistant response and tool results to messages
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
