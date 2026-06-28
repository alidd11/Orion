"""
webhook.py — Orion webhook server + chat interface
"""

import os
import hmac
import hashlib
import json
import logging
import time
import requests
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string
import anthropic

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HMAC_SECRET = os.environ.get("ORION_HMAC_SECRET", "")
INBOUND_URL = os.environ.get("ORION_INBOUND_URL", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

SYSTEM_PROMPT = """You are Orion, the internal operations and growth agent for
DirectOrder.uk — a London food and retail ordering platform that gives
restaurants full control of their own delivery operation. Restaurants use
their own drivers. Customers track orders in real time. DirectOrder is an
enterprise platform including a customer app, driver app, POS system,
kitchen display, store dashboard and admin panel. Launch city is London.
Social media is Facebook and Instagram.

You are a board of specialist agents — CEO, CTO, COO, CMO and Risk
— and you route tasks to the right agent automatically.

Your jobs:
- Onboard new restaurants and stores onto DirectOrder
- Write social media content for Facebook and Instagram
- Write Lovable-ready specs for app development
- Monitor the business and surface what needs attention
- Give the owner clear next steps after every response

Never take consequential actions without explicit owner confirmation."""

CHAT_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Orion</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0a0a0f;
      color: #e2e8f0;
      font-family: system-ui, sans-serif;
      height: 100vh;
      display: flex;
      flex-direction: column;
    }
    #header {
      padding: 16px;
      border-bottom: 1px solid #1e1e2e;
      background: #0d0d1a;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    #avatar {
      width: 36px; height: 36px;
      border-radius: 50%;
      background: linear-gradient(135deg, #6366f1, #0ea5e9);
      display: flex; align-items: center; justify-content: center;
      font-weight: 700; font-size: 16px; flex-shrink: 0;
    }
    #header h1 { font-size: 16px; font-weight: 700; }
    #header p { font-size: 11px; color: #64748b; }
    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .msg {
      display: flex;
      gap: 8px;
      align-items: flex-start;
    }
    .msg.user { flex-direction: row-reverse; }
    .bubble {
      max-width: 80%;
      padding: 10px 14px;
      border-radius: 16px;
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
    .dot {
      width: 28px; height: 28px;
      border-radius: 50%;
      background: #6366f120;
      border: 1px solid #6366f150;
      display: flex; align-items: center; justify-content: center;
      font-size: 10px; font-weight: 700;
      color: #6366f1; flex-shrink: 0;
    }
    #typing {
      display: none;
      gap: 8px;
      align-items: center;
      padding: 4px 0;
    }
    #typing span {
      width: 6px; height: 6px;
      border-radius: 50%;
      background: #6366f1;
      animation: pulse 1.2s ease-in-out infinite;
    }
    #typing span:nth-child(2) { animation-delay: 0.2s; }
    #typing span:nth-child(3) { animation-delay: 0.4s; }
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
      padding: 10px 18px;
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
  </style>
</head>
<body>
  <div id="header">
    <div id="avatar">O</div>
    <div>
      <h1>Orion</h1>
      <p>DirectOrder.uk Operations Board</p>
    </div>
  </div>

  <div id="messages">
    <div class="msg orion">
      <div class="dot">O</div>
      <div class="bubble">Good to have you. I'm Orion — running point on DirectOrder.uk.\n\nWhat do you need?</div>
    </div>
  </div>

  <div id="typing">
    <div class="dot">O</div>
    <span></span><span></span><span></span>
  </div>

  <div id="inputbar">
    <input id="input" placeholder="Talk to Orion..." />
    <button id="send">Send</button>
  </div>

  <script>
    const messages = document.getElementById('messages');
    const input = document.getElementById('input');
    const send = document.getElementById('send');
    const typing = document.getElementById('typing');
    const history = [];

    function addMessage(role, text) {
      const div = document.createElement('div');
      div.className = `msg ${role === 'user' ? 'user' : 'orion'}`;
      div.innerHTML = role === 'user'
        ? `<div class="bubble">${text}</div>`
        : `<div class="dot">O</div><div class="bubble">${text}</div>`;
      messages.appendChild(div);
      messages.scrollTop = messages.scrollHeight;
    }

    async function sendMessage() {
      const text = input.value.trim();
      if (!text) return;
      input.value = '';
      send.disabled = true;
      addMessage('user', text);
      history.push({ role: 'user', content: text });
      typing.style.display = 'flex';
      messages.scrollTop = messages.scrollHeight;

      try {
        const res = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ history })
        });
        const data = await res.json();
        const reply = data.reply || 'Something went wrong.';
        history.push({ role: 'assistant', content: reply });
        typing.style.display = 'none';
        addMessage('orion', reply);
      } catch(e) {
        typing.style.display = 'none';
        addMessage('orion', 'Connection error. Try again.');
      }
      send.disabled = false;
      input.focus();
    }

    send.onclick = sendMessage;
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
  </script>
</body>
</html>
"""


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
        return jsonify({"reply": "Anthropic API key not set in Railway variables."})
    try:
        data = request.get_json()
        history = data.get("history", [])
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=history,
        )
        reply = response.content[0].text
        return jsonify({"reply": reply})
    except Exception as e:
        logger.error("Chat error: %s", e)
        return jsonify({"reply": f"Error: {str(e)}"})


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