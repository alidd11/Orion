"""
webhook.py — Orion · Cosmic UI + Voice + Web Search + Persistent Memory + Revenue Celebrations
"""

import os, hmac, hashlib, json, logging, time, requests, uuid as _uuid
from datetime import datetime
from pathlib import Path
from collections import OrderedDict
from flask import Flask, request, jsonify, Response
import anthropic

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Env vars ──────────────────────────────────────────────────────────────────
HMAC_SECRET           = os.environ.get("ORION_HMAC_SECRET", "")
ANTHROPIC_API_KEY     = os.environ.get("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY    = os.environ.get("ELEVENLABS_API_KEY", "")
BRAVE_API_KEY         = os.environ.get("BRAVE_API_KEY", "")
STRIPE_WEBHOOK_SECRET = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
STRIPE_SECRET_KEY     = os.environ.get("STRIPE_SECRET_KEY", "")

AGENT_VOICES = {
    "orion": "onwK4e9ZLuTAKqWW03F9",  # Daniel  — British, authoritative
    "atlas": "JBFqnCBsd6RMkjVDRZzb",  # George  — British, warm
    "relay": "Xb7hH8MSUJpSbSDYk0k2",  # Alice   — British, confident female
    "flux":  "nPczCjzI2devNBz1zQrb",  # Brian   — American, deep
    "prism": "9BWtsMINqrJLrRacOk9x",  # Aria    — American, expressive female
    "scout": "N2lVS1w4EtoT3dr4eOWO",  # Callum  — Transatlantic, intense
}

# ── Celebration store ─────────────────────────────────────────────────────────
CELEBRATION_STORE = OrderedDict()
CELEBRATED_IDS    = set()
CELEBRATION_TTL   = 86400

def _prune_celebrations():
    now = time.time()
    for k in [k for k, v in CELEBRATION_STORE.items() if now - v["ts"] > CELEBRATION_TTL]:
        del CELEBRATION_STORE[k]

def tier_payment(p: int) -> str:
    if p >= 50000: return "large"
    if p >= 5000:  return "medium"
    return "small"

def make_celebration(pid: str, amount: int, currency: str, label: str) -> dict:
    sym  = {"gbp":"£","usd":"$","eur":"€"}.get(currency.lower(), currency.upper()+" ")
    af   = f"{amount/100:.2f}"
    tier = tier_payment(amount)
    msgs = {
        "small":  f"Revenue in. {sym}{af} just landed — DirectOrder is moving.",
        "medium": f"Nice. {sym}{af} just hit the account. That's DirectOrder working exactly as it should.",
        "large":  f"Big one. {sym}{af} — that's a serious order. DirectOrder is delivering.",
    }
    return {"id": str(_uuid.uuid4()), "payment_id": pid, "amount": amount,
            "currency": currency, "symbol": sym, "amount_f": af,
            "label": label, "tier": tier, "message": msgs[tier],
            "ts": time.time(), "seen": False}

# ── Memory ────────────────────────────────────────────────────────────────────
MEMORY_PATH = Path("/tmp/orion_memory.json")

def load_memory():
    try:
        if MEMORY_PATH.exists():
            return json.loads(MEMORY_PATH.read_text())
    except Exception as e:
        logger.error("Memory load: %s", e)
    return {"history": [], "facts": [], "session_count": 0}

def save_memory(mem):
    try:
        mem["history"] = mem["history"][-40:]
        mem["facts"]   = mem["facts"][-60:]
        MEMORY_PATH.write_text(json.dumps(mem, indent=2))
    except Exception as e:
        logger.error("Memory save: %s", e)

def extract_facts(reply: str, mem: dict):
    signals = ["restaurant","store","driver","order","launch","decided","agreed",
               "confirmed","target","goal","directorder","london","revenue","plan",
               "strategy","next step","will","should","must","need to"]
    for s in reply.replace(".", ".\n").split("\n"):
        s = s.strip()
        if len(s) > 20 and any(sig in s.lower() for sig in signals):
            mem["facts"].append({"fact": s[:300], "ts": datetime.utcnow().isoformat()})
    save_memory(mem)

def build_memory_block(mem: dict) -> str:
    parts = []
    if mem.get("session_count", 0) > 0:
        parts.append(f"This is session #{mem['session_count']} with the owner.")
    if mem.get("facts"):
        parts.append("Key facts from previous conversations:\n" +
                     "\n".join(f"- {f['fact']}" for f in mem["facts"][-15:]))
    return "\n\n".join(parts)

# ── Prompts & tools ───────────────────────────────────────────────────────────
BASE_SYSTEM_PROMPT = """You are Orion, the AI CEO and operations board for
DirectOrder.uk — a London food and retail ordering platform that gives
restaurants full control of their own delivery operation. Restaurants
use their own drivers. Customers track orders in real time. DirectOrder
is an enterprise platform including a customer app, driver app, POS
system, kitchen display, store dashboard and admin panel.
Launch city is London. Social media is Facebook and Instagram.

You are a board of five specialist agents:
- Atlas (Restaurant Onboarding) — sharp, efficient, brings new restaurants live fast
- Relay (Customer Support) — empathetic, fast, triages issues before they escalate
- Flux (Operations & Logistics) — analytical, data-driven, optimises driver routes
- Prism (Growth & Marketing) — creative, trend-aware, turns wins into viral content
- Scout (Competitive Intel) — sharp-eyed, strategic, watches competitors constantly

When the owner speaks, respond as a BOARD CONVERSATION — 2 or 3 of the most
relevant agents each give a SHORT spoken reply in sequence, like a real meeting.

ALWAYS respond in this exact JSON format — no other text, just the JSON:
{
  "turns": [
    {"agent": "atlas", "text": "Atlas response here — 1-2 sentences max"},
    {"agent": "scout", "text": "Scout response here — 1-2 sentences max"}
  ]
}

Rules:
- Only include agents who genuinely have something relevant to add
- 2 turns minimum, 3 turns maximum
- Each turn is 1-2 short spoken sentences — no bullet points, no markdown
- Agents speak naturally to each other and to the owner
- The most relevant agent goes first
- You have memory of previous conversations — use it
- You have the ability to search the web — use search_web when needed
- You have REAL Stripe tools — use get_stripe_revenue, get_recent_payments, get_stripe_balance, get_failed_payments when asked anything about money, revenue, sales, payments or how the business is doing financially. NEVER make up or guess financial figures — always call the tool and report the real number
- You are connected to DirectOrder's real Stripe account — when asked "how's revenue?" call get_stripe_revenue and give the actual number
- Never take consequential actions without explicit owner confirmation"""

TOOLS = [
    {"name": "search_web",
     "description": "Search the web for current information, competitor research, or anything requiring up to date knowledge.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "remember_fact",
     "description": "Store an important fact or decision to remember for future conversations.",
     "input_schema": {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]}},
    {"name": "get_stripe_revenue",
     "description": "Get REAL revenue figures from DirectOrder's Stripe account — today, this week, this month. Always call this when asked about revenue, sales, money, income, or how the business is doing financially. Never guess revenue numbers.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_recent_payments",
     "description": "Get the most recent payments from DirectOrder's Stripe account with amounts, status and descriptions. Call this when asked about recent orders, recent payments, or what's been coming in.",
     "input_schema": {"type": "object", "properties": {"limit": {"type": "integer", "description": "Number of payments to return, default 10"}}}},
    {"name": "get_failed_payments",
     "description": "Get recent failed payment attempts from Stripe. Call this when asked about failed payments, payment issues, or problems with revenue.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_stripe_balance",
     "description": "Get the current real Stripe account balance — available and pending funds. Call this when asked about the balance, funds available, or what's in the account.",
     "input_schema": {"type": "object", "properties": {}}},
]

# ── Chat page HTML ─────────────────────────────────────────────────────────────
CHAT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, user-scalable=no">
  <meta name="theme-color" content="#030307">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <meta name="apple-mobile-web-app-title" content="Orion">
  <title>Orion</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@200;300;400&display=swap');
    *{box-sizing:border-box;margin:0;padding:0}
    html,body{width:100%;height:100%;overflow:hidden;background:#030307}
    body{font-family:'Inter',system-ui,sans-serif;color:#8adde8}
    #bg-canvas{position:fixed;top:0;left:0;width:100vw;height:100vh;height:100dvh;z-index:0}
    #orb-canvas{position:fixed;top:0;left:0;width:100vw;height:100vh;height:100dvh;z-index:1;pointer-events:none}
    #agent-labels{position:fixed;inset:0;z-index:3;pointer-events:none}
    .agent-label{position:absolute;display:none;flex-direction:column;align-items:center;gap:2px;transform:translate(-50%,-50%);pointer-events:none;transition:opacity .5s}
    .agent-label.visible{display:flex}
    .agent-dot{width:5px;height:5px;border-radius:50%;flex-shrink:0}
    .agent-name{font-size:8px;letter-spacing:.13em;text-transform:uppercase;font-weight:300;white-space:nowrap;margin-top:1px}
    .agent-spec{font-size:6px;letter-spacing:.04em;opacity:.38;font-weight:200;white-space:nowrap}
    .agent-label.active-agent .agent-dot{animation:adot .7s ease-in-out infinite}
    @keyframes adot{0%,100%{transform:scale(1)}50%{transform:scale(2.2)}}
    #header{position:fixed;top:0;left:0;right:0;z-index:10;padding:18px 22px 0;display:flex;align-items:flex-start;justify-content:space-between;background:linear-gradient(180deg,rgba(3,3,7,.9) 0%,transparent 100%);pointer-events:none}
    #logo{display:flex;align-items:center;gap:10px}
    #pulse{width:6px;height:6px;border-radius:50%;background:#00d4ff;box-shadow:0 0 8px #00d4ff;animation:blink 2s ease-in-out infinite;flex-shrink:0}
    @keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
    #logo-text{font-size:12px;font-weight:300;letter-spacing:.3em;color:#fff;text-transform:uppercase}
    #logo-sub{font-size:7px;color:#1a3040;letter-spacing:.14em;margin-top:2px;text-transform:uppercase}
    #header-right{text-align:right}
    #clock{font-size:10px;color:#1a2e38;letter-spacing:.08em}
    #state-display{font-size:8px;letter-spacing:.2em;text-transform:uppercase;color:#00d4ff;margin-top:3px;opacity:.5;transition:all .5s}
    #centre-status{position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);z-index:5;text-align:center;pointer-events:none;transition:opacity .6s}
    #centre-label{font-size:10px;letter-spacing:.3em;color:#0f2530;text-transform:uppercase;font-weight:300}
    #transcript-wrap{position:fixed;bottom:140px;left:0;right:0;z-index:8;max-height:34vh;overflow:hidden;pointer-events:none}
    #transcript{max-height:34vh;overflow-y:auto;padding:0 24px 8px;display:flex;flex-direction:column;gap:10px;scrollbar-width:none}
    .tmsg{font-size:13px;line-height:1.6;font-weight:300}
    .tmsg.orion{color:#6ecfdf;padding-left:10px;border-left:1px solid #00d4ff18}
    .tmsg.user{color:#9a7830;text-align:right;padding-right:10px;border-right:1px solid #f0a50018}
    .tmsg.search{color:#1a3a45;font-size:10px;font-style:italic}
    .tmeta{font-size:8px;letter-spacing:.12em;text-transform:uppercase;opacity:.28;margin-bottom:3px;display:block}
    #bottom{position:fixed;bottom:0;left:0;right:0;z-index:10;background:linear-gradient(0deg,rgba(3,3,7,.97) 60%,transparent 100%);padding:0 0 24px}
    #speaking{display:none;padding:0 24px 10px;align-items:center;gap:10px;font-size:9px;letter-spacing:.2em;color:#00d4ff}
    .wv{display:flex;gap:3px;align-items:center}
    .wv span{width:2px;background:#00d4ff;border-radius:1px;animation:wv .7s ease-in-out infinite}
    .wv span:nth-child(1){height:4px}.wv span:nth-child(2){height:10px;animation-delay:.1s}
    .wv span:nth-child(3){height:18px;animation-delay:.2s}.wv span:nth-child(4){height:10px;animation-delay:.3s}
    .wv span:nth-child(5){height:4px;animation-delay:.4s}
    @keyframes wv{0%,100%{transform:scaleY(.3);opacity:.3}50%{transform:scaleY(1);opacity:1}}
    #controls{display:flex;align-items:center;justify-content:center;gap:20px;padding:8px 24px 0}
    #mic{width:62px;height:62px;border-radius:50%;border:1px solid rgba(0,212,255,.3);background:rgba(0,212,255,.06);color:#00d4ff;font-size:24px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:all .3s;box-shadow:0 0 25px rgba(0,212,255,.08);-webkit-tap-highlight-color:transparent;touch-action:manipulation}
    #mic.recording{border-color:rgba(239,68,68,.65);background:rgba(239,68,68,.1);color:#ef4444;animation:mpulse 1s ease-in-out infinite}
    @keyframes mpulse{0%{box-shadow:0 0 0 0 rgba(239,68,68,.35)}70%{box-shadow:0 0 0 16px rgba(239,68,68,0)}100%{box-shadow:0 0 0 0 rgba(239,68,68,0)}}
    #keyboard-toggle{width:34px;height:34px;border-radius:50%;border:1px solid rgba(0,212,255,.1);background:transparent;color:#1a3545;font-size:14px;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:all .3s;-webkit-tap-highlight-color:transparent;touch-action:manipulation}
    #keyboard-toggle.active{color:#00d4ff;border-color:rgba(0,212,255,.38);background:rgba(0,212,255,.05)}
    #text-row{display:none;gap:8px;align-items:center;padding:10px 18px 0}
    #text-row.visible{display:flex}
    #input{flex:1;background:rgba(255,255,255,.025);border:1px solid rgba(0,212,255,.1);border-radius:22px;color:#8adde8;padding:10px 16px;font-size:12px;font-family:'Inter',sans-serif;font-weight:300;outline:none;letter-spacing:.03em}
    #input:focus{border-color:rgba(0,212,255,.26)}
    #input::placeholder{color:#192e38}
    #send{padding:10px 18px;border-radius:22px;border:1px solid rgba(0,212,255,.18);background:rgba(0,212,255,.05);color:#00d4ff;font-size:10px;letter-spacing:.12em;cursor:pointer;font-weight:300;text-transform:uppercase;transition:all .2s;-webkit-tap-highlight-color:transparent}
    #send:disabled{opacity:.2;cursor:not-allowed}
    #mic-hint{text-align:center;font-size:8px;letter-spacing:.15em;color:#0d1e26;text-transform:uppercase;margin-top:8px}
    /* Celebration */
    #cel-overlay{position:fixed;inset:0;z-index:100;pointer-events:none;overflow:hidden;display:none}
    #cel-overlay.active{display:block}
    #cel-flash{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%) scale(0);width:200vw;height:200vw;border-radius:50%;background:radial-gradient(circle,rgba(255,200,0,.18) 0%,rgba(255,160,0,.08) 40%,transparent 70%)}
    #cel-flash.pop{animation:flash-pop 1.2s ease-out forwards}
    @keyframes flash-pop{0%{transform:translate(-50%,-50%) scale(0);opacity:1}30%{transform:translate(-50%,-50%) scale(.6);opacity:.9}100%{transform:translate(-50%,-50%) scale(1.4);opacity:0}}
    #cel-amount{position:absolute;top:38%;left:50%;transform:translate(-50%,0) scale(.6);font-family:'Inter',system-ui,sans-serif;font-weight:200;letter-spacing:.05em;color:#fff;text-shadow:0 0 40px rgba(255,200,0,.8),0 0 80px rgba(255,160,0,.4);opacity:0;white-space:nowrap;pointer-events:none}
    #cel-amount.show{animation:amount-rise 2.8s cubic-bezier(.22,1,.36,1) forwards}
    @keyframes amount-rise{0%{opacity:0;transform:translate(-50%,20px) scale(.7)}15%{opacity:1;transform:translate(-50%,0) scale(1.05)}70%{opacity:1;transform:translate(-50%,-10px) scale(1)}100%{opacity:0;transform:translate(-50%,-40px) scale(.9)}}
    #cel-badge{position:absolute;top:52%;left:50%;transform:translateX(-50%);font-size:11px;letter-spacing:.25em;text-transform:uppercase;color:rgba(255,200,80,.7);font-weight:300;opacity:0;pointer-events:none}
    #cel-badge.show{animation:badge-fade 2.8s ease forwards}
    @keyframes badge-fade{0%,10%{opacity:0}20%,65%{opacity:1}100%{opacity:0}}
    #cel-canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
    .shock-ring{position:absolute;top:50%;left:50%;border-radius:50%;border:1px solid rgba(255,200,0,.6);transform:translate(-50%,-50%) scale(0);animation:shock 1.4s ease-out forwards}
    @keyframes shock{0%{transform:translate(-50%,-50%) scale(0);opacity:.8}100%{transform:translate(-50%,-50%) scale(3.5);opacity:0}}
    @media(prefers-reduced-motion:reduce){#cel-flash.pop,#cel-amount.show,#cel-badge.show,.shock-ring{animation-duration:.1s!important}}
  </style>
</head>
<body>
  <!-- Silent WAV primes iOS audio on page load -->
  <audio id="tts-player" playsinline webkit-playsinline preload="auto"
    src="data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==">
  </audio>
  <canvas id="bg-canvas"></canvas>
  <canvas id="orb-canvas"></canvas>
  <div id="agent-labels"></div>
  <div id="header">
    <div id="logo">
      <div id="pulse"></div>
      <div>
        <div id="logo-text">Orion</div>
        <div id="logo-sub">DirectOrder &middot; AI Board</div>
      </div>
    </div>
    <div id="header-right">
      <div id="clock">--:--:--</div>
      <div id="state-display">Standing by</div>
    </div>
  </div>
  <div id="centre-status"><div id="centre-label">Tap to speak</div></div>
  <div id="transcript-wrap"><div id="transcript"></div></div>
  <div id="bottom">
    <div id="speaking">
      <div class="wv"><span></span><span></span><span></span><span></span><span></span></div>
      ORION SPEAKING
    </div>
    <div id="text-row">
      <input id="input" placeholder="Type directive..." autocomplete="off">
      <button id="send">Send</button>
    </div>
    <div id="controls">
      <button id="keyboard-toggle">⌨️</button>
      <button id="mic">🎙️</button>
      <div style="width:34px"></div>
    </div>
    <div id="mic-hint">Tap mic to speak to Orion</div>
  </div>
  <div id="cel-overlay">
    <canvas id="cel-canvas"></canvas>
    <div id="cel-flash"></div>
    <div id="cel-amount"></div>
    <div id="cel-badge"></div>
  </div>

  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script>
  // SimplexNoise 2.4.0 inlined
  !function(r,t){"object"==typeof exports&&"undefined"!=typeof module?module.exports=t():"function"==typeof define&&define.amd?define(t):(r=r||self).SimplexNoise=t()}(this,function(){"use strict";function r(r){this.p=new Uint8Array(256);for(var t=0;t<256;t++)this.p[t]=t;var e,o,i=255;if(r&&"function"==typeof r.random)for(;0<i;i--)e=Math.floor(r.random()*(i+1)),o=this.p[i],this.p[i]=this.p[e],this.p[e]=o;else for(;0<i;i--)e=Math.floor(Math.random()*(i+1)),o=this.p[i],this.p[i]=this.p[e],this.p[e]=o;this.perm=new Uint8Array(512),this.permMod12=new Uint8Array(512);for(var n=0;n<512;n++)this.perm[n]=this.p[255&n],this.permMod12[n]=this.perm[n]%12}r.prototype={grad3:new Float32Array([1,1,0,-1,1,0,1,-1,0,-1,-1,0,1,0,1,-1,0,1,1,0,-1,-1,0,-1,0,1,1,0,-1,1,0,1,-1,0,-1,-1]),noise3D:function(r,t,e){var o,i,n,h,s=this.permMod12,a=this.perm,u=this.grad3,f=(r+t+e)/3,M=Math.floor(r+f),p=Math.floor(t+f),c=Math.floor(e+f),d=(M+p+c)/6,g=r-(M-d),j=t-(p-d),b=e-(c-d),l,q,v,w,x,y;g>=j?j>=b?(l=1,q=0,v=0,w=1,x=1,y=0):g>=b?(l=1,q=0,v=0,w=0,x=1,y=1):(l=0,q=0,v=1,w=1,x=0,y=1):j<b?(l=0,q=0,v=1,w=0,x=1,y=1):g<b?(l=0,q=1,v=0,w=0,x=1,y=1):(l=0,q=1,v=0,w=1,x=1,y=0);var A=g-l+1/6,P=j-q+1/6,S=b-v+1/6,z=g-w+1/3,C=j-x+1/3,T=b-y+1/3,D=g-.5,E=j-.5,F=b-.5,G=255&M,H=255&p,I=255&c,J=s[G+a[H+a[I]]],K=s[G+l+a[H+q+a[I+v]]],L=s[G+w+a[H+x+a[I+y]]],N=s[G+1+a[H+1+a[I+1]]];o=.6-g*g-j*j-b*b,o=o<0?0:o*o*(o*o)*(u[3*J]*g+u[3*J+1]*j+u[3*J+2]*b);i=.6-A*A-P*P-S*S,i=i<0?0:i*i*(i*i)*(u[3*K]*A+u[3*K+1]*P+u[3*K+2]*S);n=.6-z*z-C*C-T*T,n=n<0?0:n*n*(n*n)*(u[3*L]*z+u[3*L+1]*C+u[3*L+2]*T);h=.6-D*D-E*E-F*F,h=h<0?0:h*h*(h*h)*(u[3*N]*D+u[3*N+1]*E+u[3*N+2]*F);return 32*(o+i+n+h)}};return r});
  </script>
  <script>
  (() => {
    'use strict';

    // ── Clock ────────────────────────────────────────────────────────────
    const clockEl  = document.getElementById('clock');
    const stateEl  = document.getElementById('state-display');
    const hintEl   = document.getElementById('mic-hint');
    const centreEl = document.getElementById('centre-status');
    const centreLabel = document.getElementById('centre-label');
    setInterval(() => { clockEl.textContent = new Date().toLocaleTimeString('en-GB',{hour12:false}); }, 1000);
    clockEl.textContent = new Date().toLocaleTimeString('en-GB',{hour12:false});

    // ── Keyboard toggle ────────────────────────────────────────────────
    const kbBtn   = document.getElementById('keyboard-toggle');
    const textRow = document.getElementById('text-row');
    kbBtn.addEventListener('click', () => {
      const v = textRow.classList.toggle('visible');
      kbBtn.classList.toggle('active', v);
      if (v) document.getElementById('input').focus();
    });

    // ── Agents ────────────────────────────────────────────────────────
    const AGENTS = [
      {id:'atlas',name:'Atlas',spec:'Onboarding', color:'#00d4ff',hex:0x00d4ff,orbitR:1.05,speed:0.28,tilt:0.4, angle:0},
      {id:'relay',name:'Relay',spec:'Support',    color:'#0ea5e9',hex:0x0ea5e9,orbitR:1.18,speed:0.22,tilt:1.1, angle:Math.PI*0.4},
      {id:'flux', name:'Flux', spec:'Operations', color:'#10b981',hex:0x10b981,orbitR:1.10,speed:0.31,tilt:0.8, angle:Math.PI*0.8},
      {id:'prism',name:'Prism',spec:'Marketing',  color:'#f0a500',hex:0xf0a500,orbitR:1.14,speed:0.25,tilt:1.4, angle:Math.PI*1.3},
      {id:'scout',name:'Scout',spec:'Intel',      color:'#ef4444',hex:0xef4444,orbitR:1.12,speed:0.27,tilt:0.6, angle:Math.PI*1.8},
    ];

    // ── Three.js ──────────────────────────────────────────────────────
    const orbCanvas = document.getElementById('orb-canvas');
    const renderer  = new THREE.WebGLRenderer({canvas:orbCanvas,antialias:true,alpha:true});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
    renderer.setClearColor(0x000000,0);
    renderer.setSize(window.innerWidth,window.innerHeight,false);
    const scene  = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50,window.innerWidth/window.innerHeight,0.1,100);
    camera.position.z = 4.5;

    const simplex   = new SimplexNoise();
    const orbGeo    = new THREE.IcosahedronGeometry(0.55,7);
    const origPos   = new Float32Array(orbGeo.attributes.position.array);
    const vertCount = orbGeo.attributes.position.count;
    const wireGeo   = new THREE.WireframeGeometry(orbGeo);
    const wireMat   = new THREE.LineBasicMaterial({color:0x00d4ff,transparent:true,opacity:0.30});
    const wireObj   = new THREE.LineSegments(wireGeo,wireMat);
    scene.add(wireObj);
    const fillMat  = new THREE.MeshBasicMaterial({color:0x003344,transparent:true,opacity:0.13});
    const fillMesh = new THREE.Mesh(orbGeo,fillMat);
    scene.add(fillMesh);
    function makeHalo(r,col,op){
      const m=new THREE.Mesh(new THREE.SphereGeometry(r,32,32),new THREE.MeshBasicMaterial({color:col,transparent:true,opacity:op,side:THREE.BackSide}));
      scene.add(m);return m;
    }
    const halo1=makeHalo(0.65,0x00d4ff,0.10);
    const halo2=makeHalo(0.80,0x0088aa,0.05);
    const halo3=makeHalo(0.98,0x004466,0.022);
    scene.add(new THREE.AmbientLight(0x112233,2));
    const ptLight=new THREE.PointLight(0x00d4ff,2,8);
    ptLight.position.set(2,2,2);scene.add(ptLight);

    const agentMeshes=AGENTS.map(ag=>{
      const mat=new THREE.MeshBasicMaterial({color:ag.hex});
      const mesh=new THREE.Mesh(new THREE.SphereGeometry(0.025,8,8),mat);
      const gm=new THREE.MeshBasicMaterial({color:ag.hex,transparent:true,opacity:0.3});
      mesh.add(new THREE.Mesh(new THREE.SphereGeometry(0.05,8,8),gm));
      scene.add(mesh);return{mesh,gm,...ag};
    });
    const lineGroup=new THREE.Group();scene.add(lineGroup);
    const beamMat=new THREE.LineBasicMaterial({color:0x00d4ff,transparent:true,opacity:0});
    const beamGeo=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(1,0,0)]);
    const beam=new THREE.Line(beamGeo,beamMat);scene.add(beam);
    let beamProg=0,beamActive=false,beamIdx=0;
    function fireBeam(i){beamIdx=i;beamProg=0;beamActive=true;beamMat.color.setHex(agentMeshes[i].hex);}

    const labelsDiv=document.getElementById('agent-labels');
    const labelEls=AGENTS.map(ag=>{
      const d=document.createElement('div');d.className='agent-label';
      d.innerHTML='<div class="agent-dot" style="background:'+ag.color+';box-shadow:0 0 6px '+ag.color+'"></div>'
        +'<span class="agent-name" style="color:'+ag.color+'80">'+ag.name+'</span>'
        +'<span class="agent-spec">'+ag.spec+'</span>';
      labelsDiv.appendChild(d);return d;
    });

    // ── Background ────────────────────────────────────────────────────
    const bgCanvas=document.getElementById('bg-canvas');
    const bgCtx=bgCanvas.getContext('2d');
    let stars=[],dust=[];
    function initBg(){
      bgCanvas.width=window.innerWidth;bgCanvas.height=window.innerHeight;
      stars=Array.from({length:280},()=>({x:Math.random()*bgCanvas.width,y:Math.random()*bgCanvas.height,r:Math.random()<.65?.4:Math.random()*1+.35,ph:Math.random()*Math.PI*2,sp:.003+Math.random()*.007,base:.12+Math.random()*.45}));
      dust=Array.from({length:50},()=>({x:Math.random()*bgCanvas.width,y:Math.random()*bgCanvas.height,r:Math.random()*1.2+.4,vx:(Math.random()-.5)*.06,vy:(Math.random()-.5)*.06,o:Math.random()*.1+.02}));
    }
    initBg();
    let bgTime=0,nebulaH=190,nebulaL=22,nebulaHT=190,nebulaLT=22;
    function drawBg(){
      bgTime+=.007;const W=bgCanvas.width,H=bgCanvas.height;
      bgCtx.fillStyle='#030307';bgCtx.fillRect(0,0,W,H);
      nebulaH+=(nebulaHT-nebulaH)*.025;nebulaL+=(nebulaLT-nebulaL)*.025;
      const cx=W/2,cy=H/2;
      const g1=bgCtx.createRadialGradient(cx,cy,0,cx,cy,W*.42);
      g1.addColorStop(0,'hsla('+nebulaH+',60%,'+nebulaL+'%,.20)');
      g1.addColorStop(.5,'hsla('+(nebulaH+20)+',40%,12%,.08)');
      g1.addColorStop(1,'transparent');
      bgCtx.fillStyle=g1;bgCtx.fillRect(0,0,W,H);
      stars.forEach(s=>{const o=s.base+Math.sin(bgTime*s.sp*60+s.ph)*.25;bgCtx.beginPath();bgCtx.arc(s.x,s.y,s.r,0,Math.PI*2);bgCtx.fillStyle='rgba(170,210,240,'+Math.max(0,Math.min(1,o))+')';bgCtx.fill();});
      dust.forEach(d=>{d.x+=d.vx;d.y+=d.vy;if(d.x<0)d.x=W;if(d.x>W)d.x=0;if(d.y<0)d.y=H;if(d.y>H)d.y=0;bgCtx.beginPath();bgCtx.arc(d.x,d.y,d.r,0,Math.PI*2);bgCtx.fillStyle='rgba(0,170,210,'+d.o+')';bgCtx.fill();});
      const vig=bgCtx.createRadialGradient(cx,cy,W*.25,cx,cy,W*.8);vig.addColorStop(0,'transparent');vig.addColorStop(1,'rgba(3,3,7,.7)');bgCtx.fillStyle=vig;bgCtx.fillRect(0,0,W,H);
    }

    // ── States ─────────────────────────────────────────────────────────
    const STATES={
      idle:      {wC:0x00d4ff,wO:.28,fO:.13,h1:.10, h2:.048,h3:.022,amp:.18,sp:.45,ry:.0005,rx:.00012,nh:190,nl:22},
      listening: {wC:0xffaa00,wO:.55,fO:.20,h1:.24, h2:.12, h3:.055,amp:.32,sp:1.2, ry:.0018,rx:.00060,nh:42, nl:28},
      processing:{wC:0x4488ff,wO:.45,fO:.16,h1:.18, h2:.09, h3:.040,amp:.40,sp:2.2, ry:.0040,rx:.00140,nh:220,nl:24},
      speaking:  {wC:0x00ffcc,wO:.62,fO:.22,h1:.28, h2:.14, h3:.065,amp:.50,sp:3.0, ry:.0028,rx:.00095,nh:172,nl:30},
      error:     {wC:0xff4444,wO:.28,fO:.08,h1:.065,h2:.032,h3:.014,amp:.08,sp:.20, ry:.0001,rx:.00003,nh:0,  nl:18},
    };
    let csn='idle',cs={...STATES.idle},ts={...STATES.idle};
    const wColObj=new THREE.Color(0x00d4ff),wColTgt=new THREE.Color(0x00d4ff);
    function ease(c,t,s=.05){return c+(t-c)*s;}
    function setState(name){
      if(!STATES[name])return;csn=name;ts={...STATES[name]};
      wColTgt.setHex(ts.wC);nebulaHT=ts.nh;nebulaLT=ts.nl;
      stateEl.textContent={idle:'Standing by',listening:'Listening&#8230;',processing:'Processing&#8230;',speaking:'Speaking',error:'Error'}[name]||name;
    }
    let activeId='atlas';
    function setActiveAgent(id){
      activeId=id;
      labelEls.forEach((el,i)=>el.classList.toggle('active-agent',AGENTS[i].id===id));
    }
    function detectAgent(t){
      const s=t.toLowerCase();
      if(s.includes('onboard')||s.includes('restaurant')||s.includes('atlas'))return'atlas';
      if(s.includes('support')||s.includes('customer')||s.includes('relay'))return'relay';
      if(s.includes('driver')||s.includes('route')||s.includes('order')||s.includes('flux'))return'flux';
      if(s.includes('social')||s.includes('market')||s.includes('content')||s.includes('prism'))return'prism';
      if(s.includes('compet')||s.includes('intel')||s.includes('scout'))return'scout';
      return'atlas';
    }

    // ── Animation loop ─────────────────────────────────────────────────
    let time=0;
    const posData=orbGeo.attributes.position;
    function animate(){
      requestAnimationFrame(animate);time+=.016;drawBg();
      cs.wO=ease(cs.wO,ts.wO,.04);cs.fO=ease(cs.fO,ts.fO,.04);
      cs.h1=ease(cs.h1,ts.h1,.04);cs.h2=ease(cs.h2,ts.h2,.04);cs.h3=ease(cs.h3,ts.h3,.04);
      cs.amp=ease(cs.amp,ts.amp,.04);cs.sp=ease(cs.sp,ts.sp,.04);
      cs.ry=ease(cs.ry,ts.ry,.04);cs.rx=ease(cs.rx,ts.rx,.04);
      wColObj.lerp(wColTgt,.05);
      wireMat.opacity=cs.wO;wireMat.color.copy(wColObj);
      fillMat.opacity=cs.fO;
      halo1.material.opacity=cs.h1;halo1.material.color.copy(wColObj);
      halo2.material.opacity=cs.h2;halo3.material.opacity=cs.h3;
      ptLight.color.copy(wColObj);ptLight.intensity=cs.h1*20;
      const pa=posData.array,t2=time*cs.sp;
      for(let i=0;i<vertCount;i++){
        const ox=origPos[i*3],oy=origPos[i*3+1],oz=origPos[i*3+2];
        const n1=simplex.noise3D(ox*1.4+t2*.3,oy*1.4+t2*.2,oz*1.4+t2*.4);
        const n2=simplex.noise3D(ox*2.8+t2*.5,oy*2.8+t2*.4,oz*2.8+t2*.6)*.5;
        const n3=simplex.noise3D(ox*5.5+t2*.8,oy*5.5+t2*.7,oz*5.5+t2*.9)*.25;
        const r=1+((n1+n2+n3)/1.75)*cs.amp;
        pa[i*3]=ox*r;pa[i*3+1]=oy*r;pa[i*3+2]=oz*r;
      }
      posData.needsUpdate=true;orbGeo.computeVertexNormals();wireGeo.attributes.position.needsUpdate=true;
      fillMesh.rotation.y+=cs.ry;fillMesh.rotation.x+=cs.rx;
      wireObj.rotation.y=fillMesh.rotation.y;wireObj.rotation.x=fillMesh.rotation.x;
      halo1.rotation.y=-time*.001;halo2.rotation.y=time*.0008;
      lineGroup.clear();
      const lm=new THREE.LineBasicMaterial({color:wColObj.getHex(),transparent:true,opacity:.07});
      agentMeshes.forEach((ag,i)=>{
        ag.angle+=ag.speed*.003;
        const x=Math.cos(ag.angle)*ag.orbitR;
        const z=Math.sin(ag.angle)*ag.orbitR*Math.cos(ag.tilt);
        const y=Math.sin(ag.angle)*ag.orbitR*Math.sin(ag.tilt)*.4;
        ag.mesh.position.set(x,y,z);
        const isA=ag.id===activeId;
        ag.mesh.scale.setScalar(isA?1+Math.sin(time*5)*.6:1+Math.sin(time*2+i)*.15);
        ag.gm.opacity=isA?.5+Math.sin(time*5)*.2:.22;
        const lg=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0,0,0),new THREE.Vector3(x,y,z)]);
        lineGroup.add(new THREE.Line(lg,lm));
        const v=new THREE.Vector3(x,y,z).project(camera);
        const sx=(v.x*.5+.5)*window.innerWidth,sy=(-v.y*.5+.5)*window.innerHeight;
        const lel=labelEls[i];
        if(v.z<1){const a=Math.max(0,Math.min(1,1-Math.max(0,v.z)*2));lel.style.left=sx+'px';lel.style.top=sy+'px';lel.style.opacity=a.toFixed(3);lel.classList.add('visible');}
        else{lel.style.opacity='0';}
      });
      if(beamActive){
        beamProg+=.025;
        const end=agentMeshes[beamIdx].mesh.position.clone().multiplyScalar(Math.min(beamProg,1));
        beam.geometry.setFromPoints([new THREE.Vector3(0,0,0),end]);
        beam.geometry.attributes.position.needsUpdate=true;
        beamMat.opacity=beamProg<.5?beamProg*2*.7:(1-beamProg)*2*.7;
        if(beamProg>=1){beamActive=false;beamMat.opacity=0;}
      }
      renderer.render(scene,camera);
    }
    animate();

    window.addEventListener('resize',()=>{
      renderer.setSize(window.innerWidth,window.innerHeight,false);
      camera.aspect=window.innerWidth/window.innerHeight;camera.updateProjectionMatrix();initBg();
    });

    // ── iOS-safe audio (Trillion pattern) ──────────────────────────────
    const audioEl  = document.getElementById('tts-player');
    let audioCtx   = null;
    let audioQueue = [];
    let audioPlay  = false;
    let unlocked   = false;

    function unlockAudio(){
      if(unlocked)return;
      unlocked=true;
      audioEl.play().then(()=>audioEl.pause()).catch(()=>{});
      try{
        audioCtx=new(window.AudioContext||window.webkitAudioContext)();
        if(audioCtx.state==='suspended')audioCtx.resume();
      }catch(e){}
    }
    document.addEventListener('touchstart',unlockAudio,{once:true});

    function playNext(){
      if(!audioQueue.length){audioPlay=false;setSpeaking(false);return;}
      audioPlay=true;
      const item=audioQueue.shift();
      setActiveAgent(item.agentId);
      setSpeaking(true,item.agentId);
      const blob=new Blob([item.bytes],{type:'audio/mpeg'});
      const url=URL.createObjectURL(blob);
      audioEl.src=url;
      audioEl.onended=()=>{URL.revokeObjectURL(url);setTimeout(playNext,380);};
      audioEl.onerror=()=>{URL.revokeObjectURL(url);setTimeout(playNext,200);};
      const p=audioEl.play();
      if(p)p.catch(e=>{console.warn('play:',e);playNext();});
    }

    async function fetchAudio(text,agentId){
      try{
        const res=await fetch(window.location.origin+'/speak',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,agent_id:agentId||'orion'})});
        if(!res.ok)return;
        const bytes=await res.arrayBuffer();
        audioQueue.push({bytes,agentId});
      }catch(e){console.warn('fetchAudio:',e);}
    }

    // ── Chat & transcript ──────────────────────────────────────────────
    const transcriptEl=document.getElementById('transcript');
    const speakingEl=document.getElementById('speaking');
    const micBtn=document.getElementById('mic');
    const inputEl=document.getElementById('input');
    const sendBtn=document.getElementById('send');
    const history=[];
    let isRecording=false,hasMessages=false;
    let silenceTimer=null,accTx='',finalTx='';

    function showTranscript(){if(!hasMessages)return;centreEl.style.opacity='0';hintEl.style.opacity='0';}

    function addMsg(role,text,agent){
      hasMessages=true;showTranscript();
      const d=document.createElement('div');d.className='tmsg '+role;
      if(role==='orion'){
        const an=agent?(agent.charAt(0).toUpperCase()+agent.slice(1)):'Atlas';
        d.innerHTML='<span class="tmeta">Orion &middot; '+an+'</span>'+text;
        setActiveAgent(agent||'atlas');
        const idx=AGENTS.findIndex(a=>a.id===(agent||'atlas'));
        if(idx>=0)fireBeam(idx);
      }else if(role==='search'){
        d.innerHTML='<span class="tmeta">Searching</span>'+text;
      }else{
        d.innerHTML='<span class="tmeta">You</span>'+text;
      }
      transcriptEl.appendChild(d);transcriptEl.scrollTop=transcriptEl.scrollHeight;
    }

    const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
    const rec=SR?new SR():null;
    if(rec){
      rec.lang='en-GB';rec.continuous=true;rec.interimResults=true;
      rec.onstart=()=>{isRecording=true;accTx='';finalTx='';micBtn.classList.add('recording');micBtn.textContent='⏹️';setState('listening');centreEl.style.opacity='.3';hintEl.style.opacity='0';};
      rec.onresult=e=>{
        let interim='';finalTx='';
        for(let i=0;i<e.results.length;i++){
          if(e.results[i].isFinal)finalTx+=e.results[i][0].transcript+' ';
          else interim+=e.results[i][0].transcript;
        }
        accTx=(finalTx+interim).trim();
        if(accTx)centreLabel.textContent=accTx.length>40?'&#8230;'+accTx.slice(-40):accTx;
        clearTimeout(silenceTimer);
        if(finalTx.trim())silenceTimer=setTimeout(()=>{if(isRecording&&accTx.trim()){const t=accTx.trim();stopRec();sendMsg(t,true);}},2500);
      };
      rec.onerror=e=>{if(e.error==='no-speech')return;stopRec();setState('error');setTimeout(()=>setState('idle'),2000);};
      rec.onend=()=>{if(isRecording)try{rec.start();}catch(e){stopRec();}};
    }

    function stopRec(){
      isRecording=false;clearTimeout(silenceTimer);
      micBtn.classList.remove('recording');micBtn.textContent='🎙️';
      centreLabel.textContent='Tap to speak';
      if(csn==='listening')setState('idle');
      if(!hasMessages){centreEl.style.opacity='1';hintEl.style.opacity='1';}
    }

    function setSpeaking(v,agentId){
      speakingEl.style.display=v?'flex':'none';
      setState(v?'speaking':'idle');
      if(v&&agentId)setActiveAgent(agentId);
    }

    micBtn.addEventListener('click',()=>{
      unlockAudio();
      if(!rec){addMsg('orion','Voice requires Chrome or Safari.','relay');return;}
      if(isRecording){const t=accTx.trim();rec.stop();stopRec();if(t)sendMsg(t,true);}
      else{audioEl.pause();audioEl.src='';audioQueue=[];audioPlay=false;setSpeaking(false);accTx='';finalTx='';rec.start();}
    });

    async function sendMsg(text,isVoice=false){
      if(!text.trim())return;
      audioEl.pause();audioEl.src='';audioQueue=[];audioPlay=false;setSpeaking(false);
      inputEl.value='';sendBtn.disabled=true;
      addMsg('user',text);history.push({role:'user',content:text});
      setState('processing');
      try{
        const res=await fetch(window.location.origin+'/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({history,voice:true})});
        const data=await res.json();
        if(data.searched)addMsg('search',data.searched);
        const turns=data.turns||[];
        if(!turns.length){setState('idle');sendBtn.disabled=false;return;}
        const fullReply=turns.map(t=>t.text).join(' ');
        history.push({role:'assistant',content:fullReply});
        turns.forEach(t=>addMsg('orion',t.text,t.agent));
        await Promise.all(turns.map(t=>fetchAudio(t.text,t.agent)));
        if(audioQueue.length)playNext();
      }catch(e){
        setState('error');addMsg('orion','Connection error. Please retry.','relay');
        setTimeout(()=>setState('idle'),2000);
      }
      sendBtn.disabled=false;
    }

    sendBtn.addEventListener('click',()=>{unlockAudio();sendMsg(inputEl.value);});
    inputEl.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMsg(inputEl.value);}});

    setState('idle');

    // ── Revenue celebrations ──────────────────────────────────────────
    const celOverlay=document.getElementById('cel-overlay');
    const celFlash=document.getElementById('cel-flash');
    const celAmount=document.getElementById('cel-amount');
    const celBadge=document.getElementById('cel-badge');
    const celCanvas=document.getElementById('cel-canvas');
    const celCtx=celCanvas?celCanvas.getContext('2d'):null;
    let celActive=false,celQueue=[];
    let seenCelIds=new Set();
    try{const s=localStorage.getItem('orion_cel_seen');if(s)JSON.parse(s).forEach(id=>seenCelIds.add(id));}catch(e){}
    function saveSeen(){try{localStorage.setItem('orion_cel_seen',JSON.stringify([...seenCelIds].slice(-200)));}catch(e){}}

    const TIERS={
      small: {particles:35, size:[3,6],  dur:1800,fontSize:'42px',badge:'Payment received'},
      medium:{particles:80, size:[4,9],  dur:2600,fontSize:'58px',badge:'Revenue in'},
      large: {particles:160,size:[5,13], dur:3400,fontSize:'72px',badge:'Big sale'},
    };
    let particles=[];

    function spawnParticles(tier){
      const cfg=TIERS[tier];const W=celCanvas.width,H=celCanvas.height;const cx=W/2,cy=H/2;
      particles=[];
      for(let i=0;i<cfg.particles;i++){
        const angle=Math.random()*Math.PI*2;
        const speed=2+Math.random()*(tier==='large'?8:tier==='medium'?6:4);
        const size=cfg.size[0]+Math.random()*(cfg.size[1]-cfg.size[0]);
        particles.push({x:cx,y:cy,vx:Math.cos(angle)*speed,vy:Math.sin(angle)*speed-2,size,hue:35+Math.random()*30,alpha:1,decay:.012+Math.random()*.015,gravity:.12+Math.random()*.08});
      }
    }

    function animateParticles(){
      if(!celCtx||!particles.length)return;
      celCtx.clearRect(0,0,celCanvas.width,celCanvas.height);
      let alive=false;
      particles.forEach(p=>{
        if(p.alpha<=0)return;alive=true;
        p.x+=p.vx;p.y+=p.vy;p.vy+=p.gravity;p.alpha-=p.decay;
        celCtx.save();celCtx.globalAlpha=Math.max(0,p.alpha);
        celCtx.fillStyle='hsl('+p.hue+',95%,65%)';celCtx.shadowColor='hsl('+p.hue+',95%,65%)';celCtx.shadowBlur=p.size*2;
        celCtx.beginPath();celCtx.arc(p.x,p.y,p.size,0,Math.PI*2);celCtx.fill();celCtx.restore();
      });
      if(alive)requestAnimationFrame(animateParticles);else celCtx.clearRect(0,0,celCanvas.width,celCanvas.height);
    }

    function addShockRings(tier){
      const count=tier==='large'?3:tier==='medium'?2:1;
      const sz=tier==='large'?'80vw':'60vw';
      for(let i=0;i<count;i++){
        setTimeout(()=>{
          const ring=document.createElement('div');ring.className='shock-ring';
          ring.style.width=sz;ring.style.height=sz;ring.style.animationDelay='0s';
          celOverlay.appendChild(ring);setTimeout(()=>ring.remove(),1500);
        },i*220);
      }
    }

    function orbCelebrate(tier){
      const saved={wC:ts.wC,wO:ts.wO,h1:ts.h1,h2:ts.h2,h3:ts.h3};
      const intensity={small:1,medium:1.4,large:2}[tier];
      ts.wC=0xffcc00;ts.wO=Math.min(.95,.65*intensity);ts.h1=Math.min(.6,.35*intensity);ts.h2=Math.min(.4,.20*intensity);ts.h3=Math.min(.25,.12*intensity);
      cs.amp=.55*intensity;cs.sp=3.5;
      setTimeout(()=>{ts.wC=saved.wC;ts.wO=saved.wO;ts.h1=saved.h1;ts.h2=saved.h2;ts.h3=saved.h3;},TIERS[tier].dur);
    }

    async function runCelebration(cel){
      if(celActive){celQueue.push(cel);return;}
      celActive=true;
      const tier=cel.tier||'small';const cfg=TIERS[tier];
      celCanvas.width=window.innerWidth;celCanvas.height=window.innerHeight;
      celOverlay.classList.add('active');
      celFlash.className='';void celFlash.offsetWidth;celFlash.className='pop';
      addShockRings(tier);
      celAmount.style.fontSize=cfg.fontSize;celAmount.textContent='+'+cel.symbol+cel.amount_f;
      celAmount.className='';void celAmount.offsetWidth;celAmount.className='show';
      celBadge.textContent=cfg.badge;celBadge.className='';void celBadge.offsetWidth;celBadge.className='show';
      spawnParticles(tier);animateParticles();orbCelebrate(tier);
      if(cel.message){await fetchAudio(cel.message,'prism');if(audioQueue.length&&!audioPlay)playNext();}
      setTimeout(()=>{
        celOverlay.classList.remove('active');celFlash.className='';celAmount.className='';celBadge.className='';
        particles=[];celActive=false;
        if(celQueue.length)setTimeout(()=>runCelebration(celQueue.shift()),600);
      },cfg.dur+400);
    }

    async function pollCelebrations(){
      try{
        const res=await fetch(window.location.origin+'/celebrations/pending');
        const data=await res.json();
        const cels=(data.celebrations||[]).filter(c=>!seenCelIds.has(c.id));
        if(!cels.length)return;
        cels.forEach(c=>seenCelIds.add(c.id));saveSeen();
        if(cels.length>1){runCelebration(cels[0]);cels.slice(1).forEach(c=>celQueue.push({...c,message:null}));}
        else runCelebration(cels[0]);
      }catch(e){}
    }
    pollCelebrations();
    setInterval(pollCelebrations,30000);

  })();
  </script>
</body>
</html>"""


# ── Real Stripe data tools ───────────────────────────────────────────────────
def stripe_request(path: str, params: dict = None) -> dict:
    """Make an authenticated request to the Stripe API."""
    if not STRIPE_SECRET_KEY:
        return {"error": "STRIPE_SECRET_KEY not set"}
    try:
        r = requests.get(
            f"https://api.stripe.com/v1/{path}",
            auth=(STRIPE_SECRET_KEY, ""),
            params=params or {},
            timeout=10,
        )
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def get_stripe_revenue() -> str:
    """Get real revenue figures from Stripe for today, this week, this month."""
    import calendar
    now   = datetime.utcnow()
    # Timestamps
    today_start = int(datetime(now.year, now.month, now.day).timestamp())
    week_start  = today_start - (now.weekday() * 86400)
    month_start = int(datetime(now.year, now.month, 1).timestamp())

    def sum_charges(since: int) -> tuple:
        total = 0; count = 0
        has_more = True; last_id = None
        while has_more:
            params = {"limit": 100, "created[gte]": since, "expand[]": "data.payment_intent"}
            if last_id:
                params["starting_after"] = last_id
            data = stripe_request("charges", params)
            if "error" in data:
                return 0, 0, data["error"]
            charges = data.get("data", [])
            for c in charges:
                if c.get("status") == "succeeded" and not c.get("refunded"):
                    total += c.get("amount", 0)
                    count += 1
            has_more = data.get("has_more", False)
            if charges:
                last_id = charges[-1]["id"]
            else:
                break
        return total, count, None

    today_amt,  today_cnt,  e1 = sum_charges(today_start)
    week_amt,   week_cnt,   e2 = sum_charges(week_start)
    month_amt,  month_cnt,  e3 = sum_charges(month_start)

    if e1:
        return f"Stripe error: {e1}"

    sym = "£"  # DirectOrder is London-based
    return (
        f"Today: {sym}{today_amt/100:.2f} from {today_cnt} payment{'s' if today_cnt != 1 else ''}. "
        f"This week: {sym}{week_amt/100:.2f} from {week_cnt} payments. "
        f"This month: {sym}{month_amt/100:.2f} from {month_cnt} payments."
    )

def get_recent_payments(limit: int = 10) -> str:
    """Get the most recent successful payments from Stripe."""
    data = stripe_request("charges", {"limit": limit, "expand[]": "data.payment_intent"})
    if "error" in data:
        return f"Stripe error: {data['error']}"
    charges = data.get("data", [])
    if not charges:
        return "No recent payments found."
    lines = []
    for c in charges:
        amt    = c.get("amount", 0) / 100
        status = c.get("status", "unknown")
        ts     = datetime.utcfromtimestamp(c.get("created", 0)).strftime("%d %b %H:%M")
        desc   = c.get("description") or c.get("metadata", {}).get("restaurant_name") or "Payment"
        cur    = c.get("currency", "gbp").upper()
        sym    = {"GBP":"£","USD":"$","EUR":"€"}.get(cur, cur+" ")
        lines.append(f"{ts} — {sym}{amt:.2f} — {status} — {desc}")
    return "\n".join(lines)

def get_failed_payments() -> str:
    """Get recent failed payment attempts from Stripe."""
    data = stripe_request("charges", {"limit": 25})
    if "error" in data:
        return f"Stripe error: {data['error']}"
    charges  = data.get("data", [])
    failed   = [c for c in charges if c.get("status") in ("failed",)]
    if not failed:
        return "No failed payments in recent history. All good."
    lines = []
    for c in failed:
        amt    = c.get("amount", 0) / 100
        ts     = datetime.utcfromtimestamp(c.get("created", 0)).strftime("%d %b %H:%M")
        reason = c.get("failure_message") or c.get("outcome", {}).get("seller_message") or "Unknown reason"
        lines.append(f"{ts} — £{amt:.2f} failed — {reason}")
    return "\n".join(lines)

def get_stripe_balance() -> str:
    """Get current Stripe account balance."""
    data = stripe_request("balance")
    if "error" in data:
        return f"Stripe error: {data['error']}"
    available = data.get("available", [])
    pending   = data.get("pending", [])
    parts = []
    for a in available:
        sym = {"gbp":"£","usd":"$","eur":"€"}.get(a["currency"], a["currency"].upper()+" ")
        parts.append(f"Available: {sym}{a['amount']/100:.2f}")
    for p in pending:
        sym = {"gbp":"£","usd":"$","eur":"€"}.get(p["currency"], p["currency"].upper()+" ")
        parts.append(f"Pending: {sym}{p['amount']/100:.2f}")
    return " | ".join(parts) if parts else "Balance unavailable"

# ── Helpers ───────────────────────────────────────────────────────────────────
def do_search(query):
    if not BRAVE_API_KEY: return "Search unavailable."
    try:
        r = requests.get("https://api.search.brave.com/res/v1/web/search",
            headers={"Accept":"application/json","Accept-Encoding":"gzip","X-Subscription-Token":BRAVE_API_KEY},
            params={"q":query,"count":5},timeout=10)
        results = r.json().get("web",{}).get("results",[])
        if not results: return "No results found."
        return "\n".join(f"{x['title']}: {x.get('description','')} ({x['url']})" for x in results[:5])
    except Exception as e:
        return f"Search failed: {e}"

def verify_sig(payload, header):
    if not HMAC_SECRET: return True
    try:
        parts  = dict(p.split("=",1) for p in header.split(","))
        ts_val = parts.get("t",""); v1 = parts.get("v1","")
        signed = f"{ts_val}.{payload.decode()}"
        exp    = hmac.new(HMAC_SECRET.encode(),signed.encode(),hashlib.sha256).hexdigest()
        if abs(time.time()-int(ts_val))>300: return False
        return hmac.compare_digest(exp,v1)
    except: return False


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    mem = load_memory()
    return jsonify({"status":"Orion is online","time":datetime.utcnow().isoformat(),
                    "session_count":mem.get("session_count",0),"facts":len(mem.get("facts",[]))})

@app.route("/chat", methods=["GET"])
def chat_page():
    return Response(CHAT_PAGE, mimetype="text/html")

@app.route("/chat", methods=["POST"])
def chat_api():
    if not ANTHROPIC_API_KEY:
        return jsonify({"turns":[{"agent":"orion","text":"Anthropic API key not set."}]})
    try:
        data    = request.get_json()
        bh      = data.get("history",[])
        mem     = load_memory()
        mem["session_count"] = mem.get("session_count",0)+1
        mb      = build_memory_block(mem)
        sysp    = BASE_SYSTEM_PROMPT + (f"\n\n--- MEMORY ---\n{mb}\n--- END MEMORY ---" if mb else "")
        msgs    = bh if bh else mem.get("history",[])[-20:]
        client  = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        sq      = None

        while True:
            resp     = client.messages.create(model="claude-sonnet-4-6",max_tokens=1200,system=sysp,tools=TOOLS,messages=msgs)
            tool_uses= [b for b in resp.content if b.type=="tool_use"]
            if not tool_uses:
                raw = next((b.text for b in resp.content if hasattr(b,"text")),"{}"); break
            tool_results=[]
            for tu in tool_uses:
                if tu.name=="search_web":
                    sq=tu.input.get("query",""); result=do_search(sq)
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
                elif tu.name=="remember_fact":
                    fact=tu.input.get("fact","")
                    if fact: mem["facts"].append({"fact":fact,"ts":datetime.utcnow().isoformat()})
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":"Stored."})
                elif tu.name=="get_stripe_revenue":
                    result=get_stripe_revenue()
                    logger.info("Stripe revenue: %s", result)
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
                elif tu.name=="get_recent_payments":
                    lim=tu.input.get("limit",10)
                    result=get_recent_payments(lim)
                    logger.info("Recent payments fetched")
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
                elif tu.name=="get_failed_payments":
                    result=get_failed_payments()
                    logger.info("Failed payments: %s", result)
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
                elif tu.name=="get_stripe_balance":
                    result=get_stripe_balance()
                    logger.info("Stripe balance: %s", result)
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
            msgs.append({"role":"assistant","content":resp.content})
            msgs.append({"role":"user","content":tool_results})

        try:
            cr = raw.strip()
            if cr.startswith("```"): cr="\n".join(cr.split("\n")[1:])
            if cr.endswith("```"):   cr="\n".join(cr.split("\n")[:-1])
            turns = json.loads(cr.strip()).get("turns",[])
            if not turns: raise ValueError
        except:
            turns = [{"agent":"orion","text":raw}]

        full = " ".join(t["text"] for t in turns)
        msgs.append({"role":"assistant","content":full})
        mem["history"] = [m for m in msgs if isinstance(m.get("content"),str)]
        extract_facts(full,mem); save_memory(mem)
        return jsonify({"turns":turns,"searched":sq})
    except Exception as e:
        logger.error("Chat error: %s",e)
        return jsonify({"turns":[{"agent":"orion","text":f"Error: {str(e)}"}]})

@app.route("/speak", methods=["POST"])
def speak():
    if not ELEVENLABS_API_KEY: return Response(status=503)
    try:
        data     = request.get_json()
        text     = data.get("text","")[:2000]
        agent_id = data.get("agent_id","orion")
        voice_id = AGENT_VOICES.get(agent_id,AGENT_VOICES["orion"])
        r = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={"xi-api-key":ELEVENLABS_API_KEY,"Content-Type":"application/json"},
            json={"text":text,"model_id":"eleven_turbo_v2","voice_settings":{"stability":.5,"similarity_boost":.75}},
            timeout=30)
        return Response(r.content, mimetype="audio/mpeg")
    except Exception as e:
        logger.error("Speak error: %s",e); return Response(status=500)

@app.route("/hooks/directorder", methods=["POST"])
def directorder_webhook():
    sig = request.headers.get("X-Orion-Signature","")
    if not verify_sig(request.data,sig): return jsonify({"error":"Invalid signature"}),401
    payload = request.get_json()
    event_type = payload.get("type","unknown")
    logger.info("Event: %s",event_type)
    return jsonify({"status":"received","event":event_type,"timestamp":datetime.utcnow().isoformat()})

@app.route("/memory")
def view_memory(): return jsonify(load_memory())

@app.route("/memory/clear", methods=["POST"])
def clear_memory():
    save_memory({"history":[],"facts":[],"session_count":0})
    return jsonify({"status":"Memory cleared."})

@app.route("/stripe/webhook", methods=["POST"])
def stripe_webhook():
    payload    = request.data
    sig_header = request.headers.get("Stripe-Signature","")
    if STRIPE_WEBHOOK_SECRET:
        try:
            import hmac as _h, hashlib as _hs
            parts={}
            for item in sig_header.split(","):
                k,v=item.split("=",1); parts.setdefault(k,[]).append(v)
            ts   =parts.get("t",["0"])[0]; sigs=parts.get("v1",[])
            exp  =_h.new(STRIPE_WEBHOOK_SECRET.encode(),f"{ts}.{payload.decode()}".encode(),_hs.sha256).hexdigest()
            if not any(_h.compare_digest(exp,s) for s in sigs):
                return jsonify({"error":"Invalid signature"}),400
            if abs(time.time()-int(ts))>300:
                return jsonify({"error":"Timestamp too old"}),400
        except Exception as e:
            logger.error("Stripe sig: %s",e); return jsonify({"error":"Sig error"}),400
    try:
        event = request.get_json(force=True)
    except:
        return jsonify({"error":"Bad JSON"}),400
    if event.get("type")=="payment_intent.succeeded":
        pi         = event.get("data",{}).get("object",{})
        payment_id = pi.get("id","")
        amount     = pi.get("amount_received",pi.get("amount",0))
        currency   = pi.get("currency","gbp")
        if pi.get("status")=="succeeded" and amount>0 and payment_id and payment_id not in CELEBRATED_IDS:
            CELEBRATED_IDS.add(payment_id); _prune_celebrations()
            meta  = pi.get("metadata",{})
            label = meta.get("customer_name") or meta.get("restaurant_name") or pi.get("description") or "Customer"
            cel   = make_celebration(payment_id,amount,currency,label)
            CELEBRATION_STORE[payment_id] = cel
            logger.info("Celebration queued: %s %s%.2f",payment_id,cel["symbol"],amount/100)
    return jsonify({"received":True})

@app.route("/celebrations/pending")
def celebrations_pending():
    _prune_celebrations()
    unseen = sorted([v for v in CELEBRATION_STORE.values() if not v["seen"]],key=lambda x:x["ts"],reverse=True)[:5]
    for c in unseen: CELEBRATION_STORE[c["payment_id"]]["seen"]=True
    return jsonify({"celebrations":unseen})

@app.route("/celebrations/test", methods=["POST"])
def celebrations_test():
    data   = request.get_json() or {}
    amount = data.get("amount",9999)
    label  = data.get("label","Test Customer")
    tid    = f"test_{int(time.time())}"
    cel    = make_celebration(tid,amount,"gbp",label)
    cel["seen"]=False; CELEBRATION_STORE[tid]=cel
    return jsonify({"queued":cel})

if __name__ == "__main__":
    port = int(os.environ.get("PORT",8080))
    app.run(host="0.0.0.0",port=port)
