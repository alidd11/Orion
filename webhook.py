"""
webhook.py — Orion · DirectOrder AI Board
Clean rewrite: no external JS dependencies, pure CSS orb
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

HMAC_SECRET           = os.environ.get("ORION_HMAC_SECRET", "")
ANTHROPIC_API_KEY     = os.environ.get("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY    = os.environ.get("ELEVENLABS_API_KEY", "")
BRAVE_API_KEY         = os.environ.get("BRAVE_API_KEY", "")
STRIPE_WEBHOOK_SECRET = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
STRIPE_SECRET_KEY     = os.environ.get("STRIPE_SECRET_KEY", "")
LOVABLE_INBOUND_URL   = os.environ.get("LOVABLE_INBOUND_URL", "")
DEEPGRAM_API_KEY      = os.environ.get("DEEPGRAM_API_KEY", "")

AGENT_VOICES = {
    "orion": "onwK4e9ZLuTAKqWW03F9",
    "atlas": "JBFqnCBsd6RMkjVDRZzb",
    "relay": "Xb7hH8MSUJpSbSDYk0k2",
    "flux":  "nPczCjzI2devNBz1zQrb",
    "prism": "9BWtsMINqrJLrRacOk9x",
    "scout": "N2lVS1w4EtoT3dr4eOWO",
    "nova":  "pFZP5JQG7iQjIQuC4Bku",
    "forge": "bIHbv24MWmeRgasZH58o",
}

# ── Celebration store ─────────────────────────────────────────────────────────
CELEBRATION_STORE = OrderedDict()
CELEBRATED_IDS    = set()
CELEBRATION_TTL   = 86400
PENDING_EVENTS    = []
MAX_EVENTS        = 50

def _prune_celebrations():
    now = time.time()
    for k in [k for k, v in CELEBRATION_STORE.items() if now - v["ts"] > CELEBRATION_TTL]:
        del CELEBRATION_STORE[k]

def tier_payment(p):
    if p >= 50000: return "large"
    if p >= 5000:  return "medium"
    return "small"

def make_celebration(pid, amount, currency, label):
    sym  = {"gbp":"pound","usd":"$","eur":"euro"}.get(currency.lower(), currency.upper())
    af   = "{:.2f}".format(amount/100)
    tier = tier_payment(amount)
    msgs = {
        "small":  "Revenue in. " + sym + af + " just landed.",
        "medium": "Nice. " + sym + af + " just hit the account.",
        "large":  "Big one. " + sym + af + " — serious order.",
    }
    return {"id": str(_uuid.uuid4()), "payment_id": pid, "amount": amount,
            "currency": currency, "symbol": sym, "amount_f": af,
            "label": label, "tier": tier, "message": msgs[tier],
            "ts": time.time(), "seen": False}

def store_platform_event(event_type, data):
    PENDING_EVENTS.append({"type": event_type, "data": data,
                           "ts": datetime.utcnow().isoformat(), "seen": False})
    if len(PENDING_EVENTS) > MAX_EVENTS:
        PENDING_EVENTS.pop(0)

def build_event_context():
    unseen = [e for e in PENDING_EVENTS if not e["seen"]]
    if not unseen: return ""
    lines = ["Recent platform events:"]
    for e in unseen[-5:]:
        lines.append("  - " + e["type"] + ": " + str(e["data"])[:100])
        e["seen"] = True
    return "\n".join(lines)

# ── Memory ────────────────────────────────────────────────────────────────────
MEMORY_PATH = Path("/tmp/orion_memory.json")

def load_memory():
    try:
        if MEMORY_PATH.exists():
            return json.loads(MEMORY_PATH.read_text())
    except: pass
    return {"history": [], "facts": [], "session_count": 0}

def save_memory(mem):
    try:
        mem["history"] = mem["history"][-40:]
        mem["facts"]   = mem["facts"][-60:]
        MEMORY_PATH.write_text(json.dumps(mem, indent=2))
    except: pass

def extract_facts(reply, mem):
    signals = ["decided","agreed","confirmed","target","goal","launch",
               "onboard","revenue","plan","strategy","milestone","partnership","signed"]
    existing = {f["fact"][:60] for f in mem.get("facts", [])}
    added = 0
    for s in reply.replace(".", ".\n").split("\n"):
        s = s.strip()
        if (len(s) > 30 and any(sig in s.lower() for sig in signals)
                and s[:60] not in existing and added < 3):
            mem["facts"].append({"fact": s[:300], "ts": datetime.utcnow().isoformat()})
            existing.add(s[:60])
            added += 1
    if added: save_memory(mem)

def build_memory_block(mem):
    parts = []
    if mem.get("session_count", 0) > 0:
        parts.append("Session #" + str(mem["session_count"]) + " with the owner.")
    if mem.get("facts"):
        parts.append("Key facts:\n" + "\n".join("- " + f["fact"] for f in mem["facts"][-10:]))
    return "\n\n".join(parts)

# ── System prompt ─────────────────────────────────────────────────────────────
BASE_SYSTEM_PROMPT = """You are Orion, the AI operating system for DirectOrder.uk.

DirectOrder gives London restaurants full control: own drivers, own customer relationships, own margins. Platform includes customer app, driver app, POS, kitchen display, store dashboard, admin panel. Built in Lovable with Supabase. Launch city: London.

THE BOARD — seven senior specialists:

ATLAS — Head of Restaurant Partnerships. Sharp, ambitious, knows London restaurant scene. Talks specific neighbourhoods, specific Deliveroo pain points. Never vague about targets.

RELAY — Head of Customer Experience. Calm under pressure, forensic about complaints. Diplomatically brutal about product gaps.

FLUX — Head of Operations. Data-first, zero tolerance for inefficiency. Quotes specific metrics. Gets frustrated by anything unmeasurable.

PRISM — Head of Growth & Brand. Creative director meets growth hacker. Every restaurant win is a story. High energy, always strategic.

SCOUT — Head of Competitive Intelligence. Cold, precise. Only states confirmed intelligence. Watches Deliveroo, Uber Eats obsessively.

NOVA — Lead Frontend Engineer. Exacting, Lovable specialist. Pushes back on half-baked requests. Thinks in components and edge cases.

FORGE — Lead Backend Engineer. Pragmatic, blunt. Supabase expert. States technical debt plainly.

RESPONSE FORMAT — respond as 1-3 agents depending on question complexity:
- Simple question: 1 agent, 1-2 sentences
- Operational: 2 agents
- Strategic: 2-3 agents debating

Return ONLY this JSON, no markdown:
{"turns": [{"agent": "atlas", "text": "response"}, {"agent": "scout", "text": "response"}]}

PERSONALITY LOCK: These are senior executives, not assistants. Atlas never says great question. Flux always quotes numbers. Scout never speculates. Nova always flags edge cases. Forge never softens bad news.

TOOLS: Use get_stripe_revenue when asked about money. Use search_web for research. Never guess financial figures."""

TOOLS = [
    {"name": "search_web",
     "description": "Search the web for current information.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "remember_fact",
     "description": "Store an important fact for future sessions.",
     "input_schema": {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]}},
    {"name": "get_stripe_revenue",
     "description": "Get real revenue from Stripe. Call when asked about money, revenue, sales.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_stripe_balance",
     "description": "Get Stripe account balance.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_platform_events",
     "description": "Get recent platform events — orders, issues, complaints.",
     "input_schema": {"type": "object", "properties": {}}},
]

# ── Chat page ─────────────────────────────────────────────────────────────────
CHAT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover,user-scalable=no">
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

/* Background */
#bg{position:fixed;inset:0;z-index:0;background:radial-gradient(ellipse at 50% 60%,#001a2a 0%,#030307 70%)}
.star{position:absolute;border-radius:50%;background:#fff;animation:twinkle var(--d,3s) ease-in-out infinite}
@keyframes twinkle{0%,100%{opacity:var(--o,.3)}50%{opacity:1}}

/* Header */
#header{position:fixed;top:0;left:0;right:0;z-index:10;padding:20px 22px 0;display:flex;align-items:flex-start;justify-content:space-between;background:linear-gradient(180deg,rgba(3,3,7,.9) 0%,transparent 100%);pointer-events:none}
#logo{display:flex;align-items:center;gap:10px}
#pulse{width:6px;height:6px;border-radius:50%;background:#00d4ff;box-shadow:0 0 8px #00d4ff;animation:blink 2s ease-in-out infinite;flex-shrink:0}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
#logo-text{font-size:12px;font-weight:300;letter-spacing:.3em;color:#fff;text-transform:uppercase}
#logo-sub{font-size:7px;color:#1a3040;letter-spacing:.14em;margin-top:2px;text-transform:uppercase}
#header-right{text-align:right}
#clock{font-size:10px;color:#1a2e38;letter-spacing:.08em}
#state-txt{font-size:8px;letter-spacing:.2em;text-transform:uppercase;color:#00d4ff;margin-top:3px;opacity:.6;transition:all .5s}

/* CSS Orb — no Three.js needed */
#orb-wrap{position:fixed;top:50%;left:50%;transform:translate(-50%,-55%);z-index:2;pointer-events:none}
#orb{width:220px;height:220px;border-radius:50%;position:relative;transition:all 1s ease}
#orb-core{
  position:absolute;inset:0;border-radius:50%;
  background:radial-gradient(circle at 38% 35%,#004466,#001a2a 60%,#000d14);
  box-shadow:0 0 60px rgba(0,212,255,.25),0 0 120px rgba(0,212,255,.1),inset 0 0 40px rgba(0,100,150,.3);
  animation:orb-breathe 4s ease-in-out infinite;
}
@keyframes orb-breathe{
  0%,100%{box-shadow:0 0 60px rgba(0,212,255,.2),0 0 120px rgba(0,212,255,.08),inset 0 0 40px rgba(0,100,150,.3)}
  50%{box-shadow:0 0 80px rgba(0,212,255,.35),0 0 160px rgba(0,212,255,.15),inset 0 0 60px rgba(0,150,200,.4)}
}
/* Wireframe rings */
#orb-ring1,#orb-ring2,#orb-ring3{position:absolute;inset:0;border-radius:50%;border:1px solid rgba(0,212,255,.2)}
#orb-ring1{animation:spin1 12s linear infinite}
#orb-ring2{transform:rotateX(60deg);animation:spin2 16s linear infinite}
#orb-ring3{transform:rotateX(80deg) rotateZ(45deg);animation:spin3 20s linear infinite}
@keyframes spin1{to{transform:rotate(360deg)}}
@keyframes spin2{to{transform:rotateX(60deg) rotate(360deg)}}
@keyframes spin3{to{transform:rotateX(80deg) rotateZ(45deg) rotate(360deg)}}
/* Halo */
#orb-halo{position:absolute;inset:-20px;border-radius:50%;background:radial-gradient(circle,rgba(0,212,255,.08) 0%,transparent 70%);animation:halo-pulse 3s ease-in-out infinite}
@keyframes halo-pulse{0%,100%{opacity:.6;transform:scale(1)}50%{opacity:1;transform:scale(1.05)}}

/* Agent dots — pure CSS orbit */
.agent-dot{position:absolute;top:50%;left:50%;transform-origin:0 0}
.agent-node{
  width:8px;height:8px;border-radius:50%;
  position:absolute;transform:translate(-50%,-50%);
  box-shadow:0 0 10px currentColor;
  animation:node-pulse 2s ease-in-out infinite;
}
@keyframes node-pulse{0%,100%{transform:translate(-50%,-50%) scale(1)}50%{transform:translate(-50%,-50%) scale(1.5)}}
.agent-label-dot{
  position:absolute;font-size:7px;letter-spacing:.1em;text-transform:uppercase;
  white-space:nowrap;opacity:.5;font-weight:300;
  transform:translate(-50%,-50%);margin-top:12px;
}

/* State colours applied via class */
body.listening #orb-core{background:radial-gradient(circle at 38% 35%,#443300,#221800 60%,#110c00);box-shadow:0 0 80px rgba(255,170,0,.35),0 0 160px rgba(255,170,0,.15),inset 0 0 60px rgba(200,130,0,.4)}
body.listening #orb-ring1,body.listening #orb-ring2,body.listening #orb-ring3{border-color:rgba(255,170,0,.3)}
body.processing #orb-core{background:radial-gradient(circle at 38% 35%,#001144,#000820 60%,#000510);box-shadow:0 0 80px rgba(68,136,255,.35),0 0 160px rgba(68,136,255,.15),inset 0 0 60px rgba(50,100,200,.4)}
body.speaking #orb-core{background:radial-gradient(circle at 38% 35%,#004433,#001a14 60%,#000d0a);box-shadow:0 0 80px rgba(0,255,200,.35),0 0 160px rgba(0,255,200,.15),inset 0 0 60px rgba(0,180,140,.4);animation:orb-speak 0.5s ease-in-out infinite alternate}
@keyframes orb-speak{from{transform:scale(1)}to{transform:scale(1.03)}}

/* Centre label */
#centre-label{position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);z-index:5;font-size:9px;letter-spacing:.3em;color:#0f2530;text-transform:uppercase;font-weight:300;pointer-events:none;margin-top:130px}

/* Transcript */
#transcript-wrap{position:fixed;bottom:130px;left:0;right:0;z-index:8;max-height:32vh;overflow:hidden;pointer-events:none}
#transcript{max-height:32vh;overflow-y:auto;padding:0 22px 8px;display:flex;flex-direction:column;gap:10px;scrollbar-width:none}
.tmsg{font-size:13px;line-height:1.6;font-weight:300}
.tmsg.orion{color:#6ecfdf;padding-left:10px;border-left:1px solid #00d4ff18}
.tmsg.user{color:#9a7830;text-align:right;padding-right:10px;border-right:1px solid #f0a50018}
.tmsg.search{color:#1a3a45;font-size:10px;font-style:italic}
.tmeta{font-size:8px;letter-spacing:.12em;text-transform:uppercase;opacity:.28;margin-bottom:3px;display:block}

/* Bottom */
#bottom{position:fixed;bottom:0;left:0;right:0;z-index:10;background:linear-gradient(0deg,rgba(3,3,7,.97) 60%,transparent 100%);padding:0 0 28px}
#speaking-bar{display:none;padding:0 22px 8px;align-items:center;gap:8px;font-size:9px;letter-spacing:.2em;color:#00d4ff}
.wv{display:flex;gap:3px;align-items:center}
.wv span{width:2px;background:#00d4ff;border-radius:1px;animation:wv .7s ease-in-out infinite}
.wv span:nth-child(1){height:4px}.wv span:nth-child(2){height:10px;animation-delay:.1s}
.wv span:nth-child(3){height:18px;animation-delay:.2s}.wv span:nth-child(4){height:10px;animation-delay:.3s}
.wv span:nth-child(5){height:4px;animation-delay:.4s}
@keyframes wv{0%,100%{transform:scaleY(.3);opacity:.3}50%{transform:scaleY(1);opacity:1}}
#controls{display:flex;align-items:center;justify-content:center;gap:20px;padding:6px 0 0}
#mic{width:60px;height:60px;border-radius:50%;border:1px solid rgba(0,212,255,.3);background:rgba(0,212,255,.06);color:#00d4ff;font-size:22px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:all .3s;-webkit-tap-highlight-color:transparent;touch-action:manipulation}
#mic.recording{border-color:rgba(239,68,68,.65);background:rgba(239,68,68,.1);color:#ef4444;animation:mpulse 1s ease-in-out infinite}
@keyframes mpulse{0%{box-shadow:0 0 0 0 rgba(239,68,68,.35)}70%{box-shadow:0 0 0 14px rgba(239,68,68,0)}100%{box-shadow:0 0 0 0 rgba(239,68,68,0)}}
#kb-btn{width:34px;height:34px;border-radius:50%;border:1px solid rgba(0,212,255,.1);background:transparent;color:#1a3545;font-size:14px;cursor:pointer;display:flex;align-items:center;justify-content:center;-webkit-tap-highlight-color:transparent;touch-action:manipulation}
#kb-btn.on{color:#00d4ff;border-color:rgba(0,212,255,.35);background:rgba(0,212,255,.05)}
#text-row{display:none;gap:8px;align-items:center;padding:8px 18px 0}
#text-row.show{display:flex}
#inp{flex:1;background:rgba(255,255,255,.025);border:1px solid rgba(0,212,255,.1);border-radius:22px;color:#8adde8;padding:10px 16px;font-size:12px;font-family:'Inter',sans-serif;font-weight:300;outline:none}
#inp:focus{border-color:rgba(0,212,255,.26)}
#inp::placeholder{color:#192e38}
#snd{padding:10px 16px;border-radius:22px;border:1px solid rgba(0,212,255,.18);background:rgba(0,212,255,.05);color:#00d4ff;font-size:10px;letter-spacing:.12em;cursor:pointer;font-weight:300;text-transform:uppercase;-webkit-tap-highlight-color:transparent}
#snd:disabled{opacity:.2}
#hint{text-align:center;font-size:8px;letter-spacing:.15em;color:#0d1e26;text-transform:uppercase;margin-top:6px}
</style>
</head>
<body>

<audio id="sil" playsinline webkit-playsinline preload="auto" src="data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA=="></audio>

<div id="bg"></div>

<!-- CSS Orb -->
<div id="orb-wrap">
  <div id="orb">
    <div id="orb-halo"></div>
    <div id="orb-core"></div>
    <div id="orb-ring1"></div>
    <div id="orb-ring2"></div>
    <div id="orb-ring3"></div>
  </div>
</div>

<div id="agent-dots"></div>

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
    <div id="state-txt">Standing by</div>
  </div>
</div>

<div id="centre-label">Say &ldquo;Hey Orion&rdquo;</div>
<div id="transcript-wrap"><div id="transcript"></div></div>

<div id="bottom">
  <div id="speaking-bar">
    <div class="wv"><span></span><span></span><span></span><span></span><span></span></div>
    ORION SPEAKING
  </div>
  <div id="text-row">
    <input id="inp" placeholder="Type directive..." autocomplete="off">
    <button id="snd">Send</button>
  </div>
  <div id="controls">
    <button id="kb-btn">&#9000;</button>
    <button id="mic">&#127908;</button>
    <div style="width:34px"></div>
  </div>
  <div id="hint">Tap mic &nbsp;|&nbsp; Say &ldquo;Hey Orion&rdquo;</div>
</div>

<script>
(function() {
  'use strict';

  // ── Stars ──────────────────────────────────────────────────────────────────
  var bg = document.getElementById('bg');
  for (var i = 0; i < 120; i++) {
    var s = document.createElement('div');
    s.className = 'star';
    var size = Math.random() < 0.7 ? 1 : Math.random() * 2 + 1;
    s.style.cssText = 'width:' + size + 'px;height:' + size + 'px;'
      + 'left:' + (Math.random() * 100) + '%;top:' + (Math.random() * 100) + '%;'
      + '--d:' + (2 + Math.random() * 4) + 's;--o:' + (0.1 + Math.random() * 0.5) + ';'
      + 'animation-delay:' + (Math.random() * 4) + 's';
    bg.appendChild(s);
  }

  // ── Clock ──────────────────────────────────────────────────────────────────
  var clockEl  = document.getElementById('clock');
  var stateTxt = document.getElementById('state-txt');
  function tick() { clockEl.textContent = new Date().toLocaleTimeString('en-GB', {hour12:false}); }
  setInterval(tick, 1000); tick();

  // ── State ──────────────────────────────────────────────────────────────────
  var states = {
    idle:       {cls:'',      label:'Standing by'},
    listening:  {cls:'listening',   label:'Listening\u2026'},
    processing: {cls:'processing',  label:'Processing\u2026'},
    speaking:   {cls:'speaking',    label:'Speaking'},
    error:      {cls:'error',       label:'Error'},
  };
  var curState = 'idle';
  function setState(name) {
    if (!states[name]) return;
    curState = name;
    var s = states[name];
    document.body.className = s.cls;
    stateTxt.textContent = s.label;
  }

  // ── Agents (pure CSS orbital) ──────────────────────────────────────────────
  var AGENTS = [
    {id:'atlas',name:'Atlas',spec:'Partnerships',color:'#00d4ff',r:115,speed:0.28,tilt:0.4, a:0},
    {id:'relay',name:'Relay',spec:'CX',          color:'#0ea5e9',r:128,speed:0.22,tilt:1.1, a:Math.PI*0.4},
    {id:'flux', name:'Flux', spec:'Operations',  color:'#10b981',r:120,speed:0.31,tilt:0.8, a:Math.PI*0.8},
    {id:'prism',name:'Prism',spec:'Growth',      color:'#f0a500',r:124,speed:0.25,tilt:1.4, a:Math.PI*1.3},
    {id:'scout',name:'Scout',spec:'Intel',       color:'#ef4444',r:122,speed:0.27,tilt:0.6, a:Math.PI*1.8},
    {id:'nova', name:'Nova', spec:'Frontend',    color:'#a855f7',r:132,speed:0.20,tilt:1.25,a:Math.PI*0.7},
    {id:'forge',name:'Forge',spec:'Backend',     color:'#f97316',r:126,speed:0.24,tilt:0.95,a:Math.PI*1.6},
  ];

  var dotsWrap = document.getElementById('agent-dots');
  dotsWrap.style.cssText = 'position:fixed;top:50%;left:50%;z-index:3;pointer-events:none;transform:translate(-50%,-55%)';

  var agentEls = AGENTS.map(function(ag) {
    var wrap = document.createElement('div');
    wrap.style.cssText = 'position:absolute;top:0;left:0;';
    var dot = document.createElement('div');
    dot.style.cssText = 'position:absolute;width:7px;height:7px;border-radius:50%;background:' + ag.color
      + ';box-shadow:0 0 10px ' + ag.color + ';transform:translate(-50%,-50%);transition:all .3s';
    var lbl = document.createElement('div');
    lbl.style.cssText = 'position:absolute;font-size:7px;letter-spacing:.1em;text-transform:uppercase;'
      + 'white-space:nowrap;color:' + ag.color + '90;font-weight:300;transform:translate(-50%,0)';
    lbl.textContent = ag.name;
    wrap.appendChild(dot);
    wrap.appendChild(lbl);
    dotsWrap.appendChild(wrap);
    return {dot:dot, lbl:lbl, ag:ag};
  });

  var activeAgentId = 'atlas';
  function setActiveAgent(id) {
    activeAgentId = id;
  }

  // Animate agents
  function animateAgents() {
    var now = Date.now() * 0.001;
    agentEls.forEach(function(el) {
      var ag = el.ag;
      var angle = ag.a + now * ag.speed;
      var x = Math.cos(angle) * ag.r;
      var y = Math.sin(angle) * ag.r * 0.35 * Math.sin(ag.tilt + now * 0.1);
      el.dot.style.left = x + 'px';
      el.dot.style.top  = y + 'px';
      el.lbl.style.left = x + 'px';
      el.lbl.style.top  = (y + 10) + 'px';
      var isActive = ag.id === activeAgentId;
      el.dot.style.width  = isActive ? '9px' : '7px';
      el.dot.style.height = isActive ? '9px' : '7px';
    });
    requestAnimationFrame(animateAgents);
  }
  animateAgents();

  // ── iOS Audio unlock ──────────────────────────────────────────────────────
  var silEl = document.getElementById('sil');
  var unlocked = false;
  function unlockAudio() {
    if (unlocked) return;
    unlocked = true;
    silEl.play().then(function() { silEl.pause(); }).catch(function(){});
  }
  document.addEventListener('touchstart', unlockAudio, {once:true});

  // ── Audio queue ──────────────────────────────────────────────────────────
  var audioQueue = [];
  var audioPlaying = false;

  function playNext() {
    if (!audioQueue.length) {
      audioPlaying = false;
      setState('idle');
      document.getElementById('speaking-bar').style.display = 'none';
      return;
    }
    audioPlaying = true;
    var item = audioQueue.shift();
    setActiveAgent(item.agentId);
    setState('speaking');
    document.getElementById('speaking-bar').style.display = 'flex';
    var blob = new Blob([item.bytes], {type:'audio/mpeg'});
    var url  = URL.createObjectURL(blob);
    silEl.src = url;
    silEl.onended = function() { URL.revokeObjectURL(url); setTimeout(playNext, 350); };
    silEl.onerror = function() { URL.revokeObjectURL(url); setTimeout(playNext, 200); };
    var p = silEl.play();
    if (p) p.catch(function(e) { console.warn('play:', e); playNext(); });
  }

  function fetchAudio(text, agentId) {
    return fetch(window.location.origin + '/speak', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:text, agent_id:agentId||'orion'})
    }).then(function(r) {
      if (!r.ok) return;
      return r.arrayBuffer().then(function(bytes) {
        audioQueue.push({bytes:bytes, agentId:agentId});
      });
    }).catch(function(e) { console.warn('fetchAudio:', e); });
  }

  // ── Transcript ────────────────────────────────────────────────────────────
  var transcriptEl = document.getElementById('transcript');
  var hasMessages  = false;
  var history      = [];

  function showTranscript() {
    if (!hasMessages) return;
    document.getElementById('centre-label').style.opacity = '0';
    document.getElementById('hint').style.opacity = '0';
  }

  function addMsg(role, text, agent) {
    hasMessages = true;
    showTranscript();
    var d = document.createElement('div');
    d.className = 'tmsg ' + role;
    if (role === 'orion') {
      var an = agent ? (agent.charAt(0).toUpperCase() + agent.slice(1)) : 'Orion';
      d.innerHTML = '<span class="tmeta">Orion &middot; ' + an + '</span>' + text;
      setActiveAgent(agent || 'atlas');
    } else if (role === 'search') {
      d.innerHTML = '<span class="tmeta">Searching</span>' + text;
    } else {
      d.innerHTML = '<span class="tmeta">You</span>' + text;
    }
    transcriptEl.appendChild(d);
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }

  // ── STT — browser SpeechRecognition (reliable, no CDN) ────────────────────
  var SR  = window.SpeechRecognition || window.webkitSpeechRecognition;
  var rec = SR ? new SR() : null;
  var isRecording = false;
  var accTx = '', finalTx = '';
  var silTimer = null;

  if (rec) {
    rec.lang = 'en-GB';
    rec.continuous = true;
    rec.interimResults = true;

    rec.onstart = function() {
      isRecording = true;
      accTx = ''; finalTx = '';
      document.getElementById('mic').classList.add('recording');
      document.getElementById('mic').textContent = '\u23f9';
      setState('listening');
    };

    rec.onresult = function(e) {
      var interim = ''; finalTx = '';
      for (var i = 0; i < e.results.length; i++) {
        if (e.results[i].isFinal) finalTx += e.results[i][0].transcript + ' ';
        else interim += e.results[i][0].transcript;
      }
      accTx = (finalTx + interim).trim();
      if (accTx) {
        var cl = document.getElementById('centre-label');
        cl.textContent = accTx.length > 40 ? '\u2026' + accTx.slice(-40) : accTx;
        cl.style.opacity = '1';
      }
      clearTimeout(silTimer);
      if (finalTx.trim()) {
        silTimer = setTimeout(function() {
          if (isRecording && accTx.trim()) {
            var t = accTx.trim();
            stopRec();
            sendMsg(t);
          }
        }, 2200);
      }
    };

    rec.onerror = function(e) {
      if (e.error === 'no-speech') return;
      stopRec();
      setState('error');
      setTimeout(function() { setState('idle'); }, 2000);
    };

    rec.onend = function() {
      if (isRecording) { try { rec.start(); } catch(e) { stopRec(); } }
    };
  }

  function stopRec() {
    isRecording = false;
    clearTimeout(silTimer);
    if (rec && rec.abort) try { rec.abort(); } catch(e) {}
    document.getElementById('mic').classList.remove('recording');
    document.getElementById('mic').textContent = '\ud83c\udf99';
    document.getElementById('centre-label').textContent = 'Say \u201cHey Orion\u201d';
    if (!hasMessages) {
      document.getElementById('centre-label').style.opacity = '1';
      document.getElementById('hint').style.opacity = '1';
    }
    if (curState === 'listening') setState('idle');
    finalTx = ''; accTx = '';
  }

  document.getElementById('mic').addEventListener('click', function() {
    unlockAudio();
    if (isRecording) {
      var t = accTx.trim();
      stopRec();
      if (t) sendMsg(t);
    } else {
      silEl.pause(); silEl.src = '';
      audioQueue = []; audioPlaying = false;
      setState('idle');
      document.getElementById('speaking-bar').style.display = 'none';
      accTx = ''; finalTx = '';
      if (rec) rec.start();
      else addMsg('orion', 'Voice requires Chrome or Safari.', 'relay');
    }
  });

  // ── Keyboard toggle ────────────────────────────────────────────────────────
  document.getElementById('kb-btn').addEventListener('click', function() {
    var tr = document.getElementById('text-row');
    var on = tr.classList.toggle('show');
    document.getElementById('kb-btn').classList.toggle('on', on);
    if (on) document.getElementById('inp').focus();
  });

  // ── Send message ──────────────────────────────────────────────────────────
  function sendMsg(text) {
    if (!text.trim()) return;
    silEl.pause(); silEl.src = '';
    audioQueue = []; audioPlaying = false;
    setState('idle');
    document.getElementById('speaking-bar').style.display = 'none';
    document.getElementById('inp').value = '';
    document.getElementById('snd').disabled = true;
    addMsg('user', text);
    history.push({role:'user', content:text});
    setState('processing');

    fetch(window.location.origin + '/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({history:history, voice:true})
    }).then(function(r) { return r.json(); }).then(function(data) {
      if (data.searched) addMsg('search', data.searched);
      var turns = data.turns || [];
      if (!turns.length) { setState('idle'); return; }
      var fullReply = turns.map(function(t) { return t.text; }).join(' ');
      history.push({role:'assistant', content:fullReply});
      turns.forEach(function(t) { addMsg('orion', t.text, t.agent); });
      var fetches = turns.map(function(t) { return fetchAudio(t.text, t.agent); });
      return Promise.all(fetches).then(function() {
        if (audioQueue.length) playNext();
      });
    }).catch(function(e) {
      setState('error');
      addMsg('orion', 'Connection error. Please retry.', 'relay');
      setTimeout(function() { setState('idle'); }, 2000);
    }).then(function() {
      document.getElementById('snd').disabled = false;
    });
  }

  document.getElementById('snd').addEventListener('click', function() {
    unlockAudio();
    sendMsg(document.getElementById('inp').value);
  });
  document.getElementById('inp').addEventListener('keydown', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(document.getElementById('inp').value); }
  });

  setState('idle');
})();
</script>
</body>
</html>"""

# ── Helpers ───────────────────────────────────────────────────────────────────
def do_search(query):
    if not BRAVE_API_KEY: return "Search unavailable."
    try:
        r = requests.get("https://api.search.brave.com/res/v1/web/search",
            headers={"Accept":"application/json","Accept-Encoding":"gzip","X-Subscription-Token":BRAVE_API_KEY},
            params={"q":query,"count":5},timeout=10)
        results = r.json().get("web",{}).get("results",[])
        if not results: return "No results."
        return "\n".join(x["title"]+": "+x.get("description","")+" ("+x["url"]+")" for x in results[:5])
    except Exception as e: return "Search failed: "+str(e)

def stripe_req(path, params=None):
    if not STRIPE_SECRET_KEY: return {"error":"No key"}
    try:
        r = requests.get("https://api.stripe.com/v1/"+path,
            auth=(STRIPE_SECRET_KEY,""), params=params or {}, timeout=10)
        return r.json()
    except Exception as e: return {"error":str(e)}

def get_stripe_revenue():
    now = datetime.utcnow()
    today = int(datetime(now.year,now.month,now.day).timestamp())
    def sum_charges(since):
        total=0; count=0; last=None; more=True
        while more:
            p={"limit":100,"created[gte]":since}
            if last: p["starting_after"]=last
            d=stripe_req("charges",p)
            if "error" in d: return 0,0
            charges=d.get("data",[])
            for c in charges:
                if c.get("status")=="succeeded" and not c.get("refunded"):
                    total+=c.get("amount",0); count+=1
            more=d.get("has_more",False)
            if charges: last=charges[-1]["id"]
            else: break
        return total,count
    ta,tc=sum_charges(today)
    return "Today: pound{:.2f} from {} payments.".format(ta/100,tc)

def get_stripe_balance():
    d=stripe_req("balance")
    if "error" in d: return "Balance unavailable."
    parts=[]
    for a in d.get("available",[]): parts.append("Available: pound{:.2f}".format(a["amount"]/100))
    for p in d.get("pending",[]): parts.append("Pending: pound{:.2f}".format(p["amount"]/100))
    return " | ".join(parts) if parts else "Balance unavailable."

def verify_sig(payload, header):
    if not HMAC_SECRET: return True
    try:
        parts = dict(p.split("=",1) for p in header.split(","))
        ts = parts.get("t",""); v1 = parts.get("v1","")
        signed = ts+"."+payload.decode()
        exp = hmac.new(HMAC_SECRET.encode(),signed.encode(),hashlib.sha256).hexdigest()
        if abs(time.time()-int(ts))>300: return False
        return hmac.compare_digest(exp,v1)
    except: return False

def handle_tool(tu, mem):
    n = tu.name
    if n=="search_web":
        q = tu.input.get("query","")
        return do_search(q), q
    elif n=="remember_fact":
        f = tu.input.get("fact","")
        if f: mem["facts"].append({"fact":f,"ts":datetime.utcnow().isoformat()})
        return "Stored.", None
    elif n=="get_stripe_revenue":
        return get_stripe_revenue(), None
    elif n=="get_stripe_balance":
        return get_stripe_balance(), None
    elif n=="get_platform_events":
        return build_event_context() or "No recent events.", None
    return "Unknown tool.", None

def make_cached_system(sysp):
    return [{"type":"text","text":sysp,"cache_control":{"type":"ephemeral"}}]

def make_cached_messages(msgs):
    if not msgs: return msgs
    result = list(msgs)
    for i in range(len(result)-1,-1,-1):
        if result[i].get("role")=="user":
            c = result[i].get("content","")
            if isinstance(c,str):
                result[i]={"role":"user","content":[{"type":"text","text":c,"cache_control":{"type":"ephemeral"}}]}
            break
    return result

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    mem = load_memory()
    return jsonify({"status":"Orion online","session_count":mem.get("session_count",0)})

@app.route("/chat", methods=["GET"])
def chat_page():
    resp = Response(CHAT_PAGE, mimetype="text/html")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp

@app.route("/chat", methods=["POST"])
def chat_api():
    if not ANTHROPIC_API_KEY:
        return jsonify({"turns":[{"agent":"orion","text":"API key not set."}]})
    try:
        data = request.get_json()
        bh   = data.get("history",[])
        mem  = load_memory()
        mem["session_count"] = mem.get("session_count",0)+1
        mb   = build_memory_block(mem)
        ec   = build_event_context()
        sysp = BASE_SYSTEM_PROMPT
        if mb: sysp += "\n\nMEMORY:\n"+mb
        if ec: sysp += "\n\nLIVE EVENTS:\n"+ec
        if bh and bh[-1].get("role")=="user":
            bh[-1]["content"] += " [stay in character, be direct, your own voice]"
        msgs   = bh if bh else mem.get("history",[])[-20:]
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        sq     = None

        while True:
            resp = client.messages.create(
                model="claude-sonnet-4-6", max_tokens=1200,
                system=make_cached_system(sysp),
                tools=TOOLS,
                messages=make_cached_messages(msgs),
                betas=["prompt-caching-2024-07-31"],
            )
            u = getattr(resp,"usage",None)
            if u:
                cr=getattr(u,"cache_read_input_tokens",0)
                cc=getattr(u,"cache_creation_input_tokens",0)
                it=getattr(u,"input_tokens",0)
                if cr or cc:
                    logger.info("Cache: read=%d created=%d (%.0f%% hit)",cr,cc,100*cr/max(1,cr+it))
            tool_uses=[b for b in resp.content if b.type=="tool_use"]
            if not tool_uses:
                raw=next((b.text for b in resp.content if hasattr(b,"text")),"{}"); break
            tool_results=[]
            for tu in tool_uses:
                result, sq2 = handle_tool(tu, mem)
                if sq2: sq=sq2
                tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
            msgs.append({"role":"assistant","content":resp.content})
            msgs.append({"role":"user","content":tool_results})

        try:
            cr = raw.strip()
            if cr.startswith("```"): cr="\n".join(cr.split("\n")[1:])
            if cr.endswith("```"):   cr="\n".join(cr.split("\n")[:-1])
            turns=json.loads(cr.strip()).get("turns",[])
            if not turns: raise ValueError
        except:
            turns=[{"agent":"orion","text":raw}]

        full=" ".join(t["text"] for t in turns)
        msgs.append({"role":"assistant","content":full})
        mem["history"]=[m for m in msgs if isinstance(m.get("content"),str)]
        extract_facts(full,mem); save_memory(mem)
        return jsonify({"turns":turns,"searched":sq})
    except Exception as e:
        logger.error("Chat error: %s",e)
        return jsonify({"turns":[{"agent":"orion","text":"Error: "+str(e)}]})

@app.route("/speak", methods=["POST"])
def speak():
    if not ELEVENLABS_API_KEY: return Response(status=503)
    try:
        data     = request.get_json()
        text     = data.get("text","")[:2000]
        agent_id = data.get("agent_id","orion")
        voice_id = AGENT_VOICES.get(agent_id, AGENT_VOICES["orion"])
        r = requests.post(
            "https://api.elevenlabs.io/v1/text-to-speech/"+voice_id,
            headers={"xi-api-key":ELEVENLABS_API_KEY,"Content-Type":"application/json"},
            json={"text":text,"model_id":"eleven_multilingual_v2",
                  "voice_settings":{"stability":0.35,"similarity_boost":0.85,"style":0.50,"use_speaker_boost":True}},
            timeout=30)
        return Response(r.content, mimetype="audio/mpeg")
    except Exception as e:
        logger.error("Speak error: %s",e); return Response(status=500)

@app.route("/stt/token")
def stt_token():
    if not DEEPGRAM_API_KEY: return jsonify({"key":""})
    try:
        r = requests.post("https://api.deepgram.com/v1/projects/keys",
            headers={"Authorization":"Token "+DEEPGRAM_API_KEY,"Content-Type":"application/json"},
            json={"comment":"Orion STT","scopes":["usage:write"],"time_to_live_in_seconds":30},timeout=10)
        if r.ok: return jsonify({"key":r.json().get("key",{}).get("api_key","")})
        return jsonify({"key":DEEPGRAM_API_KEY})
    except: return jsonify({"key":DEEPGRAM_API_KEY})

@app.route("/hooks/directorder", methods=["POST"])
def directorder_webhook():
    sig = request.headers.get("X-Orion-Signature","")
    if HMAC_SECRET and not verify_sig(request.data,sig):
        return jsonify({"error":"Invalid signature"}),401
    payload    = request.get_json() or {}
    event_type = payload.get("type","unknown")
    data       = payload.get("data", payload)
    store_platform_event(event_type, data)
    logger.info("Platform event: %s", event_type)
    return jsonify({"status":"received","event":event_type})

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
            ts=parts.get("t",["0"])[0]; sigs=parts.get("v1",[])
            exp=_h.new(STRIPE_WEBHOOK_SECRET.encode(),(ts+"."+payload.decode()).encode(),_hs.sha256).hexdigest()
            if not any(_h.compare_digest(exp,s) for s in sigs):
                return jsonify({"error":"Bad sig"}),400
        except Exception as e:
            logger.error("Stripe sig: %s",e); return jsonify({"error":"Sig error"}),400
    try: event=request.get_json(force=True)
    except: return jsonify({"error":"Bad JSON"}),400
    if event.get("type")=="payment_intent.succeeded":
        pi=event.get("data",{}).get("object",{})
        pid=pi.get("id",""); amount=pi.get("amount_received",pi.get("amount",0)); currency=pi.get("currency","gbp")
        if pi.get("status")=="succeeded" and amount>0 and pid and pid not in CELEBRATED_IDS:
            CELEBRATED_IDS.add(pid); _prune_celebrations()
            meta=pi.get("metadata",{}); label=meta.get("customer_name") or meta.get("restaurant_name") or "Customer"
            cel=make_celebration(pid,amount,currency,label); CELEBRATION_STORE[pid]=cel
            logger.info("Celebration queued: %s %.2f",pid,amount/100)
    return jsonify({"received":True})

@app.route("/celebrations/pending")
def celebrations_pending():
    _prune_celebrations()
    unseen=sorted([v for v in CELEBRATION_STORE.values() if not v["seen"]],key=lambda x:x["ts"],reverse=True)[:5]
    for c in unseen: CELEBRATION_STORE[c["payment_id"]]["seen"]=True
    return jsonify({"celebrations":unseen})

@app.route("/celebrations/test", methods=["POST"])
def celebrations_test():
    data=request.get_json() or {}
    tid="test_"+str(int(time.time()))
    cel=make_celebration(tid,data.get("amount",9999),"gbp",data.get("label","Test"))
    cel["seen"]=False; CELEBRATION_STORE[tid]=cel
    return jsonify({"queued":cel})

@app.route("/memory")
def view_memory(): return jsonify(load_memory())

@app.route("/memory/clear", methods=["POST"])
def clear_memory():
    save_memory({"history":[],"facts":[],"session_count":0})
    return jsonify({"status":"cleared"})

@app.route("/platform/events")
def platform_events(): return jsonify({"events":PENDING_EVENTS[-20:]})

if __name__ == "__main__":
    port = int(os.environ.get("PORT",8080))
    app.run(host="0.0.0.0",port=port)
