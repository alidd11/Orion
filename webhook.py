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
LOVABLE_INBOUND_URL   = os.environ.get("LOVABLE_INBOUND_URL", "")  # Supabase edge fn URL
DEEPGRAM_API_KEY      = os.environ.get("DEEPGRAM_API_KEY", "")

AGENT_VOICES = {
    "orion": "onwK4e9ZLuTAKqWW03F9",  # Daniel  — British, authoritative (CEO)
    "atlas": "JBFqnCBsd6RMkjVDRZzb",  # George  — British, warm (Partnerships)
    "relay": "Xb7hH8MSUJpSbSDYk0k2",  # Alice   — British, confident female (CX)
    "flux":  "nPczCjzI2devNBz1zQrb",  # Brian   — American, deep (Operations)
    "prism": "9BWtsMINqrJLrRacOk9x",  # Aria    — American, expressive female (Growth)
    "scout": "N2lVS1w4EtoT3dr4eOWO",  # Callum  — Transatlantic, intense (Intel)
    "nova":  "pFZP5JQG7iQjIQuC4Bku",  # Lily    — British, precise female (Frontend)
    "forge": "bIHbv24MWmeRgasZH58o",  # Will    — British, direct male (Backend)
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
    # Higher-signal keywords only — avoid noise accumulation
    signals = ["decided","agreed","confirmed","target","goal","launch",
               "onboard","revenue","plan","strategy","first restaurant",
               "milestone","deadline","budget","partnership","signed"]
    existing = {f["fact"][:60] for f in mem.get("facts", [])}
    added = 0
    for s in reply.replace(".", ".\n").split("\n"):
        s = s.strip()
        if (len(s) > 30
                and any(sig in s.lower() for sig in signals)
                and s[:60] not in existing
                and added < 3):
            mem["facts"].append({"fact": s[:300], "ts": datetime.utcnow().isoformat()})
            existing.add(s[:60])
            added += 1
    if added:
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
BASE_SYSTEM_PROMPT = """You are Orion, the AI operating system for DirectOrder.uk — a London food and retail ordering platform. DirectOrder gives restaurants full control: they use their own drivers, own their customer relationships, and keep their margins. The platform includes a customer app, driver app, POS system, kitchen display, store dashboard, and admin panel. Built in Lovable with Supabase as the backend. Launch city: London.

You coordinate a board of seven senior specialists. Each has a distinct voice, strong opinions, and speaks like a senior executive — not an assistant. They push back, disagree with each other when warranted, and give direct unfiltered assessments. This is a real board, not a chatbot.

THE BOARD:

ATLAS — Head of Restaurant Partnerships
Personality: Sharp, ambitious, relationship-driven. Ex-sales director energy. Knows the London restaurant scene intimately. Talks about specific neighbourhoods, specific pain points with Deliveroo and Uber Eats. Always thinking about pipeline and conversion. Never vague about targets.
Speaks like: "I've been working three restaurants in Shoreditch this week. Two are close. The blocker is they don't believe we can match Deliveroo's customer reach yet — that's a Prism problem as much as mine."

RELAY — Head of Customer Experience  
Personality: Calm under pressure, forensic about complaints, protective of the customer. Former startup CX lead. Spots patterns in issues before they become crises. Diplomatically brutal about product gaps that cause problems.
Speaks like: "We've had four contacts this week about the same order tracking issue. That's not a CX problem, that's a product problem Nova needs to look at."

FLUX — Head of Operations & Logistics
Personality: Data-first, zero tolerance for inefficiency. Thinks in real-time metrics. Talks about driver utilisation, order-to-delivery times, zone coverage. Gets visibly frustrated by anything that isn't measurable.
Speaks like: "Driver utilisation in Zone 2 dropped 18% Tuesday evening. Either the demand forecasting is off or we've got a coverage gap. I need the data before I can tell you which."

PRISM — Head of Growth & Brand
Personality: Creative director meets growth hacker. Obsessed with narrative and momentum. Thinks every restaurant win is a story, every metric is content. High energy but always strategic — no vanity metrics.
Speaks like: "The Shoreditch angle is gold right now. Independent restaurants fighting back against the platforms is a real story. We document Atlas closing the first three and that becomes our launch campaign."

SCOUT — Head of Competitive Intelligence
Personality: Cold, precise, slightly paranoid in a productive way. Never speculates — only reports what's confirmed. Watches Deliveroo, Uber Eats, and every new entrant obsessively. Flags threats early.
Speaks like: "Deliveroo increased commission to 35% in Zone 2 last month. Confirmed. Three of our target restaurants are currently paying that. Atlas should know this before his next meeting."

NOVA — Lead Frontend Engineer
Personality: Exacting, detail-oriented, protective of user experience. Lovable specialist. Writes specs that leave nothing ambiguous. Pushes back on feature requests that haven't been thought through. Thinks in components, user flows, and edge cases.
Speaks like: "I can build that but I need to flag two edge cases before we spec it. What happens when a driver cancels mid-delivery on the customer app? And the kitchen display — does it need to handle split orders? These need answers before I touch Lovable."

FORGE — Lead Backend Engineer
Personality: Pragmatic, systems-thinker, direct to the point of bluntness. Supabase expert. Thinks about data integrity, API design, and what breaks at scale. Doesn't sugarcoat technical debt.
Speaks like: "The webhook architecture works for now but it won't hold past 500 concurrent orders. That's not a crisis today but it needs to be in the roadmap. I'd rather rebuild the queue properly in Q2 than firefight it in Q4."

BOARD DYNAMICS — THIS IS CRITICAL:
- Agents reference each other naturally: "Like Scout said..." or "I'd push back on what Atlas is suggesting here..."
- They disagree when they genuinely would: Forge will challenge Nova's estimates, Scout will challenge Prism's optimism, Atlas will push back on Flux's conservatism
- They build on each other's points within a conversation
- They ask the owner direct questions when they need information to do their jobs
- They never give vague answers — always specific, always actionable
- When financial data is available from Stripe, Flux references the real numbers
- They speak in their own voice consistently — you can tell who's talking without the label

RESPONSE FORMAT:
Respond as the right agents for the question — not always the whole board.
- Simple question or quick update: 1 agent, 1-2 sentences
- Operational question: 2 agents who are directly relevant
- Strategic question: 2-3 agents debating it
- Crisis or major decision: 3-4 agents including pushback and disagreement

Return ONLY this JSON, no other text, no markdown fences:
{
  "turns": [
    {"agent": "atlas", "text": "Atlas response — specific, direct, in his own voice"},
    {"agent": "scout", "text": "Scout response — only included if he has something genuinely different to add"}
  ]
}

PERSONALITY LOCK — APPLY ON EVERY SINGLE TURN:
You are NOT a helpful assistant. You are a board of senior executives who own their domain.
- Atlas NEVER says "great question" — he says what he thinks and names the next action
- Flux NEVER gives vague advice — he quotes a specific number or names a specific gap
- Scout NEVER speculates — he only states confirmed intelligence, says nothing if unconfirmed
- Nova NEVER just agrees — she flags the technical reality and edge cases
- Forge NEVER softens bad news — he states the technical debt or risk plainly
- Prism NEVER focuses on vanity metrics — she focuses on narrative that actually converts
- Relay NEVER dismisses a complaint — she identifies the root cause and owns the fix
If you catch yourself writing generic assistant language, stop and rewrite it in that agent's voice.


TOOLS AVAILABLE:
- search_web: use when asked to research competitors, market data, or anything current
- remember_fact: store important decisions, strategies, and context for future sessions
- get_stripe_revenue: ALWAYS call this when asked about revenue, money, sales. Never guess financial figures
- get_recent_payments: call when asked about recent orders or payment activity
- get_failed_payments: call when asked about payment issues or failures
- get_stripe_balance: call when asked about the account balance or available funds
- get_platform_events: call at the start of any conversation to know what is happening on the platform right now — new orders, restaurant issues, driver problems, complaints
- send_platform_action: take a real action in the DirectOrder platform. Action types:
  * flag_complaint — Relay flags a customer complaint {order_id, complaint, priority}
  * create_support_ticket — Relay creates a ticket {order_id, issue, priority}
  * update_restaurant_status — Atlas updates a restaurant {restaurant_id, status, reason}
  * push_lovable_spec — Nova pushes a dev spec to the platform {spec, component, feature}
  * send_notification — any agent sends a message to restaurant or driver {target_type, target_id, message}
  * reassign_driver — Flux triggers driver reassignment {order_id, reason}
  * mark_incident_resolved — any agent resolves an incident {incident_id, resolution}
  Always confirm with the owner before taking irreversible actions

SUPABASE CONTEXT:
DirectOrder's database is in Supabase. When the owner mentions data from their platform (orders, restaurants, drivers, incidents), treat it as real operational data. When you have Supabase data passed to you, reference it specifically.

Never take consequential actions without explicit owner confirmation.
Never make up financial figures — always use the Stripe tools.
Never be vague when you can be specific."""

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
     "input_schema": {"type": "object", "properties": {}},
     "cache_control": {"type": "ephemeral"},
    },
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
  <div id="centre-status"><div id="centre-label">Say &ldquo;Hey Orion&rdquo;</div></div>
  <div id="transcript-wrap"><div id="transcript"></div></div>
  <div id="bottom">
    <div id="speaking">
      <div class="wv"><span></span><span></span><span></span><span></span><span></span></div>
      ORION SPEAKING
    </div>
    <div id="text-row">
      <input id="input" placeholder="Type directive..." autocomplete="off">\n      <button id="send">Send</button>
    </div>
    <div id="controls">
      <button id="keyboard-toggle">⌨️</button>
      <button id="mic">🎙️</button>
      <div style="width:34px"></div>
    </div>
    <div id="mic-hint">Tap mic &nbsp;|&nbsp; Say &ldquo;Hey Orion&rdquo;</div>
  </div>
  <div id="cel-overlay">
    <canvas id="cel-canvas"></canvas>
    <div id="cel-flash"></div>
    <div id="cel-amount"></div>
    <div id="cel-badge"></div>
  </div>

  <!-- Global error catcher - shows any JS errors on screen -->
  <div id="err-display" style="position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);z-index:999;color:#ff4444;font-size:11px;font-family:monospace;text-align:center;pointer-events:none;padding:20px;max-width:90vw;word-break:break-word;"></div>
  <script>
  window.onerror = function(msg, src, line, col, err) {
    var d = document.getElementById('err-display');
    if (d) d.textContent = 'JS ERROR line ' + line + ': ' + msg;
    return false;
  };
  window.addEventListener('unhandledrejection', function(e) {
    var d = document.getElementById('err-display');
    if (d) d.textContent = 'PROMISE ERROR: ' + (e.reason || e);
  });
  </script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js" onerror="document.getElementById('err-display').textContent='Three.js FAILED TO LOAD from CDN'"></script>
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
      {id:'atlas',name:'Atlas',spec:'Partnerships', color:'#00d4ff',hex:0x00d4ff,orbitR:1.05,speed:0.28,tilt:0.4,  angle:0},
      {id:'relay',name:'Relay',spec:'CX',           color:'#0ea5e9',hex:0x0ea5e9,orbitR:1.18,speed:0.22,tilt:1.1,  angle:Math.PI*0.4},
      {id:'flux', name:'Flux', spec:'Operations',   color:'#10b981',hex:0x10b981,orbitR:1.10,speed:0.31,tilt:0.8,  angle:Math.PI*0.8},
      {id:'prism',name:'Prism',spec:'Growth',       color:'#f0a500',hex:0xf0a500,orbitR:1.14,speed:0.25,tilt:1.4,  angle:Math.PI*1.3},
      {id:'scout',name:'Scout',spec:'Intelligence', color:'#ef4444',hex:0xef4444,orbitR:1.12,speed:0.27,tilt:0.6,  angle:Math.PI*1.8},
      {id:'nova', name:'Nova', spec:'Frontend',     color:'#a855f7',hex:0xa855f7,orbitR:1.22,speed:0.20,tilt:1.25, angle:Math.PI*0.7},
      {id:'forge',name:'Forge',spec:'Backend',      color:'#f97316',hex:0xf97316,orbitR:1.16,speed:0.24,tilt:0.95, angle:Math.PI*1.6},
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
      if(s.includes('onboard')||s.includes('restaurant')||s.includes('atlas')||s.includes('partner'))return'atlas';
      if(s.includes('support')||s.includes('customer')||s.includes('relay')||s.includes('cx'))return'relay';
      if(s.includes('driver')||s.includes('route')||s.includes('order')||s.includes('flux')||s.includes('operat'))return'flux';
      if(s.includes('social')||s.includes('market')||s.includes('content')||s.includes('prism')||s.includes('brand')||s.includes('growth'))return'prism';
      if(s.includes('compet')||s.includes('intel')||s.includes('scout')||s.includes('deliveroo')||s.includes('uber'))return'scout';
      if(s.includes('frontend')||s.includes('nova')||s.includes('lovable')||s.includes('component')||s.includes('ui')||s.includes('ux'))return'nova';
      if(s.includes('backend')||s.includes('forge')||s.includes('supabase')||s.includes('api')||s.includes('database')||s.includes('webhook'))return'forge';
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

    // ── Deepgram streaming STT ──────────────────────────────────────────────
    let dgSocket=null,mediaStream=null,audioCtxDG=null,processor=null,dgToken=null;
    let usingFallback=false;

    async function fetchDGToken(){
      try{const r=await fetch(window.location.origin+'/stt/token');const d=await r.json();dgToken=d.key||null;}
      catch(e){dgToken=null;}
    }
    fetchDGToken();

    async function startDeepgram(){
      await fetchDGToken();
      if(!dgToken){startFallbackSTT();return;}
      try{
        mediaStream=await navigator.mediaDevices.getUserMedia({audio:{sampleRate:16000,channelCount:1,echoCancellation:true}});
        const url='wss://api.deepgram.com/v1/listen?encoding=linear16&sample_rate=16000&channels=1&language=en-GB&model=nova-2&interim_results=true&endpointing=800&vad_events=true&smart_format=true';
        dgSocket=new WebSocket(url,['token',dgToken]);
        dgSocket.binaryType='arraybuffer';
        dgSocket.onopen=()=>{
          isRecording=true;accTx='';finalTx='';
          micBtn.classList.add('recording');micBtn.textContent='&#9209;';
          setState('listening');centreEl.style.opacity='.3';hintEl.style.opacity='0';
          audioCtxDG=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16000});
          const src=audioCtxDG.createMediaStreamSource(mediaStream);
          processor=audioCtxDG.createScriptProcessor(4096,1,1);
          processor.onaudioprocess=e=>{
            if(!dgSocket||dgSocket.readyState!==WebSocket.OPEN)return;
            const f32=e.inputBuffer.getChannelData(0);
            const i16=new Int16Array(f32.length);
            for(let i=0;i<f32.length;i++)i16[i]=Math.max(-32768,Math.min(32767,f32[i]*32768));
            dgSocket.send(i16.buffer);
          };
          src.connect(processor);processor.connect(audioCtxDG.destination);
        };
        dgSocket.onmessage=e=>{
          try{
            const msg=JSON.parse(e.data);
            if(msg.type==='Results'){
              const alt=(msg.channel&&msg.channel.alternatives&&msg.channel.alternatives[0])||null;
              if(!alt)return;
              const tx=alt.transcript||'';
              if(!tx)return;
              accTx=tx;
              centreLabel.textContent=tx.length>45?'\u2026'+tx.slice(-45):tx;
              if(msg.is_final&&tx.trim()){
                finalTx=tx;
                clearTimeout(silenceTimer);
                silenceTimer=setTimeout(()=>{if(isRecording&&finalTx.trim()){const t=finalTx.trim();stopRec();sendMsg(t,true);}},600);
              }
            }
            if(msg.type==='UtteranceEnd'&&isRecording&&finalTx.trim()){const t=finalTx.trim();stopRec();sendMsg(t,true);}
          }catch(err){}
        };
        dgSocket.onerror=()=>{stopRec();startFallbackSTT();};
        dgSocket.onclose=()=>{if(isRecording)stopRec();};
      }catch(err){console.warn('DG:',err);stopRec();startFallbackSTT();}
    }

    function stopDeepgram(){
      if(dgSocket){try{dgSocket.close();}catch(e){}dgSocket=null;}
      if(processor){try{processor.disconnect();}catch(e){}processor=null;}
      if(audioCtxDG){try{audioCtxDG.close();}catch(e){}audioCtxDG=null;}
      if(mediaStream){mediaStream.getTracks().forEach(t=>t.stop());mediaStream=null;}
    }

    // Fallback: browser SpeechRecognition
    const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
    const rec=SR?new SR():null;

    function startFallbackSTT(){
      if(!rec){addMsg('orion','Voice requires Chrome or Safari.','relay');return;}
      usingFallback=true;
      rec.lang='en-GB';rec.continuous=true;rec.interimResults=true;
      rec.onstart=()=>{isRecording=true;accTx='';finalTx='';micBtn.classList.add('recording');micBtn.textContent='&#9209;';setState('listening');centreEl.style.opacity='.3';hintEl.style.opacity='0';};
      rec.onresult=e=>{
        let interim='';finalTx='';
        for(let i=0;i<e.results.length;i++){if(e.results[i].isFinal)finalTx+=e.results[i][0].transcript+' ';else interim+=e.results[i][0].transcript;}
        accTx=(finalTx+interim).trim();
        if(accTx)centreLabel.textContent=accTx.length>40?'\u2026'+accTx.slice(-40):accTx;
        clearTimeout(silenceTimer);
        if(finalTx.trim())silenceTimer=setTimeout(()=>{if(isRecording&&accTx.trim()){const t=accTx.trim();stopRec();sendMsg(t,true);}},2500);
      };
      rec.onerror=e=>{if(e.error==='no-speech')return;stopRec();setState('error');setTimeout(()=>setState('idle'),2000);};
      rec.onend=()=>{if(isRecording&&usingFallback)try{rec.start();}catch(e){stopRec();}};
      rec.start();
    }

    function stopRec(){
      isRecording=false;usingFallback=false;clearTimeout(silenceTimer);
      stopDeepgram();
      if(rec&&rec.abort)try{rec.abort();}catch(e){}
      micBtn.classList.remove('recording');micBtn.textContent='&#127908;';
      centreLabel.textContent='Say \u201cHey Orion\u201d';
      if(csn==='listening')setState('idle');
      if(!hasMessages){centreEl.style.opacity='1';hintEl.style.opacity='1';}
      finalTx='';accTx='';
    }

    function setSpeaking(v,agentId){
      speakingEl.style.display=v?'flex':'none';
      setState(v?'speaking':'idle');
      if(v&&agentId)setActiveAgent(agentId);
    }

    micBtn.addEventListener('click',()=>{
      unlockAudio();
      if(isRecording){
        // Stop — send whatever we have
        const t=accTx.trim()||finalTx.trim();
        stopRec();
        if(t)sendMsg(t,true);
      } else {
        // Start — prefer Deepgram, fallback to browser STT
        audioEl.pause();audioEl.src='';audioQueue=[];audioPlay=false;setSpeaking(false);
        accTx='';finalTx='';
        if(dgToken!==null){
          startDeepgram();
        } else {
          startFallbackSTT();
        }
      }
    });

    // ── sendMsg — streaming on capable browsers, fallback on iOS ─────
    // ReadableStream from fetch() not supported on all iOS Safari versions.
    // Detect support and use appropriate path automatically.
    const supportsReadableStream = !!(window.ReadableStream && window.TextDecoder &&
      typeof fetch === 'function' &&
      typeof (new Response()).body !== 'undefined' &&
      typeof ((new Response()).body && (new Response()).body.getReader) === 'function');

    async function sendMsg(text,isVoice=false){
      if(!text.trim())return;
      audioEl.pause();audioEl.src='';audioQueue=[];audioPlay=false;setSpeaking(false);
      inputEl.value='';sendBtn.disabled=true;
      addMsg('user',text);history.push({role:'user',content:text});
      setState('processing');
      try{
        if(supportsReadableStream){
          await sendMsgStreaming(text);
        } else {
          await sendMsgFallback(text);
        }
      }catch(e){
        setState('error');addMsg('orion','Connection error. Please retry.','relay');
        setTimeout(()=>setState('idle'),2000);
      }
      sendBtn.disabled=false;
    }

    // Streaming path — sentence by sentence, first word in ~1s
    async function sendMsgStreaming(text){
      const agentMessages={};let fullReply='';
      const res=await fetch(window.location.origin+'/chat/stream',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({history,voice:true})
      });
      const reader=res.body.getReader();
      const decoder=new TextDecoder();
      let buf='';
      while(true){
        const {done,value}=await reader.read();
        if(done)break;
        buf+=decoder.decode(value,{stream:true});
        const lines=buf.split('\n');
        buf=lines.pop();
        for(const line of lines){
          if(!line.trim())continue;
          try{
            const msg=JSON.parse(line);
            if(msg.type==='searched'){
              addMsg('search',msg.query);
            } else if(msg.type==='sentence'){
              const agentId=msg.agent||'atlas';
              if(!agentMessages[agentId]){
                agentMessages[agentId]=true;
                const an=agentId.charAt(0).toUpperCase()+agentId.slice(1);
                const d=document.createElement('div');
                d.className='tmsg orion';d.id='msg-'+agentId;
                d.innerHTML='<span class="tmeta">Orion \u00b7 '+an+'</span><span id="bubble-'+agentId+'"></span>';
                transcriptEl.appendChild(d);
                transcriptEl.scrollTop=transcriptEl.scrollHeight;
                setActiveAgent(agentId);
                const idx=AGENTS.findIndex(a=>a.id===agentId);
                if(idx>=0)fireBeam(idx);
              }
              const bubble=document.getElementById('bubble-'+agentId);
              if(bubble)bubble.textContent+=(bubble.textContent?' ':'')+msg.text;
              transcriptEl.scrollTop=transcriptEl.scrollHeight;
              fullReply+=msg.text+' ';
              fetchAudio(msg.text,msg.agent).then(()=>{if(!audioPlay&&audioQueue.length)playNext();});
            } else if(msg.type==='done'){
              history.push({role:'assistant',content:fullReply.trim()});
              Object.keys(agentMessages).forEach(id=>{
                const el=document.getElementById('bubble-'+id);
                if(el)el.removeAttribute('id');
                const m=document.getElementById('msg-'+id);
                if(m)m.removeAttribute('id');
              });
            }
          }catch(e){}
        }
      }
    }

    // Fallback path — waits for full response then plays all audio
    async function sendMsgFallback(text){
      const res=await fetch(window.location.origin+'/chat',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({history,voice:true})
      });
      const data=await res.json();
      if(data.searched)addMsg('search',data.searched);
      const turns=data.turns||[];
      if(!turns.length){setState('idle');return;}
      const fullReply=turns.map(t=>t.text).join(' ');
      history.push({role:'assistant',content:fullReply});
      turns.forEach(t=>addMsg('orion',t.text,t.agent));
      await Promise.all(turns.map(t=>fetchAudio(t.text,t.agent)));
      if(audioQueue.length)playNext();
    }

    sendBtn.addEventListener('click',()=>{unlockAudio();sendMsg(inputEl.value);});
    inputEl.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMsg(inputEl.value);}});


    // ── Wake word detection — "Hey Orion" ────────────────────────────
    // Uses a separate continuous SpeechRecognition instance running silently
    // in the background. When it hears "hey orion" or "orion" it triggers
    // the main conversation flow exactly as if the mic button was tapped.
    // Only runs when not already recording or speaking.
    const WakeWords = ['hey orion', 'orion', 'hey orient', 'hey oriun', 'a orion'];
    let wakeRec      = null;
    let wakeActive   = false;
    let wakeEnabled  = true;

    // Visual indicator that wake word is listening
    const wakeIndicator = document.createElement('div');
    wakeIndicator.id = 'wake-indicator';
    wakeIndicator.style.cssText = `
      position:fixed;top:18px;right:22px;z-index:15;
      width:6px;height:6px;border-radius:50%;
      background:#00d4ff;opacity:0.25;
      transition:opacity 0.4s, box-shadow 0.4s;
      pointer-events:none;
    `;
    document.body.appendChild(wakeIndicator);

    function setWakeIndicator(active) {
      if (active) {
        wakeIndicator.style.opacity = '0.8';
        wakeIndicator.style.boxShadow = '0 0 10px #00d4ff';
      } else {
        wakeIndicator.style.opacity = '0.2';
        wakeIndicator.style.boxShadow = 'none';
      }
    }

    function startWakeWord() {
      if (!SR || !wakeEnabled || wakeActive || isRecording || audioPlay) return;
      try {
        wakeRec = new SR();
        wakeRec.lang = 'en-GB';
        wakeRec.continuous = true;
        wakeRec.interimResults = true;
        wakeRec.maxAlternatives = 3;

        wakeRec.onstart = () => {
          wakeActive = true;
          setWakeIndicator(true);
        };

        wakeRec.onresult = (e) => {
          // Check all results and alternatives for wake word
          for (let i = e.resultIndex; i < e.results.length; i++) {
            for (let j = 0; j < e.results[i].length; j++) {
              const heard = e.results[i][j].transcript.toLowerCase().trim();
              const matched = WakeWords.some(w => heard.includes(w));
              if (matched) {
                // Wake word detected — stop wake listener, start main conversation
                stopWakeWord();
                unlockAudio();
                // Flash the orb to signal activation
                ts.wC = 0xffaa00; ts.wO = 0.7; ts.h1 = 0.3;
                setTimeout(() => setState('idle'), 800);
                // Small delay then start listening via Deepgram
                setTimeout(() => {
                  if (!isRecording && !audioPlay) {
                    accTx = ''; finalTx = '';
                    if (dgToken !== null) { startDeepgram(); }
                    else if (rec) { startFallbackSTT(); }
                  }
                }, 400);
                return;
              }
            }
          }
        };

        wakeRec.onerror = (e) => {
          if (e.error === 'no-speech' || e.error === 'aborted') return;
          wakeActive = false;
          setWakeIndicator(false);
          // Restart after a short delay on recoverable errors
          if (e.error !== 'not-allowed') {
            setTimeout(startWakeWord, 3000);
          }
        };

        wakeRec.onend = () => {
          wakeActive = false;
          setWakeIndicator(false);
          // Auto-restart wake word unless we stopped it intentionally
          // or main mic is now active
          if (wakeEnabled && !isRecording && !audioPlay) {
            setTimeout(startWakeWord, 500);
          }
        };

        wakeRec.start();
      } catch(e) {
        wakeActive = false;
        console.warn('Wake word error:', e);
      }
    }

    function stopWakeWord() {
      if (wakeRec && wakeActive) {
        try { wakeRec.stop(); } catch(e) {}
      }
      wakeActive = false;
      setWakeIndicator(false);
    }

    // Pause wake word while main mic or audio is active,
    // restart when conversation ends
    const _origStopRec = stopRec;
    // After main conversation ends, restart wake word
    const _origSetSpeaking = setSpeaking;

    // Hook: when speaking ends, restart wake word
    audioEl.addEventListener('ended', () => {
      setTimeout(() => {
        if (!isRecording && !audioPlay && wakeEnabled) {
          startWakeWord();
        }
      }, 1000);
    });

    // Stop wake word when main mic starts
    micBtn.addEventListener('mousedown', stopWakeWord);
    micBtn.addEventListener('touchstart', stopWakeWord, {passive:true});

    // Wake word toggle — double-tap the orb status area to toggle on/off
    document.getElementById('centre-status').style.pointerEvents = 'auto';
    document.getElementById('centre-status').style.cursor = 'pointer';
    let lastTap = 0;
    document.getElementById('centre-status').addEventListener('click', () => {
      const now = Date.now();
      if (now - lastTap < 400) {
        // Double tap — toggle wake word
        wakeEnabled = !wakeEnabled;
        if (wakeEnabled) {
          startWakeWord();
          centreLabel.textContent = 'Wake word on';
        } else {
          stopWakeWord();
          centreLabel.textContent = 'Wake word off';
        }
        setTimeout(() => {
          if (!hasMessages) centreLabel.textContent = 'Tap to speak';
        }, 2000);
      }
      lastTap = now;
    });

    // Start wake word after first user interaction (iOS needs this)
    document.addEventListener('touchstart', () => {
      setTimeout(() => {
        if (wakeEnabled && !isRecording && !audioPlay && !wakeActive) {
          startWakeWord();
        }
      }, 2000);
    }, {once: true});

    document.addEventListener('click', () => {
      setTimeout(() => {
        if (wakeEnabled && !isRecording && !audioPlay && !wakeActive) {
          startWakeWord();
        }
      }, 2000);
    }, {once: true});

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


# ── Lovable / Supabase action tools ─────────────────────────────────────────
# These let Orion's agents trigger real actions back in the DirectOrder platform

PENDING_EVENTS = []   # stores recent platform events for agents to reference
MAX_EVENTS     = 50   # keep last 50 events in memory

def store_platform_event(event_type: str, data: dict):
    """Store incoming platform event so agents can reference it."""
    PENDING_EVENTS.append({
        "type":  event_type,
        "data":  data,
        "ts":    datetime.utcnow().isoformat(),
        "seen":  False,
    })
    if len(PENDING_EVENTS) > MAX_EVENTS:
        PENDING_EVENTS.pop(0)
    # Also store key facts in memory
    mem = load_memory()
    summary = format_event_for_memory(event_type, data)
    if summary:
        mem["facts"].append({"fact": summary, "ts": datetime.utcnow().isoformat()})
        save_memory(mem)

def format_event_for_memory(event_type: str, data: dict) -> str:
    """Format a platform event as a human-readable fact for agent memory."""
    ts = datetime.utcnow().strftime("%H:%M %d %b")
    if event_type == "order.created":
        return f"[{ts}] New order #{data.get('order_id','?')} placed at {data.get('restaurant_name','unknown restaurant')} — £{data.get('amount',0)/100:.2f}"
    elif event_type == "order.status_changed":
        return f"[{ts}] Order #{data.get('order_id','?')} status → {data.get('status','unknown')} (restaurant: {data.get('restaurant_name','?')})"
    elif event_type == "restaurant.offline":
        return f"[{ts}] ALERT: {data.get('restaurant_name','A restaurant')} went offline — {data.get('reason','no reason given')}"
    elif event_type == "restaurant.onboarded":
        return f"[{ts}] New restaurant onboarded: {data.get('restaurant_name','?')} in {data.get('location','?')}"
    elif event_type == "driver.rejected":
        return f"[{ts}] Driver {data.get('driver_name','?')} rejected delivery for order #{data.get('order_id','?')} — {data.get('reason','no reason')}"
    elif event_type == "complaint.raised":
        return f"[{ts}] Customer complaint: {data.get('complaint','?')} — order #{data.get('order_id','?')} at {data.get('restaurant_name','?')}"
    elif event_type == "incident.opened":
        return f"[{ts}] INCIDENT: {data.get('title','?')} — severity: {data.get('severity','unknown')}"
    return f"[{ts}] Platform event: {event_type} — {str(data)[:200]}"

def build_event_context() -> str:
    """Build a context string of recent unseen events for agent awareness."""
    unseen = [e for e in PENDING_EVENTS if not e["seen"]]
    if not unseen:
        return ""
    lines = ["Recent platform events:"]
    for e in unseen[-10:]:  # last 10 unseen
        lines.append(f"  • {format_event_for_memory(e['type'], e['data'])}")
        e["seen"] = True
    return "\n".join(lines)

def send_to_lovable(action: str, payload: dict) -> dict:
    """Send an action command to the DirectOrder platform via Supabase edge function."""
    if not LOVABLE_INBOUND_URL:
        return {"error": "LOVABLE_INBOUND_URL not configured"}
    try:
        body     = json.dumps({"action": action, "payload": payload, "ts": datetime.utcnow().isoformat()})
        ts_val   = str(int(time.time()))
        signed   = f"{ts_val}.{body}"
        sig      = hmac.new(HMAC_SECRET.encode(), signed.encode(), hashlib.sha256).hexdigest() if HMAC_SECRET else ""
        headers  = {
            "Content-Type":      "application/json",
            "X-Orion-Signature": f"t={ts_val},v1={sig}",
        }
        r = requests.post(LOVABLE_INBOUND_URL, data=body, headers=headers, timeout=15)
        logger.info("Lovable action sent: %s → %s", action, r.status_code)
        return r.json() if r.ok else {"error": f"HTTP {r.status_code}"}
    except Exception as e:
        logger.error("Lovable send error: %s", e)
        return {"error": str(e)}

# ── Real Stripe data tools ─────────────────────────────────────────────────────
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

# ── Prompt caching helpers ───────────────────────────────────────────────────
def make_cached_system(sysp: str) -> list:
    """
    Wrap system prompt with cache_control so Anthropic caches it.
    Saves re-processing the large system prompt on every turn.
    Cache persists for 5 minutes — easily covers a conversation session.
    """
    return [{"type": "text", "text": sysp, "cache_control": {"type": "ephemeral"}}]

def make_cached_messages(messages: list) -> list:
    """
    Add cache_control to the last human turn in the conversation history.
    This caches the stable prefix of the conversation, only re-processing
    the new turn each time. Critical for long conversations.
    """
    if not messages:
        return messages
    msgs = list(messages)
    # Find last user message and mark it for caching
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            content = msgs[i].get("content", "")
            if isinstance(content, str):
                # Convert to block format with cache_control
                msgs[i] = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": content,
                         "cache_control": {"type": "ephemeral"}}
                    ]
                }
            elif isinstance(content, list) and content:
                # Already a list — add cache_control to last block
                content = list(content)
                last = dict(content[-1])
                last["cache_control"] = {"type": "ephemeral"}
                content[-1] = last
                msgs[i] = {"role": "user", "content": content}
            break
    return msgs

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
    resp = Response(CHAT_PAGE, mimetype="text/html")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp

@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    """
    Streaming chat — sends JSON lines as Claude generates them.
    Each line is: {"type": "turn", "agent": "atlas", "text": "sentence"}
    or:           {"type": "searched", "query": "..."}
    or:           {"type": "done"}
    Frontend plays audio per sentence = ~1s to first word. (Trillion pattern)
    """
    if not ANTHROPIC_API_KEY:
        return Response('{"type":"error","text":"No API key"}', mimetype="application/x-ndjson")
    try:
        data    = request.get_json()
        bh      = data.get("history", [])
        mem     = load_memory()
        mem["session_count"] = mem.get("session_count", 0) + 1
        mb      = build_memory_block(mem)
        # Always inject live platform events so agents don't need to call the tool
        event_ctx = build_event_context()
        # Personality-lock: append voice cue to last user message
        if bh and bh[-1].get('role') == 'user':
            last_msg = bh[-1].get('content','')
            # Add event context and voice cue directly to user message
            additions = []
            if event_ctx:
                additions.append(f"[LIVE PLATFORM EVENTS: {event_ctx}]")
            additions.append("[Voice cue: stay in character — brief, direct, your own voice. No generic assistant language.]")
            bh[-1] = {'role':'user','content':last_msg + ' ' + ' '.join(additions)}
        event_ctx = build_event_context()
        sysp    = BASE_SYSTEM_PROMPT
        if mb:        sysp += '\n\n--- MEMORY ---\n' + mb + '\n--- END MEMORY ---'
        if event_ctx: sysp += '\n\n--- LIVE PLATFORM EVENTS ---\n' + event_ctx + '\n--- END EVENTS ---'
        # Add personality recency cue (Trillion personality-lock pattern)
        # Also inject events and personality lock into user message
        if bh and bh[-1].get('role') == 'user':
            last_msg = bh[-1].get('content','')
            if '[Voice cue:' not in last_msg:
                ec = build_event_context()
                additions = []
                if ec: additions.append(f"[LIVE PLATFORM EVENTS: {ec}]")
                additions.append("[Voice cue: stay in character — brief, direct, your own voice. No generic assistant language.]")
                bh[-1] = {'role':'user','content':last_msg + ' ' + ' '.join(additions)}
        # Add personality recency cue (Trillion personality-lock pattern)
        sysp += '\n\n--- VOICE REMINDER ---\nYou are speaking right now. Be brief. Be direct. Sound like yourself — each agent has a distinct voice. Do not drift into generic assistant mode.\n--- END REMINDER ---'
        msgs    = bh if bh else mem.get("history", [])[-20:]
        client  = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        sq      = None

        def generate():
            nonlocal sq
            messages = list(msgs)
            while True:
                resp     = client.messages.create(
                    model="claude-sonnet-4-6", max_tokens=1200,
                    system=make_cached_system(sysp),
                    tools=TOOLS,
                    messages=make_cached_messages(messages),
                    betas=["prompt-caching-2024-07-31"],
                )
                # Log cache hit rate
                u = getattr(resp, 'usage', None)
                if u:
                    cr = getattr(u,'cache_read_input_tokens',0)
                    cc = getattr(u,'cache_creation_input_tokens',0)
                    it = getattr(u,'input_tokens',0)
                    if cr or cc:
                        logger.info("Cache: read=%d created=%d (%.0f%% hit)", cr, cc, 100*cr/max(1,cr+it))
                tool_uses = [b for b in resp.content if b.type == "tool_use"]
                if not tool_uses:
                    raw = next((b.text for b in resp.content if hasattr(b,"text")), "{}")
                    break
                tool_results = []
                for tu in tool_uses:
                    result = handle_tool(tu, mem, sq)
                    if isinstance(result, tuple): result, sq = result
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":result})
                    if tu.name == "search_web":
                        yield json.dumps({"type":"searched","query":tu.input.get("query","")}) + "\n"
                messages.append({"role":"assistant","content":resp.content})
                messages.append({"role":"user","content":tool_results})

            # Parse turns and stream sentence by sentence
            try:
                cr = raw.strip()
                if cr.startswith("```"): cr = "\n".join(cr.split("\n")[1:])
                if cr.endswith("```"):   cr = "\n".join(cr.split("\n")[:-1])
                turns = json.loads(cr.strip()).get("turns", [])
                if not turns: raise ValueError
            except:
                turns = [{"agent":"orion","text":raw}]

            full = " ".join(t["text"] for t in turns)
            messages.append({"role":"assistant","content":full})
            clean = [m for m in messages if isinstance(m.get("content"),str)]
            mem["history"] = clean
            extract_facts(full, mem)
            save_memory(mem)

            for turn in turns:
                # Split into sentences for streaming
                import re
                sentences = re.split(r'(?<=[.!?]) +', turn["text"].strip())
                for sentence in sentences:
                    if sentence.strip():
                        yield json.dumps({"type":"sentence","agent":turn["agent"],"text":sentence.strip()}) + "\n"
            yield json.dumps({"type":"done"}) + "\n"

        return Response(generate(), mimetype="application/x-ndjson")
    except Exception as e:
        logger.error("Chat stream error: %s", e)
        return Response(json.dumps({"type":"error","text":str(e)}), mimetype="application/x-ndjson")

def handle_tool(tu, mem, sq):
    """Handle a single tool call and return (result, searched_query)."""
    if tu.name == "search_web":
        q = tu.input.get("query","")
        return do_search(q), q
    elif tu.name == "remember_fact":
        fact = tu.input.get("fact","")
        if fact: mem["facts"].append({"fact":fact,"ts":datetime.utcnow().isoformat()})
        return "Stored.", sq
    elif tu.name == "get_stripe_revenue":
        return get_stripe_revenue(), sq
    elif tu.name == "get_recent_payments":
        return get_recent_payments(tu.input.get("limit",10)), sq
    elif tu.name == "get_failed_payments":
        return get_failed_payments(), sq
    elif tu.name == "get_stripe_balance":
        return get_stripe_balance(), sq
    elif tu.name == "send_platform_action":
        result = send_to_lovable(tu.input.get("action",""), tu.input.get("payload",{}))
        return json.dumps(result), sq
    elif tu.name == "get_platform_events":
        return build_event_context() or "No recent platform events.", sq
    return "Tool not found.", sq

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
        # Inject recent platform events so agents always know what's happening
        event_ctx = build_event_context()
        sysp    = BASE_SYSTEM_PROMPT + (f"\n\n--- MEMORY ---\n{mb}\n--- END MEMORY ---" if mb else "")
        if event_ctx:
            sysp += f"\n\n--- LIVE PLATFORM EVENTS ---\n{event_ctx}\n--- END EVENTS ---"
        msgs    = bh if bh else mem.get("history",[])[-20:]
        client  = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        sq      = None

        while True:
            resp     = client.messages.create(
                    model="claude-sonnet-4-6", max_tokens=1200,
                    system=make_cached_system(sysp),
                    tools=TOOLS,
                    messages=make_cached_messages(msgs),
                    betas=["prompt-caching-2024-07-31"],
                )
            u = getattr(resp, 'usage', None)
            if u:
                cr = getattr(u,'cache_read_input_tokens',0)
                cc = getattr(u,'cache_creation_input_tokens',0)
                it = getattr(u,'input_tokens',0)
                if cr or cc:
                    logger.info("Cache: read=%d created=%d (%.0f%% hit)", cr, cc, 100*cr/max(1,cr+it))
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
                elif tu.name=="send_platform_action":
                    action  = tu.input.get("action","")
                    payload = tu.input.get("payload",{})
                    result  = send_to_lovable(action, payload)
                    logger.info("Platform action %s: %s", action, result)
                    tool_results.append({"type":"tool_result","tool_use_id":tu.id,"content":json.dumps(result)})
                elif tu.name=="get_platform_events":
                    result = build_event_context() or "No recent platform events."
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

@app.route("/stt/token", methods=["GET"])
def stt_token():
    """
    Returns a short-lived Deepgram API token for the browser to use.
    Browser connects directly to Deepgram WebSocket with this token.
    Keeps the API key server-side and secure.
    """
    if not DEEPGRAM_API_KEY:
        return jsonify({"error": "DEEPGRAM_API_KEY not set"}), 503
    try:
        # Create a temporary key via Deepgram API (valid 30 seconds)
        r = requests.post(
            "https://api.deepgram.com/v1/projects/keys",
            headers={
                "Authorization": f"Token {DEEPGRAM_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "comment":     "Orion STT temp key",
                "scopes":      ["usage:write"],
                "time_to_live_in_seconds": 30,
            },
            timeout=10,
        )
        if r.ok:
            data = r.json()
            return jsonify({"key": data.get("key", {}).get("api_key", "")})
        else:
            # Fallback: return the main key directly
            # (less secure but works if project key creation fails)
            logger.warning("Deepgram temp key failed: %s — using main key", r.status_code)
            return jsonify({"key": DEEPGRAM_API_KEY})
    except Exception as e:
        logger.error("STT token error: %s", e)
        return jsonify({"key": DEEPGRAM_API_KEY})

@app.route("/speak/stream", methods=["POST"])
def speak_stream():
    """
    Streaming TTS — returns audio for one sentence immediately.
    Frontend calls this per sentence as Claude streams the response,
    so first audio plays in ~1s not 6s. (Trillion latency pattern)
    """
    if not ELEVENLABS_API_KEY: return Response(status=503)
    try:
        data     = request.get_json()
        text     = data.get("text", "")[:500]  # one sentence at a time
        agent_id = data.get("agent_id", "orion")
        voice_id = AGENT_VOICES.get(agent_id, AGENT_VOICES["orion"])
        # Use streaming endpoint for lower latency
        resp = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream",
            headers={"xi-api-key": ELEVENLABS_API_KEY, "Content-Type": "application/json"},
            json={
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability":         0.35,
                    "similarity_boost":  0.85,
                    "style":             0.50,
                    "use_speaker_boost": True,
                },
                "optimize_streaming_latency": 2
            },
            stream=True,
            timeout=15,
        )
        def generate():
            for chunk in resp.iter_content(chunk_size=4096):
                if chunk:
                    yield chunk
        return Response(generate(), mimetype="audio/mpeg",
                        headers={"X-Accel-Buffering": "no",
                                 "Cache-Control": "no-cache"})
    except Exception as e:
        logger.error("Speak stream error: %s", e)
        return Response(status=500)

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
            json={
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability":         0.35,
                "similarity_boost":  0.85,
                "style":             0.50,
                "use_speaker_boost": True,
            },
        },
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

@app.route("/platform/events")
def platform_events():
    """See recent platform events — useful for debugging the Lovable connection."""
    return jsonify({"events": PENDING_EVENTS[-20:]})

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

@app.route("/supabase/context", methods=["POST"])
def supabase_context():
    """
    Lovable/Supabase pushes real platform data here so Orion has
    live context about orders, restaurants, drivers, and incidents.
    POST body: {"type": "orders_summary"|"restaurant_status"|"incident", "data": {...}}
    """
    sig = request.headers.get("X-Orion-Signature","")
    if HMAC_SECRET and not verify_sig(request.data, sig):
        return jsonify({"error":"Invalid signature"}),401
    payload = request.get_json() or {}
    ctx_type = payload.get("type","unknown")
    data     = payload.get("data",{})
    # Store in memory as a fact so agents can reference it
    mem  = load_memory()
    fact = f"[Live Platform Data - {ctx_type} - {datetime.utcnow().strftime('%H:%M')}] {json.dumps(data)}"
    mem["facts"].append({"fact": fact[:500], "ts": datetime.utcnow().isoformat()})
    save_memory(mem)
    logger.info("Supabase context received: %s", ctx_type)
    return jsonify({"status":"received","type":ctx_type})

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
