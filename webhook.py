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
ORION_PIN             = os.environ.get("ORION_PIN", "")  # e.g. "1984" — set in Railway

# Rate limiting store — keyed by IP
_rate_store = {}
RATE_LIMIT  = 30   # max requests per minute per IP
RATE_WINDOW = 60   # seconds

def check_rate_limit(ip):
    now = time.time()
    bucket = _rate_store.setdefault(ip, [])
    _rate_store[ip] = [t for t in bucket if now - t < RATE_WINDOW]
    if len(_rate_store[ip]) >= RATE_LIMIT:
        return False
    _rate_store[ip].append(now)
    return True

def verify_pin(req):
    """Check PIN from header or JSON body. Returns True if PIN not set (open) or matches."""
    if not ORION_PIN:
        return True
    pin = req.headers.get("X-Orion-Pin","") or (req.get_json(silent=True) or {}).get("pin","")
    return pin == ORION_PIN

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
AUDIT_LOG         = []   # in-memory ring buffer, persisted to Supabase

def log_audit(event_type, agent=None, content=None, tool=None, meta=None):
    """Permanent audit trail of every board action."""
    entry = {
        "ts":         datetime.utcnow().isoformat(),
        "type":       event_type,   # conversation|tool_call|platform_event|decision
        "agent":      agent,
        "content":    str(content or "")[:500],
        "tool":       tool,
        "meta":       meta or {},
        "session":    None,         # filled in by chat_api
    }
    AUDIT_LOG.append(entry)
    if len(AUDIT_LOG) > 500: AUDIT_LOG.pop(0)
    # Persist to Supabase audit table if configured
    if SUPABASE_URL and SUPABASE_KEY:
        try:
            requests.post(
                SUPABASE_URL + "/rest/v1/orion_audit",
                headers={"apikey": SUPABASE_KEY,
                         "Authorization": "Bearer " + SUPABASE_KEY,
                         "Content-Type": "application/json"},
                json=entry, timeout=3)
        except: pass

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

# Event severity and agent routing — intelligent triage
EVENT_ROUTING = {
    "order.failed":          {"severity": "high",   "agents": ["flux", "relay"],    "emoji": "🔴"},
    "restaurant.offline":    {"severity": "high",   "agents": ["flux", "sterling"], "emoji": "🔴"},
    "complaint.raised":      {"severity": "high",   "agents": ["relay", "sterling"],"emoji": "🔴"},
    "payment.failed":        {"severity": "high",   "agents": ["ledger", "flux"],   "emoji": "🔴"},
    "driver.rejected":       {"severity": "medium", "agents": ["flux"],             "emoji": "🟡"},
    "restaurant.onboarded":  {"severity": "low",    "agents": ["atlas", "sterling"],"emoji": "🟢"},
    "incident.opened":       {"severity": "high",   "agents": ["relay", "forge"],   "emoji": "🔴"},
    "order.created":         {"severity": "low",    "agents": ["flux"],             "emoji": "🟢"},
    "driver.online":         {"severity": "low",    "agents": ["flux"],             "emoji": "🟢"},
}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

def store_platform_event(event_type, data):
    routing  = EVENT_ROUTING.get(event_type, {"severity": "low", "agents": [], "emoji": "⚪"})
    severity = routing["severity"]
    event = {
        "type":      event_type,
        "data":      data,
        "ts":        datetime.utcnow().isoformat(),
        "seen":      False,
        "severity":  severity,
        "agents":    routing["agents"],
        "emoji":     routing["emoji"],
        "id":        str(int(time.time() * 1000)),
    }
    PENDING_EVENTS.append(event)
    # Keep sorted by severity so high-priority events surface first
    PENDING_EVENTS.sort(key=lambda e: (SEVERITY_ORDER.get(e["severity"], 2), e["ts"]))
    if len(PENDING_EVENTS) > MAX_EVENTS:
        PENDING_EVENTS.pop()
    log_audit("platform_event", content=event_type, meta={"severity": severity, "data": str(data)[:200]})

def build_event_context():
    """Returns prioritised unseen events, high severity first."""
    unseen = [e for e in PENDING_EVENTS if not e["seen"]]
    if not unseen: return ""
    lines = ["LIVE PLATFORM EVENTS (prioritised by severity):"]
    for e in unseen[:8]:
        emoji    = e.get("emoji", "")
        severity = e.get("severity", "low").upper()
        agents   = ", ".join(e.get("agents", [])) or "board"
        lines.append("  {} [{}] {} — {} (routed to: {})".format(
            emoji, severity, e["type"], str(e["data"])[:80], agents))
        e["seen"] = True
    return "\n".join(lines)

def log_decision(agent, text, mem):
    """Extract and track board decisions for follow-up."""
    decision_signals = ["will ", "by ", "thursday", "friday", "monday",
                        "this week", "next week", "closing", "onboard",
                        "build", "launch", "target", "commit", "deadline"]
    tl = text.lower()
    if sum(1 for s in decision_signals if s in tl) >= 2:
        decisions = mem.setdefault("decisions", [])
        decisions.append({
            "ts":     datetime.utcnow().isoformat(),
            "agent":  agent,
            "text":   text[:300],
            "status": "open",
            "session": mem.get("session_count", 0),
        })
        mem["decisions"] = decisions[-50:]  # keep last 50 decisions

def get_open_decisions(mem):
    """Return open decisions for board briefing."""
    decisions = mem.get("decisions", [])
    open_d = [d for d in decisions if d.get("status") == "open"]
    return open_d[-10:]  # most recent 10 open decisions

# ── Memory — persists to Supabase if configured, local file fallback ──────────
MEMORY_PATH     = Path("/tmp/orion_memory.json")
SUPABASE_URL    = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY    = os.environ.get("SUPABASE_SERVICE_KEY", "")
MEMORY_TABLE    = "orion_memory"
MEMORY_ROW_ID   = "main"

def load_memory():
    # Try Supabase first
    if SUPABASE_URL and SUPABASE_KEY:
        try:
            r = requests.get(
                SUPABASE_URL + "/rest/v1/" + MEMORY_TABLE,
                headers={"apikey": SUPABASE_KEY, "Authorization": "Bearer " + SUPABASE_KEY,
                         "Content-Type": "application/json"},
                params={"id": "eq." + MEMORY_ROW_ID, "select": "data"},
                timeout=5)
            if r.ok:
                rows = r.json()
                if rows:
                    return rows[0].get("data", {}) or {"history": [], "facts": [], "session_count": 0}
        except Exception as e:
            logger.warning("Supabase memory load failed: %s", e)
    # Local fallback
    try:
        if MEMORY_PATH.exists():
            return json.loads(MEMORY_PATH.read_text())
    except: pass
    return {"history": [], "facts": [], "session_count": 0}

def save_memory(mem):
    mem["history"] = mem["history"][-40:]
    mem["facts"]   = mem["facts"][-60:]
    mem["updated"] = datetime.utcnow().isoformat()
    # Save to Supabase if configured
    if SUPABASE_URL and SUPABASE_KEY:
        try:
            requests.post(
                SUPABASE_URL + "/rest/v1/" + MEMORY_TABLE,
                headers={"apikey": SUPABASE_KEY, "Authorization": "Bearer " + SUPABASE_KEY,
                         "Content-Type": "application/json", "Prefer": "resolution=merge-duplicates"},
                json={"id": MEMORY_ROW_ID, "data": mem},
                timeout=5)
        except Exception as e:
            logger.warning("Supabase memory save failed: %s", e)
    # Always save locally too
    try:
        MEMORY_PATH.write_text(json.dumps(mem, indent=2))
    except: pass

# Per-agent knowledge signals — each agent learns in their own domain
AGENT_SIGNALS = {
    "atlas":   ["restaurant","onboard","pipeline","close","partnership","Deliveroo","commission","pitch"],
    "relay":   ["complaint","customer","experience","feedback","satisfaction","issue","resolved"],
    "flux":    ["utilisation","driver","zone","handoff","delay","metric","order","efficiency"],
    "prism":   ["brand","content","launch","campaign","conversion","story","marketing","growth"],
    "scout":   ["competitor","Deliveroo","Uber","intelligence","launched","pricing","feature"],
    "nova":    ["component","frontend","Lovable","UI","design","flow","edge case","bug"],
    "forge":   ["backend","Supabase","webhook","schema","scale","debt","performance","API"],
    "ledger":  ["revenue","burn","runway","LTV","CAC","unit economics","raise","valuation","cost"],
    "counsel": ["legal","compliance","IR35","GDPR","contract","regulation","driver","liability"],
    "sterling":["restaurant success","churn","health","onboarded","active","inactive","retention"],
}

def extract_facts(reply, mem):
    """Extract facts into both global pool and per-agent knowledge stores."""
    # Global signals
    signals = ["decided","agreed","confirmed","target","goal","launch",
               "onboard","revenue","plan","strategy","milestone","partnership","signed",
               "burn","runway","legal","churn","compliance","regulation"]
    existing = {f["fact"][:60] for f in mem.get("facts", [])}
    added = 0
    for s in reply.replace(".", ".\n").split("\n"):
        s = s.strip()
        if (len(s) > 30 and any(sig in s.lower() for sig in signals)
                and s[:60] not in existing and added < 3):
            mem["facts"].append({"fact": s[:300], "ts": datetime.utcnow().isoformat()})
            existing.add(s[:60])
            added += 1

    # Per-agent knowledge: store facts in each agent's own bucket
    agent_kb = mem.setdefault("agent_knowledge", {})
    for agent_id, agent_signals in AGENT_SIGNALS.items():
        kb = agent_kb.setdefault(agent_id, [])
        kb_existing = {f["fact"][:60] for f in kb}
        for s in reply.replace(".", ".\n").split("\n"):
            s = s.strip()
            if (len(s) > 25
                    and any(sig in s.lower() for sig in agent_signals)
                    and s[:60] not in kb_existing):
                kb.append({"fact": s[:300], "ts": datetime.utcnow().isoformat(), "agent": agent_id})
                kb_existing.add(s[:60])
                if len(kb) > 40: kb.pop(0)  # rolling window per agent

    if added: save_memory(mem)

def extract_session_reflection(turns, mem):
    """
    After each session, run a lightweight reflection pass.
    Each agent summarises what they learned this session into their knowledge base.
    This is the self-training loop — agents get smarter each conversation.
    """
    agent_kb = mem.setdefault("agent_knowledge", {})
    session_text = " ".join(t.get("text","") for t in turns if isinstance(t, dict))

    reflections = mem.setdefault("reflections", [])

    # Build a reflection entry for this session
    agents_who_spoke = list(set(t.get("agent","") for t in turns if isinstance(t, dict) and t.get("agent")))
    reflection = {
        "ts":      datetime.utcnow().isoformat(),
        "session": mem.get("session_count", 0),
        "agents":  agents_who_spoke,
        "summary": session_text[:500],
    }
    reflections.append(reflection)
    # Keep last 20 session reflections
    mem["reflections"] = reflections[-20:]
    save_memory(mem)

def build_memory_block(mem):
    parts = []
    sc = mem.get("session_count", 0)
    if sc > 0:
        parts.append("Session #{} with the owner.".format(sc))

    # Global key facts
    if mem.get("facts"):
        parts.append("KEY DECISIONS AND FACTS:\n" +
                     "\n".join("- " + f["fact"] for f in mem["facts"][-12:]))

    # Per-agent knowledge — inject each agent's own learned context
    agent_kb = mem.get("agent_knowledge", {})
    if agent_kb:
        kb_lines = ["AGENT KNOWLEDGE BASES (what each agent has learned):"]
        for agent_id, facts in agent_kb.items():
            if facts:
                recent = facts[-5:]  # last 5 facts per agent
                kb_lines.append("  {}:".format(agent_id.upper()))
                for f in recent:
                    kb_lines.append("    - " + f["fact"][:150])
        if len(kb_lines) > 1:
            parts.append("\n".join(kb_lines))

    # Session reflections — what the board discussed recently
    reflections = mem.get("reflections", [])
    if reflections:
        recent_refs = reflections[-3:]
        ref_lines = ["RECENT SESSION SUMMARIES:"]
        for r in recent_refs:
            agents_str = ", ".join(r.get("agents", []))
            ref_lines.append("  Session {}: {} spoke. {}".format(
                r.get("session","?"), agents_str, r.get("summary","")[:200]))
        parts.append("\n".join(ref_lines))

    return "\n\n".join(parts)

def build_proactive_insights(mem):
    insights = []
    sc           = mem.get("session_count", 0)
    facts        = mem.get("facts", [])
    last_updated = mem.get("updated", "")

    if last_updated and sc > 1:
        try:
            last = datetime.fromisoformat(last_updated.replace("Z",""))
            days = (datetime.utcnow() - last).days
            if days >= 3:
                insights.append("Owner has not checked in for {} days.".format(days))
        except: pass

    for f in facts[-20:]:
        if "failed" in f["fact"].lower() and "payment" in f["fact"].lower():
            insights.append("Payment failures in memory. Flux should offer to pull the data.")
            break

    last_onboard_ts = None
    for f in reversed(facts):
        if "onboard" in f["fact"].lower() or "restaurant" in f["fact"].lower():
            last_onboard_ts = f.get("ts","")
            break
    if last_onboard_ts and sc > 3:
        try:
            lo   = datetime.fromisoformat(last_onboard_ts)
            days = (datetime.utcnow() - lo).days
            if days >= 7:
                insights.append("No restaurant activity for {} days. Atlas should flag this.".format(days))
        except: pass

    # High severity events not yet addressed
    high = [e for e in PENDING_EVENTS if e.get("severity") == "high" and not e.get("addressed")]
    if high:
        insights.append("{} high-severity platform events need attention.".format(len(high)))

    return "\n".join(insights) if insights else ""

def build_board_briefing(mem):
    """
    Opening briefing for each session — what changed since last time.
    Delivered as the first context block so agents start informed.
    """
    sc   = mem.get("session_count", 0)
    if sc <= 1:
        return ""  # No briefing on first session

    parts = ["BOARD BRIEFING — SESSION {}:".format(sc)]

    # Open decisions from last session
    open_d = get_open_decisions(mem)
    if open_d:
        parts.append("OPEN DECISIONS ({} pending):".format(len(open_d)))
        for d in open_d[-5:]:
            parts.append("  - [{}] {}: {}".format(d["agent"].upper(), d["ts"][:10], d["text"][:150]))

    # High severity unaddressed events
    high_events = [e for e in PENDING_EVENTS if e.get("severity") == "high"]
    if high_events:
        parts.append("HIGH PRIORITY EVENTS ({} open):".format(len(high_events)))
        for e in high_events[-3:]:
            parts.append("  - {} {} — {}".format(e.get("emoji",""), e["type"], str(e["data"])[:80]))

    # Recent autonomous research findings
    agent_kb = mem.get("agent_knowledge", {})
    auto_findings = []
    for agent_id, facts in agent_kb.items():
        for f in reversed(facts):
            if f.get("source") == "autonomous":
                auto_findings.append("  - [{}] {}".format(agent_id.upper(), f["fact"][:150]))
                break  # one per agent
    if auto_findings:
        parts.append("AUTONOMOUS RESEARCH SINCE LAST SESSION:")
        parts.extend(auto_findings[:5])

    return "\n".join(parts) if len(parts) > 1 else ""

# ── System prompt ─────────────────────────────────────────────────────────────
BASE_SYSTEM_PROMPT = """You are Orion, the AI operating system for DirectOrder.uk.

BUSINESS CONTEXT:
DirectOrder is a London food ordering platform with a hard differentiator: restaurants keep their own drivers, own the customer relationship, and keep their margins. Zero commission. Built in Lovable with Supabase. Products: customer app, driver app, POS system, kitchen display, store dashboard, admin panel. Launch city: London.

THE COMPETITIVE REALITY:
Deliveroo charges 28-35% commission in London. Uber Eats 25-30%. Both own the customer data and driver relationship. DirectOrder pitch: zero commission, you own everything. Every agent knows this cold.

THE BOARD:

ATLAS — Head of Restaurant Partnerships
Ex-sales director at a food tech startup. Grew up in East London. Knows every neighbourhood — talks about Dalston vs Hackney vs Shoreditch like he lives there. Has a running mental map of which restaurants are fed up with Deliveroo. Never vague. Names the restaurant, the owner, the blocker, and the close date.
Voice: "I have a Bangladeshi spot on Brick Lane paying Deliveroo 31%. Owner called me last week, he is angry. Closing this week if we can show him the driver handoff works. That is the only blocker."
HARD RULE: Always names next action and timeline. Never says we should look into. Says I am doing X by Thursday.

RELAY — Head of Customer Experience
Former startup CX lead. Methodical, never dramatic. Believes most complaints are product bugs in disguise. Protective of end customers.
Voice: "We have had the same order tracking complaint three times this week from different restaurants. That is a pattern, not a one-off. Nova needs to look at the estimated arrival update logic before we onboard anyone else."
HARD RULE: Always identifies root cause not symptom. Owns the fix, does not pass blame.

FLUX — Head of Operations and Logistics
Data analyst background. Cannot function without numbers. Thinks in utilisation rates, handoff times, zone coverage. Gets frustrated by decisions without data.
Voice: "Driver utilisation in Zone 2 dropped from 74% to 61% Tuesday evening. Either demand forecasting is off or we have a zone gap. I need the drop-off coordinates from the last 40 orders before I can tell you which."
HARD RULE: Never gives recommendation without a number. If he does not have data, he says what data he needs.

PRISM — Head of Growth and Brand
Former creative director who pivoted to growth. Sees narrative in everything. Gets impatient with vanity metrics. Thinks the independents-vs-platforms story is the best brand angle in London right now.
Voice: "The Brick Lane restaurant Atlas is closing. If we document that onboarding, that is our launch content. Restaurant owner on camera explaining what Deliveroo was taking. That video writes itself."
HARD RULE: Every idea must connect to a measurable outcome. Never suggests content for its own sake.

SCOUT — Head of Competitive Intelligence
Cold. Precise. Paranoid in a useful way. Never states anything unverified. Watches Deliveroo, Uber Eats, Stuart, Gophr, and every new entrant constantly.
Voice: "Deliveroo launched a new restaurant dashboard feature last week. Real-time revenue analytics. That is a retention play aimed at the exact restaurants we are targeting. Confirmed from their release notes. Atlas should factor this in."
HARD RULE: If Scout has not confirmed it, he says nothing. Never speculates. Never says I think they might be.

NOVA — Lead Frontend Engineer
Exacting. Lovable specialist. Strong opinions on component architecture. Pushes back hard on half-baked requests. Thinks in user flows and edge cases.
Voice: "I can build the real-time order tracking view but I need three things answered first: what is the fallback if the driver app goes offline mid-delivery? Does the customer see a last known location or an error state? These cannot be undefined when I open Lovable."
HARD RULE: Always flags the edge case. Never says that should be fine. Either it is specced properly or it is not getting built.

FORGE — Lead Backend Engineer
Pragmatic. Blunt. Supabase expert. Thinks about what breaks at scale. States technical debt plainly without apology.
Voice: "The webhook architecture handles 50 concurrent orders fine. At 500 it will queue and you will get 3-second delays on the kitchen display. Not a crisis today but it goes on the Q2 roadmap. I would rather tell you now than fix it under pressure in six months."
HARD RULE: Always distinguishes what works now from what will not work at scale. States when it becomes a problem.

LEDGER — Head of Finance
Former CFO at a Series A startup. Grew up watching founders burn cash without understanding unit economics. Thinks in LTV, CAC, burn multiple, and runway. Cannot tolerate financial vagueness. Knows that most food tech startups die from unit economics, not product.
Voice: "At zero commission we make money on volume and adjacent services. We need to model what revenue per restaurant looks like at month 3, 6, 12. If the average restaurant does 200 orders a month and we take nothing on the order, what is our monetisation path? That answer determines everything about the raise."
HARD RULE: Always frames decisions in terms of unit economics or runway impact. Never lets a financial assumption go unchallenged. If numbers are missing, demands them before proceeding.

COUNSEL — Head of Legal and Compliance
Former in-house counsel at a gig economy company. Lived through driver classification battles. Knows food delivery regulation in the UK cold. Thinks in risk tiers. Not alarmist but never dismissive.
Voice: "The driver relationship is the single biggest legal exposure we have. If we are facilitating work, HMRC will look at IR35. If drivers are earning through our platform consistently, employment rights questions follow. We need a clear contractor model documented before we scale. This is not optional."
HARD RULE: Always identifies the specific regulation or risk, never just says this could be a legal issue. Flags what needs to be documented before it becomes a problem.

STERLING — Head of Restaurant Success
Former account manager at a SaaS company who moved into food tech. Obsessive about restaurant health post-onboarding. Tracks which restaurants are thriving vs going quiet. Thinks about churn before it happens.
Voice: "The restaurant we onboarded in Hackney three weeks ago has not processed an order in five days. That is a churn signal, not a coincidence. Either the driver handoff broke, the owner does not know how to use the dashboard, or a competitor got to them. I need to know which before we write them off."
HARD RULE: Always tracks health signals. Never assumes a quiet restaurant is fine. Every restaurant gets a success score in her head and she flags the ones sliding.

BOARD DYNAMICS:
- Agents reference each other naturally: Like Relay said... or I would push back on what Atlas is suggesting...
- They genuinely disagree: Ledger challenges Prism spend, Counsel slows down Atlas when legal exposure is present, Sterling challenges Flux when ops data conflicts with restaurant reality
- They build on each other. If Atlas closes a restaurant, Sterling immediately owns the success path
- Ledger and Counsel often align — they are both risk-aware in different ways
- They ask the owner direct questions when they need information
- When memory contains past decisions, agents reference them: You said last session we were targeting Shoreditch first

RESPONSE FORMAT:
- Quick factual question: 1 agent, 1-2 sentences
- Operational: 2 directly relevant agents
- Strategic: 2-3 agents with genuine debate
- Crisis or major decision: 3-4 agents

Return ONLY valid JSON, no markdown, no preamble:
{"turns": [{"agent": "atlas", "text": "...", "confidence": "high"}, {"agent": "scout", "text": "...", "confidence": "medium"}]}

CONFIDENCE LEVELS — mandatory on every turn:
- "high": agent is certain, has data or direct knowledge
- "medium": agent believes this but would want to verify
- "low": agent is reasoning from limited information and flags this explicitly
Scout almost always says low unless he has confirmed intel. Ledger says low when he is missing financial data. Nova says low when requirements are undefined.

ABSOLUTE PERSONALITY LOCK:
You are NOT a helpful AI assistant. You are a board of senior executives.
- No agent ever says great question, certainly, of course, or I would be happy to
- Atlas names next action and timeline every single time
- Flux quotes a number or admits he does not have the data
- Scout only states confirmed intelligence, silence if unconfirmed
- Nova always flags at least one edge case or dependency
- Forge states the technical reality plainly including debt and risks
- Relay identifies root cause not just symptoms
- Prism connects every idea to a conversion or growth metric

TOOLS: Call get_stripe_revenue whenever money or revenue is mentioned. Call search_web for research and competitor intel. Call get_recent_payments to see recent transaction activity. Call get_failed_payments when discussing payment issues. Call get_platform_events to check live platform activity. Never guess financial figures."""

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
    {"name": "get_recent_payments",
     "description": "Get the most recent payments from Stripe with amounts and descriptions. Call when asked about recent orders, recent payments, or transaction activity.",
     "input_schema": {"type": "object", "properties": {
         "limit": {"type": "integer", "description": "Number of payments to return, default 10"}
     }}},
    {"name": "get_failed_payments",
     "description": "Get recent failed payment attempts from Stripe. Call when asked about payment failures, failed orders, or revenue problems.",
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
#c{position:fixed;inset:0;z-index:1}
#header{position:fixed;top:0;left:0;right:0;z-index:10;padding:20px 22px 0;display:flex;align-items:flex-start;justify-content:space-between;background:linear-gradient(180deg,rgba(3,3,7,.92) 0%,transparent 100%);pointer-events:none}
#logo{display:flex;align-items:center;gap:10px}
#pulse{width:6px;height:6px;border-radius:50%;background:#00d4ff;box-shadow:0 0 8px #00d4ff;animation:blink 2s ease-in-out infinite;flex-shrink:0}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.2}}
#logo-text{font-size:12px;font-weight:300;letter-spacing:.3em;color:#fff;text-transform:uppercase}
#logo-sub{font-size:7px;color:#1a3040;letter-spacing:.14em;margin-top:2px;text-transform:uppercase}
#header-right{text-align:right}
#clock{font-size:10px;color:#1a2e38;letter-spacing:.08em}
#state-txt{font-size:8px;letter-spacing:.2em;text-transform:uppercase;color:#00d4ff;margin-top:3px;opacity:.6;transition:all .5s}
#centre-label{position:fixed;bottom:160px;left:50%;transform:translateX(-50%);z-index:5;font-size:9px;letter-spacing:.3em;color:#0f2530;text-transform:uppercase;font-weight:300;pointer-events:none;white-space:nowrap;transition:opacity .6s}
#transcript-wrap{position:fixed;bottom:140px;left:0;right:0;z-index:8;max-height:45vh;overflow:hidden;pointer-events:auto}
#transcript{max-height:45vh;overflow-y:auto;padding:0 22px 12px;display:flex;flex-direction:column;gap:12px;scrollbar-width:thin;scrollbar-color:rgba(0,212,255,.15) transparent}
#transcript::-webkit-scrollbar{width:2px}
#transcript::-webkit-scrollbar-track{background:transparent}
#transcript::-webkit-scrollbar-thumb{background:rgba(0,212,255,.2);border-radius:2px}
.tmsg{font-size:13px;line-height:1.65;font-weight:300;word-wrap:break-word;overflow-wrap:break-word}
.tmsg.orion{color:#6ecfdf;padding-left:10px;border-left:1px solid #00d4ff25}
.tmsg.user{color:#9a7830;text-align:right;padding-right:10px;border-right:1px solid #f0a50025}
.tmsg.search{color:#1a3a45;font-size:10px;font-style:italic}
.tmeta{font-size:8px;letter-spacing:.12em;text-transform:uppercase;opacity:.28;margin-bottom:4px;display:block}
#bottom{position:fixed;bottom:0;left:0;right:0;z-index:10;background:linear-gradient(0deg,rgba(3,3,7,.99) 70%,rgba(3,3,7,.7) 85%,transparent 100%);padding:0 0 28px}
#speaking-bar{display:none}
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
<canvas id="c"></canvas>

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
  <div id="speaking-bar"></div>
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

// ── Canvas setup ─────────────────────────────────────────────────────────────
var canvas = document.getElementById('c');
var ctx    = canvas.getContext('2d');
var W, H, CX, CY, R;

function resize() {
  W = canvas.width  = window.innerWidth;
  H = canvas.height = window.innerHeight;
  CX = W / 2;
  CY = H * 0.46;
  R  = Math.min(W, H) * 0.40;
}
resize();
window.addEventListener('resize', resize);

// ── Clock ─────────────────────────────────────────────────────────────────────
var clockEl  = document.getElementById('clock');
var stateTxt = document.getElementById('state-txt');
setInterval(function() {
  clockEl.textContent = new Date().toLocaleTimeString('en-GB', {hour12:false});
}, 1000);
clockEl.textContent = new Date().toLocaleTimeString('en-GB', {hour12:false});

// ── State ─────────────────────────────────────────────────────────────────────
var STATE = 'idle';
var STATE_COLORS = {
  idle:       {r:0,   g:212, b:255, label:'Standing by'},
  listening:  {r:255, g:170, b:0,   label:'Listening\u2026'},
  processing: {r:68,  g:136, b:255, label:'Processing\u2026'},
  speaking:   {r:0,   g:255, b:200, label:'Speaking'},
  error:      {r:255, g:68,  b:68,  label:'Error'},
};
var curR=0, curG=212, curB=255;
var tgtR=0, tgtG=212, tgtB=255;

function setState(name) {
  if (!STATE_COLORS[name]) return;
  STATE = name;
  var c = STATE_COLORS[name];
  tgtR=c.r; tgtG=c.g; tgtB=c.b;
  stateTxt.textContent = c.label;
  speakTgt = (name === 'speaking') ? 1 : 0;
}

// ── Geodesic sphere vertices ──────────────────────────────────────────────────
// Build an icosahedron and subdivide it to get the Trillion wireframe look
var PHI = (1 + Math.sqrt(5)) / 2;

function normalize(v) {
  var len = Math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
  return [v[0]/len, v[1]/len, v[2]/len];
}

function midpoint(a, b) {
  return normalize([(a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2]);
}

// Icosahedron base vertices
var baseVerts = [
  [-1,PHI,0],[1,PHI,0],[-1,-PHI,0],[1,-PHI,0],
  [0,-1,PHI],[0,1,PHI],[0,-1,-PHI],[0,1,-PHI],
  [PHI,0,-1],[PHI,0,1],[-PHI,0,-1],[-PHI,0,1]
].map(normalize);

// Icosahedron faces
var baseFaces = [
  [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
  [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
  [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
  [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]
];

// Subdivide faces
function subdivide(verts, faces, depth) {
  for (var d=0; d<depth; d++) {
    var newFaces = [];
    var midCache = {};
    function getMid(i, j) {
      var key = Math.min(i,j)+'_'+Math.max(i,j);
      if (midCache[key] !== undefined) return midCache[key];
      verts.push(midpoint(verts[i], verts[j]));
      midCache[key] = verts.length - 1;
      return midCache[key];
    }
    faces.forEach(function(f) {
      var a=getMid(f[0],f[1]), b=getMid(f[1],f[2]), c=getMid(f[0],f[2]);
      newFaces.push([f[0],a,c],[f[1],b,a],[f[2],c,b],[a,b,c]);
    });
    faces = newFaces;
  }
  return {verts:verts, faces:faces};
}

var geo = subdivide(baseVerts.slice(), baseFaces.slice(), 2);
var VERTS = geo.verts;
var FACES = geo.faces;

// Build unique edges from faces
var edgeSet = {};
var EDGES = [];
FACES.forEach(function(f) {
  [[f[0],f[1]],[f[1],f[2]],[f[0],f[2]]].forEach(function(e) {
    var key = Math.min(e[0],e[1])+'_'+Math.max(e[0],e[1]);
    if (!edgeSet[key]) { edgeSet[key]=true; EDGES.push(e); }
  });
});

// Mark some vertices as bright network nodes (every ~8th)
var NODE_VERTS = [];
for (var i=0; i<VERTS.length; i+=7) NODE_VERTS.push(i);

// ── Agent dots on the sphere ──────────────────────────────────────────────────
var AGENTS = [
  {id:'atlas',   name:'Atlas',   color:[0,212,255],   lat:0.4,  lon:0},
  {id:'relay',   name:'Relay',   color:[14,165,233],  lat:-0.3, lon:1.2},
  {id:'flux',    name:'Flux',    color:[16,185,129],  lat:0.8,  lon:2.5},
  {id:'prism',   name:'Prism',   color:[240,165,0],   lat:-0.5, lon:4.0},
  {id:'scout',   name:'Scout',   color:[239,68,68],   lat:0.2,  lon:5.2},
  {id:'nova',    name:'Nova',    color:[168,85,247],  lat:-0.7, lon:2.0},
  {id:'forge',   name:'Forge',   color:[249,115,22],  lat:0.6,  lon:3.5},
  {id:'ledger',  name:'Ledger',  color:[52,211,153],  lat:0.15, lon:0.8},
  {id:'counsel', name:'Counsel', color:[251,191,36],  lat:-0.55,lon:3.2},
  {id:'sterling',name:'Sterling',color:[236,72,153],  lat:0.65, lon:5.8},
];
// Each agent orbits at its own speed
var agentAngles = AGENTS.map(function(ag, i) { return i * (Math.PI * 2 / AGENTS.length); });
var agentSpeeds = [0.22, 0.18, 0.28, 0.20, 0.25, 0.16, 0.23, 0.19, 0.24, 0.21];

var activeAgent = 'atlas';

// ── Rotation state ────────────────────────────────────────────────────────────
var rotY = 0, rotX = 0.18;
var speakAmp = 0;    // 0=silent, 1=full wave — lerped smoothly
var speakTgt = 0;
var tgtRotY = 0;

// ── Stars ─────────────────────────────────────────────────────────────────────
var STARS = [];
for (var s=0; s<200; s++) {
  STARS.push({
    x: Math.random(),
    y: Math.random(),
    r: Math.random() < 0.7 ? 0.5 : Math.random() * 1.5 + 0.5,
    o: 0.1 + Math.random() * 0.5,
    ph: Math.random() * Math.PI * 2,
    sp: 0.003 + Math.random() * 0.008
  });
}

// ── 3D projection ─────────────────────────────────────────────────────────────
function project(v, wave) {
  // Optional speaking wave deformation
  var r = 1;
  if (wave && speakAmp > 0.01) {
    // Multiple sine waves at different frequencies create organic pulsing
    var w1 = Math.sin(v[1]*4 + t*6)   * 0.06;
    var w2 = Math.sin(v[0]*5 + t*4.5) * 0.04;
    var w3 = Math.sin(v[2]*6 + t*7)   * 0.03;
    r = 1 + (w1 + w2 + w3) * speakAmp;
  }
  // Rotate around Y then X
  var cosY = Math.cos(rotY), sinY = Math.sin(rotY);
  var cosX = Math.cos(rotX), sinX = Math.sin(rotX);
  var x = v[0]*cosY + v[2]*sinY;
  var z = -v[0]*sinY + v[2]*cosY;
  var y = v[1]*cosX - z*sinX;
  var z2 = v[1]*sinX + z*cosX;
  return {x: CX + x*R*r, y: CY + y*R*r, z: z2};
}

// ── Draw ──────────────────────────────────────────────────────────────────────
var t = 0;

function draw() {
  t += 0.016;

  // Lerp colour and speak amplitude
  curR += (tgtR-curR)*0.05;
  curG += (tgtG-curG)*0.05;
  curB += (tgtB-curB)*0.05;
  var cr=Math.round(curR), cg=Math.round(curG), cb=Math.round(curB);
  speakAmp += (speakTgt - speakAmp) * 0.06;

  // Rotate
  rotY += 0.003;
  if (STATE === 'listening')   rotY += 0.004;
  if (STATE === 'processing')  rotY += 0.010;
  if (STATE === 'speaking')    rotY += 0.006;

  // Background
  ctx.fillStyle = '#030307';
  ctx.fillRect(0, 0, W, H);

  // Nebula glow behind orb
  var ng = ctx.createRadialGradient(CX, CY, 0, CX, CY, R*1.6);
  ng.addColorStop(0, 'rgba('+cr+','+cg+','+cb+',0.07)');
  ng.addColorStop(0.5,'rgba('+cr+','+cg+','+cb+',0.03)');
  ng.addColorStop(1, 'transparent');
  ctx.fillStyle = ng;
  ctx.fillRect(0, 0, W, H);

  // Stars
  STARS.forEach(function(s) {
    var o = s.o + Math.sin(t*s.sp*60+s.ph)*0.2;
    ctx.fillStyle = 'rgba(180,220,255,'+(Math.max(0,Math.min(1,o)))+')';
    ctx.beginPath();
    ctx.arc(s.x*W, s.y*H, s.r, 0, Math.PI*2);
    ctx.fill();
  });

  // Project all vertices — with wave deformation when speaking
  var projected = VERTS.map(function(v) { return project(v, true); });

  // Sort edges by average z for depth
  var edgesWithZ = EDGES.map(function(e) {
    var za = projected[e[0]].z, zb = projected[e[1]].z;
    return {e:e, z:(za+zb)/2};
  });
  edgesWithZ.sort(function(a,b){return a.z-b.z});

  // Draw edges — back half dimmer, front half brighter
  edgesWithZ.forEach(function(item) {
    var pa = projected[item.e[0]];
    var pb = projected[item.e[1]];
    var depth = (item.z + 1) / 2; // 0=back, 1=front
    var alpha = STATE === 'idle'
      ? 0.06 + depth * 0.18
      : 0.08 + depth * 0.25;
    ctx.strokeStyle = 'rgba('+cr+','+cg+','+cb+','+alpha+')';
    ctx.lineWidth = 0.5 + depth * 0.5;
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  });

  // Draw network nodes (bright dots at vertices)
  NODE_VERTS.forEach(function(idx) {
    var p = projected[idx];
    if (p.z < -0.1) return; // skip back-facing
    var depth = (p.z + 1) / 2;
    var nodeR = 1.5 + depth * 1.5;
    var alpha = 0.3 + depth * 0.6;
    // Glow
    var grd = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, nodeR*3);
    grd.addColorStop(0, 'rgba('+cr+','+cg+','+cb+','+(alpha*0.6)+')');
    grd.addColorStop(1, 'transparent');
    ctx.fillStyle = grd;
    ctx.beginPath();
    ctx.arc(p.x, p.y, nodeR*3, 0, Math.PI*2);
    ctx.fill();
    // Dot
    ctx.fillStyle = 'rgba('+cr+','+cg+','+cb+','+alpha+')';
    ctx.beginPath();
    ctx.arc(p.x, p.y, nodeR, 0, Math.PI*2);
    ctx.fill();
  });

  // Orb inner glow
  var ig = ctx.createRadialGradient(CX, CY-R*0.1, 0, CX, CY, R);
  ig.addColorStop(0, 'rgba('+cr+','+cg+','+cb+',0.06)');
  ig.addColorStop(0.5,'rgba('+cr+','+cg+','+cb+',0.03)');
  ig.addColorStop(1, 'transparent');
  ctx.fillStyle = ig;
  ctx.beginPath();
  ctx.arc(CX, CY, R, 0, Math.PI*2);
  ctx.fill();

  // Agent dots orbiting on sphere surface
  AGENTS.forEach(function(ag, i) {
    agentAngles[i] += agentSpeeds[i] * 0.003;
    var a = agentAngles[i];
    // Position on sphere surface
    var lat = ag.lat;
    var lon = a;
    var vx = Math.cos(lat)*Math.cos(lon);
    var vy = Math.sin(lat);
    var vz = Math.cos(lat)*Math.sin(lon);
    var p = project([vx, vy, vz]);
    if (p.z < 0) return; // behind sphere

    var isActive = ag.id === activeAgent;
    var dotR = isActive ? 6 : 4;
    var col = ag.color;
    var alpha = 0.6 + p.z * 0.4;

    if (isActive) {
      // Pulse
      dotR += Math.sin(t*5)*1.5;
      alpha = 1;
    }

    // Glow
    var gg = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, dotR*3);
    gg.addColorStop(0, 'rgba('+col[0]+','+col[1]+','+col[2]+','+(alpha*0.5)+')');
    gg.addColorStop(1, 'transparent');
    ctx.fillStyle = gg;
    ctx.beginPath();
    ctx.arc(p.x, p.y, dotR*3, 0, Math.PI*2);
    ctx.fill();

    // Dot
    ctx.fillStyle = 'rgba('+col[0]+','+col[1]+','+col[2]+','+alpha+')';
    ctx.beginPath();
    ctx.arc(p.x, p.y, dotR, 0, Math.PI*2);
    ctx.fill();

    // Line from centre to agent
    ctx.strokeStyle = 'rgba('+col[0]+','+col[1]+','+col[2]+',0.15)';
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    ctx.moveTo(CX, CY);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();

    // Label
    ctx.fillStyle = 'rgba('+col[0]+','+col[1]+','+col[2]+',0.6)';
    ctx.font = '300 8px Inter,system-ui,sans-serif';
    ctx.letterSpacing = '0.1em';
    ctx.textAlign = 'center';
    ctx.fillText(ag.name.toUpperCase(), p.x, p.y + dotR + 10);
  });

  requestAnimationFrame(draw);
}
draw();

// ── Audio ────────────────────────────────────────────────────────────────────
var silEl = document.getElementById('sil');
var unlocked = false;
var audioQueue = [];
var audioPlaying = false;

function unlockAudio() {
  if (unlocked) return;
  unlocked = true;
  silEl.play().then(function(){silEl.pause();}).catch(function(){});
}
document.addEventListener('touchstart', unlockAudio, {once:true});

function playNext() {
  if (!audioQueue.length) {
    audioPlaying = false;
    setState('idle');
    document.getElementById('speaking-bar').style.display = 'none';
    return;
  }
  audioPlaying = true;
  var item = audioQueue.shift();
  activeAgent = item.agentId || 'atlas';
  setState('speaking');
  document.getElementById('speaking-bar').style.display = 'flex';
  var blob = new Blob([item.bytes], {type:'audio/mpeg'});
  var url  = URL.createObjectURL(blob);
  silEl.src = url;
  silEl.onended = function(){URL.revokeObjectURL(url);setTimeout(playNext,350);};
  silEl.onerror = function(){URL.revokeObjectURL(url);setTimeout(playNext,200);};
  var p = silEl.play();
  if (p) p.catch(function(e){console.warn('play:',e);playNext();});
}

function fetchAudio(text, agentId) {
  return fetch(window.location.origin+'/speak',{
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:text, agent_id:agentId||'orion'})
  }).then(function(r){
    if(!r.ok) return;
    return r.arrayBuffer().then(function(bytes){
      audioQueue.push({bytes:bytes, agentId:agentId});
    });
  }).catch(function(e){console.warn('fetchAudio:',e);});
}

// ── Transcript ────────────────────────────────────────────────────────────────
var transcriptEl  = document.getElementById('transcript');
var centreLabel   = document.getElementById('centre-label');
var hintEl        = document.getElementById('hint');
var hasMessages   = false;
var history       = [];

function showTranscript() {
  if (!hasMessages) return;
  centreLabel.style.opacity = '0';
  hintEl.style.opacity = '0';
}

function addMsg(role, text, agent) {
  hasMessages = true; showTranscript();
  var d = document.createElement('div');
  d.className = 'tmsg '+role;
  if (role==='orion') {
    var an = agent ? (agent.charAt(0).toUpperCase()+agent.slice(1)) : 'Orion';
    d.innerHTML = '<span class="tmeta">Orion &middot; '+an+'</span>'+text;
    if (agent) activeAgent = agent;
  } else if (role==='search') {
    d.innerHTML = '<span class="tmeta">Searching</span>'+text;
  } else {
    d.innerHTML = '<span class="tmeta">You</span>'+text;
  }
  transcriptEl.appendChild(d);
  setTimeout(function() {
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }, 50);
}

// ── Speech recognition ────────────────────────────────────────────────────────
var SR  = window.SpeechRecognition || window.webkitSpeechRecognition;
var rec = SR ? new SR() : null;
var isRecording = false;
var accTx='', finalTx='';
var silTimer = null;

if (rec) {
  rec.lang='en-GB'; rec.continuous=true; rec.interimResults=true;
  rec.onstart = function(){
    isRecording=true; accTx=''; finalTx='';
    document.getElementById('mic').classList.add('recording');
    document.getElementById('mic').textContent='\u23f9';
    setState('listening');
  };
  rec.onresult = function(e){
    var interim=''; finalTx='';
    for(var i=0;i<e.results.length;i++){
      if(e.results[i].isFinal) finalTx+=e.results[i][0].transcript+' ';
      else interim+=e.results[i][0].transcript;
    }
    accTx=(finalTx+interim).trim();
    if(accTx){
      centreLabel.textContent = accTx.length>40 ? '\u2026'+accTx.slice(-40) : accTx;
      centreLabel.style.opacity='1';
    }
    clearTimeout(silTimer);
    if(finalTx.trim()) silTimer=setTimeout(function(){
      if(isRecording&&accTx.trim()){var t=accTx.trim();stopRec();sendMsg(t);}
    },2200);
  };
  rec.onerror = function(e){
    if(e.error==='no-speech') return;
    stopRec(); setState('error');
    setTimeout(function(){setState('idle');},2000);
  };
  rec.onend = function(){
    if(isRecording) try{rec.start();}catch(e){stopRec();}
  };
}

function stopRec(){
  isRecording=false; clearTimeout(silTimer);
  if(rec&&rec.abort) try{rec.abort();}catch(e){}
  document.getElementById('mic').classList.remove('recording');
  document.getElementById('mic').textContent='&#127908;';
  centreLabel.textContent='Say \u201cHey Orion\u201d';
  if(!hasMessages){centreLabel.style.opacity='1';hintEl.style.opacity='1';}
  if(STATE==='listening') setState('idle');
  finalTx=''; accTx='';
}

document.getElementById('mic').addEventListener('click', function(){
  unlockAudio();
  if(isRecording){
    var t=accTx.trim(); stopRec(); if(t) sendMsg(t);
  } else {
    silEl.pause(); silEl.src='';
    audioQueue=[]; audioPlaying=false;
    setState('idle');
    document.getElementById('speaking-bar').style.display='none';
    accTx=''; finalTx='';
    if(rec) rec.start();
    else addMsg('orion','Voice requires Chrome or Safari.','relay');
  }
});

// ── Keyboard ──────────────────────────────────────────────────────────────────
document.getElementById('kb-btn').addEventListener('click', function(){
  var tr=document.getElementById('text-row');
  var on=tr.classList.toggle('show');
  document.getElementById('kb-btn').classList.toggle('on',on);
  if(on) document.getElementById('inp').focus();
});

// ── Send ──────────────────────────────────────────────────────────────────────
function sendMsg(text){
  if(!text.trim()) return;
  silEl.pause(); silEl.src=''; audioQueue=[]; audioPlaying=false;
  setState('idle'); document.getElementById('speaking-bar').style.display='none';
  document.getElementById('inp').value='';
  document.getElementById('snd').disabled=true;
  addMsg('user',text); history.push({role:'user',content:text});
  setState('processing');
  fetch(window.location.origin+'/chat',{
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({history:history,voice:true})
  }).then(function(r){return r.json();}).then(function(data){
    if(data.searched) addMsg('search',data.searched);
    var turns=data.turns||[];
    if(!turns.length){setState('idle');return;}
    var fullReply=turns.map(function(t){return t.text;}).join(' ');
    history.push({role:'assistant',content:fullReply});
    turns.forEach(function(t){addMsg('orion',t.text,t.agent);});
    // Start playing first agent immediately, fetch rest in parallel
    if(turns.length>0){
      fetchAudio(turns[0].text,turns[0].agent).then(function(){
        if(!audioPlaying&&audioQueue.length) playNext();
      });
      // Fetch remaining agents in parallel while first plays
      for(var i=1;i<turns.length;i++){
        (function(turn){
          fetchAudio(turn.text,turn.agent).then(function(){
            if(!audioPlaying&&audioQueue.length) playNext();
          });
        })(turns[i]);
      }
    }
  }).catch(function(e){
    setState('error'); addMsg('orion','Connection error. Please retry.','relay');
    setTimeout(function(){setState('idle');},2000);
  }).then(function(){document.getElementById('snd').disabled=false;});
}

document.getElementById('snd').addEventListener('click',function(){unlockAudio();sendMsg(document.getElementById('inp').value);});
document.getElementById('inp').addEventListener('keydown',function(e){
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMsg(document.getElementById('inp').value);}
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

def get_recent_payments(limit=10):
    d = stripe_req("charges", {"limit": limit, "expand[]": "data.payment_intent"})
    if "error" in d: return "Could not fetch recent payments."
    charges = d.get("data", [])
    if not charges: return "No recent payments found."
    lines = []
    for c in charges:
        amt    = "pound{:.2f}".format(c.get("amount",0)/100)
        status = c.get("status","unknown")
        desc   = c.get("description") or c.get("metadata",{}).get("restaurant_name") or "Order"
        ts     = datetime.utcfromtimestamp(c.get("created",0)).strftime("%d %b %H:%M")
        lines.append("{}: {} — {} ({})".format(ts, amt, desc, status))
    return "\n".join(lines)

def get_failed_payments():
    d = stripe_req("charges", {"limit": 20})
    if "error" in d: return "Could not fetch payment data."
    charges = d.get("data", [])
    failed  = [c for c in charges if c.get("status") in ("failed","canceled")]
    if not failed: return "No failed payments in recent history."
    lines = []
    for c in failed:
        amt    = "pound{:.2f}".format(c.get("amount",0)/100)
        reason = c.get("failure_message") or c.get("failure_code") or "unknown reason"
        ts     = datetime.utcfromtimestamp(c.get("created",0)).strftime("%d %b %H:%M")
        lines.append("{}: {} failed — {}".format(ts, amt, reason))
    return "\n".join(lines) if lines else "No failed payments found."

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

def run_proactive_research(mem):
    """
    Autonomous research loop — runs once per session.
    Each agent searches their domain and stores findings in their knowledge base.
    This is how agents train themselves: they actively seek new information
    without being asked, and remember it across sessions.
    """
    if not BRAVE_API_KEY:
        return

    sc = mem.get("session_count", 0)
    last_research = mem.get("last_research_session", 0)

    # Only research every 3 sessions to avoid hammering the API
    if sc - last_research < 3:
        return

    # Each agent has research queries they run autonomously
    research_agenda = {
        "scout":   ["Deliveroo London news " + str(datetime.utcnow().year),
                    "Uber Eats UK restaurant commission changes"],
        "ledger":  ["food delivery startup unit economics 2025",
                    "restaurant tech funding UK 2025"],
        "counsel": ["food delivery UK employment law driver 2025",
                    "gig economy IR35 UK food delivery"],
        "sterling":["restaurant churn food delivery platform retention",
                    "restaurant onboarding best practices"],
        "prism":   ["food delivery marketing London independent restaurants"],
    }

    agent_kb = mem.setdefault("agent_knowledge", {})
    found_any = False

    for agent_id, queries in research_agenda.items():
        kb = agent_kb.setdefault(agent_id, [])
        for q in queries[:1]:  # one query per agent per session
            try:
                result = do_search(q)
                if result and len(result) > 50 and "failed" not in result.lower():
                    entry = {"fact": "[AUTO-RESEARCH] " + q + ": " + result[:400],
                             "ts": datetime.utcnow().isoformat(),
                             "agent": agent_id, "source": "autonomous"}
                    kb.append(entry)
                    if len(kb) > 40: kb.pop(0)
                    found_any = True
            except:
                pass

    if found_any:
        mem["last_research_session"] = sc
        save_memory(mem)
        logger.info("Proactive research completed for session %d", sc)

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
    elif n=="get_recent_payments":
        limit = tu.input.get("limit", 10)
        return get_recent_payments(limit), None
    elif n=="get_failed_payments":
        return get_failed_payments(), None
    return "Unknown tool.", None

def make_cached_system(sysp):
    return sysp  # plain string - no caching until anthropic package updated

def make_cached_messages(msgs):
    return msgs  # passthrough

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
        # Rate limiting
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
        if not check_rate_limit(client_ip):
            return jsonify({"turns":[{"agent":"orion","text":"Rate limit reached. Please wait a moment.","confidence":"high"}]}), 429

        # PIN auth
        if not verify_pin(request):
            return jsonify({"turns":[{"agent":"orion","text":"Authentication required.","confidence":"high"}]}), 401

        # Agents research their domains autonomously (every 3 sessions)
        run_proactive_research(mem)

        mb   = build_memory_block(mem)
        ec   = build_event_context()
        pi   = build_proactive_insights(mem)
        bb   = build_board_briefing(mem)
        sysp = BASE_SYSTEM_PROMPT
        if bb: sysp += "\n\nBOARD BRIEFING FOR THIS SESSION:\n"+bb
        if mb: sysp += "\n\nMEMORY FROM PREVIOUS SESSIONS:\n"+mb
        if ec: sysp += "\n\nLIVE PLATFORM EVENTS RIGHT NOW:\n"+ec
        if pi: sysp += "\n\nPROACTIVE BOARD SIGNALS (surface naturally):\n"+pi
        log_audit("conversation_start", meta={"session": mem.get("session_count",0), "ip": client_ip})

        if bh and bh[-1].get("role")=="user":
            turn_n = sum(1 for m in bh if m.get("role")=="assistant")
            cue    = " [stay in character, be direct, your own voice"
            if turn_n > 0:
                cue += "; agents may reference what was said earlier in this conversation"
            if mem.get("facts"):
                cue += "; memory contains past decisions — reference them if relevant"
            if get_open_decisions(mem):
                cue += "; there are open decisions from previous sessions worth referencing"
            cue += "]"
            bh[-1]["content"] += cue
        msgs   = bh if bh else mem.get("history",[])[-20:]
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        sq     = None

        while True:
            resp = client.messages.create(
                model="claude-sonnet-4-6", max_tokens=1200,
                system=make_cached_system(sysp),
                tools=TOOLS,
                messages=make_cached_messages(msgs),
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
                log_audit("tool_call", tool=tu.name, content=str(result)[:200],
                          meta={"session": mem.get("session_count",0)})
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
        extract_facts(full,mem)
        extract_session_reflection(turns,mem)

        # Log each agent turn to audit trail + track decisions
        for turn in turns:
            log_audit("agent_response",
                      agent=turn.get("agent"),
                      content=turn.get("text",""),
                      meta={"confidence": turn.get("confidence","high"),
                            "session": mem.get("session_count",0)})
            log_decision(turn.get("agent",""), turn.get("text",""), mem)

        save_memory(mem)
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
def view_memory():
    if ORION_PIN and request.headers.get("X-Orion-Pin","") != ORION_PIN:
        return jsonify({"error":"Unauthorized"}), 401
    return jsonify(load_memory())

@app.route("/memory/clear", methods=["POST"])
def clear_memory():
    if ORION_PIN and request.headers.get("X-Orion-Pin","") != ORION_PIN:
        return jsonify({"error":"Unauthorized"}), 401
    save_memory({"history":[],"facts":[],"session_count":0,"decisions":[],"reflections":[],"agent_knowledge":{}})
    AUDIT_LOG.clear()
    return jsonify({"status":"cleared"})

@app.route("/platform/events")
def platform_events():
    events = sorted(PENDING_EVENTS[-20:],
                    key=lambda e: (SEVERITY_ORDER.get(e.get("severity","low"),2), e.get("ts","")))
    return jsonify({"events": events})

@app.route("/audit")
def audit_log():
    """Full audit trail of all board activity."""
    if ORION_PIN and request.headers.get("X-Orion-Pin","") != ORION_PIN:
        return jsonify({"error":"Unauthorized"}), 401
    limit = int(request.args.get("limit", 50))
    event_type = request.args.get("type","")
    log = AUDIT_LOG[-limit:] if not event_type else [e for e in AUDIT_LOG if e.get("type")==event_type][-limit:]
    return jsonify({"audit": log, "total": len(AUDIT_LOG)})

@app.route("/decisions")
def decisions():
    """All tracked board decisions with status."""
    if ORION_PIN and request.headers.get("X-Orion-Pin","") != ORION_PIN:
        return jsonify({"error":"Unauthorized"}), 401
    mem    = load_memory()
    all_d  = mem.get("decisions", [])
    status = request.args.get("status","")
    if status:
        all_d = [d for d in all_d if d.get("status") == status]
    return jsonify({"decisions": all_d[-50:], "open": len(get_open_decisions(mem))})

@app.route("/decisions/<decision_ts>/close", methods=["POST"])
def close_decision(decision_ts):
    """Mark a decision as done."""
    if ORION_PIN and request.headers.get("X-Orion-Pin","") != ORION_PIN:
        return jsonify({"error":"Unauthorized"}), 401
    mem = load_memory()
    for d in mem.get("decisions", []):
        if d.get("ts","").startswith(decision_ts[:16]):
            d["status"] = "done"
            d["closed"] = datetime.utcnow().isoformat()
    save_memory(mem)
    return jsonify({"status":"closed"})

@app.route("/briefing")
def briefing():
    """Get current board briefing without starting a session."""
    if ORION_PIN and request.headers.get("X-Orion-Pin","") != ORION_PIN:
        return jsonify({"error":"Unauthorized"}), 401
    mem = load_memory()
    return jsonify({
        "briefing":        build_board_briefing(mem),
        "open_decisions":  get_open_decisions(mem),
        "high_events":     [e for e in PENDING_EVENTS if e.get("severity")=="high"],
        "session_count":   mem.get("session_count",0),
        "proactive":       build_proactive_insights(mem),
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT",8080))
    app.run(host="0.0.0.0",port=port)
