# Orion — Group Automation Agent (DirectOrder, EclipseRBLX, DeskLabs)

A personal J.A.R.V.I.S-style assistant and AI board of directors, deployed as a
single Flask app (`webhook.py`) with a PWA chat frontend, voice, push
notifications, and real integrations (Stripe, Google Calendar, Discord,
GitHub, Lovable/Supabase platforms).

## Businesses
- **DirectOrder.uk** — London food & retail ordering platform (zero-commission)
- **EclipseRBLX.com** — Roblox asset marketplace with a Discord community
- **DeskLabs** — Discord bot products (community, moderation, ticketing bots)
  sold as a subscription to other Discord server owners. Its own board, its
  own memory, its own P&L - a product company, not an operator, and the
  newest of the three.

Each business gets its own full ten-person board (same agent id slots -
`atlas`/`relay`/`flux`/`prism`/`scout`/`nova`/`forge`/`ledger`/`counsel`/
`sterling` - different real people per company), its own system prompt, and
its own memory row. JARVIS sits above all three as group chairman.

## What Orion Does
- Grows DirectOrder by onboarding restaurants and stores
- Writes social media content for Facebook and Instagram
- Manages EclipseRBLX Discord automation
- Researches what Discord bot products DeskLabs should build and sell next
  (`get_competitive_intel`, reused across all three companies - competitor
  moves for DirectOrder/Eclipse, product-opportunity scouting for DeskLabs)
- Acts as a CEO board with specialist agents per business
- Monitors all three businesses and surfaces what needs attention
- **Timed reminders** — "remind me at 5pm to call X" arrives as a push
  notification at 5pm (`set_reminder` / `list_reminders` / `cancel_reminder`
  tools, `/reminders` endpoint)
- **Heartbeat** — an in-process scheduler that makes JARVIS proactive without
  any external cron:
  - fires due reminders every minute
  - sends a short daily morning briefing push (calendar, reminders due today,
    pending approvals, threads waiting on you)
  - runs the monitoring sweep (`/monitor` logic) on an interval, respecting
    quiet hours (23:00–08:00 local) - each sweep compares against the last few
    stored snapshots (`monitor_history`) so it can catch a real TREND building
    over several checks, not just react to a single point-in-time reading
  - checks real GitHub build/CI status on an interval and pushes on a genuine
    state CHANGE only (build breaks, or build recovers) - this one deliberately
    ignores quiet hours, since a broken production build doesn't wait for 8am
- **Engineering oversight** — `get_ci_status` reads the real latest commit and
  its real check status directly from the GitHub API (not proxied through
  Lovable) so the board can answer "is the build actually green" honestly
- **Competitive intel automation** — Scout's job made proactive: real Brave
  searches per company, assessed for genuinely new developments, run on a
  daily heartbeat interval and pushed only when something material surfaces
  (`get_competitive_intel` tool for on-demand checks)
- **Live HUD stat chips** — `GET /hud/stats` (cached, 60s TTL) feeds two
  quiet corner chips on the orb screen: a revenue/community snapshot and a
  pending-approvals + last-monitor-age readout, never fabricated
- **Neural-map visual system (Three.js/WebGL)** — the orb sits inside a real
  3D wireframe constellation rendered with Three.js (loaded via CDN), with
  generated per-agent "constellation glyph" avatars as true 3D sprites
  orbiting it (genuine perspective depth, highlight when speaking) - reused
  as flat canvas images in the agent panel and top roster bar. Degrades
  silently to badge-only if the CDN is unreachable (offline, blocked) -
  nothing else in the app depends on it.
- **Live dashboard** — a `LIVE` button in the header opens a slide-up panel
  (`GET /dashboard/live`, 45s cache) showing one real, honest status board
  across all three companies at once: GitHub CI/build health, today's
  Stripe revenue, Eclipse Discord 24h join/leave movement, last monitor
  sweep age, latest competitive intel headline, and the live approval
  queue with inline Approve/Reject - so the owner can see what's going on
  and act on it without tabbing out to Stripe, GitHub, or Discord. A field
  is null whenever its integration isn't configured, never guessed.

## Heartbeat configuration (env vars)
| Variable | Default | Meaning |
|---|---|---|
| `ORION_HEARTBEAT` | `on` | Set `off` to disable the background scheduler |
| `ORION_BRIEFING_HOUR` | `8` | Local hour for the morning briefing push; `-1` disables |
| `ORION_MONITOR_INTERVAL_MIN` | `360` | Minutes between autonomous monitor sweeps; `0` disables |
| `ORION_CI_CHECK_INTERVAL_MIN` | `15` | Minutes between GitHub build-status checks; `0` disables |
| `ORION_INTEL_INTERVAL_MIN` | `1440` | Minutes between competitive intel sweeps; `0` disables |

`BRAVE_API_KEY` must be set for competitive intel sweeps to run at all -
without it the heartbeat silently skips that step, same as any other
unconfigured integration.

The Procfile runs a single gunicorn worker, so exactly one heartbeat thread
exists per deployment.

## GitHub / CI status (env vars)
| Variable | Meaning |
|---|---|
| `GITHUB_TOKEN` | A PAT with `repo:status` / `actions:read` scope (read-only is enough) |
| `GITHUB_REPO_DIRECTORDER` | `owner/repo` for the DirectOrder app repo |
| `GITHUB_REPO_ECLIPSE` | `owner/repo` for the EclipseRBLX app repo |

Without `GITHUB_TOKEN` or a repo set for a company, `get_ci_status` says so
honestly rather than guessing, and the heartbeat simply skips that company.

## Autonomous coding agents (Claude Code / Codex)
The board can propose dispatching a REAL coding agent run against a
business's own repo (`dispatch_coding_agent` tool → `code.dispatch_agent`
action) instead of only filing a spec for the owner or Lovable
(`propose_change`). Always queued for owner approval, no exceptions - real
code landing in a real repo is hard to undo, so it's treated like money in
the authority model, not like a live conversational platform write.

Orion has no persistent sandbox or git checkout of its own, so it cannot
run an agent directly - approving the proposal fires a `workflow_dispatch`
event (`POST /repos/{repo}/actions/workflows/{workflow}/dispatches`) on the
target repo's own GitHub Actions, passing `task_title` / `task_description`
/ `agent` as inputs. That workflow is what actually runs Claude Code or
Codex and is expected to open a pull request, never push to `main`
directly - Orion cannot enforce that, it's a requirement on how the
workflow itself is authored (each business repo needs its own).

| Variable | Meaning |
|---|---|
| `GITHUB_TOKEN` | Same token as CI status, needs `actions:write` (or `repo`) scope to trigger a dispatch, not just `read` |
| `CODING_AGENT_WORKFLOW_DIRECTORDER` / `_ECLIPSE` / `_DESKLABS` | Workflow file name in that business's repo (e.g. `dispatch-agent.yml`) |
| `CODING_AGENT_WORKFLOW` | Fallback workflow file name used for any company without its own override |

Without a token with dispatch rights or a workflow configured for that
company, `dispatch_coding_agent` says so honestly - it never implies a run
started when one didn't.

## Google Calendar
| Variable | Meaning |
|---|---|
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | From a Google Cloud OAuth client |
| `GOOGLE_REDIRECT_URI` | e.g. `https://your-app.up.railway.app/auth/google/callback` |

One-time setup: with the above set, visit `/auth/google` in a browser once
and approve access - that's what stores the refresh token.

**If it keeps saying "not connected" even after doing that**: the Google
Cloud OAuth consent screen is very likely still in **Testing** publishing
status, which expires refresh tokens after 7 days regardless of use - a
deliberate tradeoff to avoid Google's multi-week app verification process
for a private single-user app, not a bug. Either reconnect via `/auth/google`
each time it lapses, or publish the consent screen to **Production** in
Google Cloud Console to stop the 7-day expiry entirely. `google_calendar_status()`
distinguishes this ("was connected, refresh failed") from never having
connected at all or the env vars simply not being set, so JARVIS's answer
says which one it actually is rather than one generic "not connected".

## Reminders storage
Reminders persist in Supabase when configured (falling back to a local file
otherwise). Create the table once:

```sql
create table if not exists orion_reminders (
  id text primary key,
  text text not null,
  due_at timestamptz not null,
  status text not null default 'pending',
  created_at timestamptz default now()
);
```

## DeskLabs — the bots, and the business
"DeskLabs" means two related things in this codebase:

1. **The bot suite itself** — the community bot, ModerationDesk, and
   TicketDesk that run the Eclipse Discord server day to day (below).
2. **DeskLabs the business** — the third company on the group board
   (`COMPANIES["desklabs"]`, `DESKLABS_SYSTEM_PROMPT`), which productizes
   that same bot suite and sells it as a subscription to other Discord
   server owners. Its board (Yusuf/Chloe/Elliot/Nadia/Owen/Freya/Samuel/
   Isla/Rohan/Grace) is who the owner talks to about pricing, growth,
   competitors (MEE6/Dyno/Carl-bot/Ticket Tool), and what to build next.

For (1), Orion does not duplicate the bots' job — it reads their real
state, read-only, through a shared HMAC-signed bridge (`_desklabs_call`),
and reports it honestly rather than guessing:

| Bot | Env vars | Tools |
|---|---|---|
| Community bot | `DISCORD_ADMIN_URL`, `DISCORD_ADMIN_SECRET` | `discord_overview`, `discord_member`, `discord_recent_messages`, `get_discord_stats` |
| ModerationDesk | `DESKLABS_MODERATION_URL`, `DESKLABS_MODERATION_SECRET` | `moderation_overview`, `moderation_case` |
| TicketDesk | `DESKLABS_TICKET_URL`, `DESKLABS_TICKET_SECRET` | `ticket_overview`, `get_ticket` |

Any real ModerationDesk/TicketDesk action (a ban, a mute, closing a ticket)
happens in those bots themselves — JARVIS never attempts one, since none of
those are registered actions. The one exception is posting a message through
the community bot (`post_discord_message`, see Authority & Autonomy below),
which calls the community bot's real `/api/post-message` write endpoint
(`alidd11/eclipse_bot`); if that call ever fails, it reports the real error
rather than pretending to have posted.

**Diagnosing a broken bot connection**: a bare 404 from any of the three
bots isn't left as-is — `_bot_health_probe` follows it up with an unsigned
`GET /health` against that bot's own base URL to say WHY: unreachable
entirely (wrong URL / not deployed), reachable but that specific route is
missing (an older build than what's in this repo), or reachable and healthy
but Discord itself isn't ready (bot token/guild issue on that service). The
`get_connections_status` tool runs this same live check across Discord,
Calendar, Stripe, and GitHub CI in one call - ask JARVIS "what's our
connections like" and it re-checks everything fresh rather than repeating a
stale answer from a past session.

## Adding a fourth business
The three businesses are hand-wired, not config-driven - each one lives as
its own `if company_id == "..."` branch in several places. That's
deliberate (each business gets a real, distinct board, prompt, and voice
rather than a generic template), but it means a new business must be added
in every one of these places, or JARVIS will silently default it to
DirectOrder's identity - which is exactly the bug that had to be fixed once
already this project. Checklist, in order:

1. **`COMPANIES` dict** — add an entry (`id`, `name`, `tagline`,
   `inbound_url`, `webhook_secret`, `memory_row`, `github_repo` env var).
2. **System prompt** — write a full `<NAME>_SYSTEM_PROMPT`, following the
   shape of `ECLIPSE_SYSTEM_PROMPT`/`DESKLABS_SYSTEM_PROMPT` (board bios,
   JARVIS-mode framing, classification/decision-mode sections, LEARNING
   FROM EXPERIENCE) - never copy-paste another company's prompt and edit in
   place, that's how names/domains leak across businesses.
3. **`resolve_company()`** — add a `<NAME>_HINTS` vocabulary list, the
   explicit "named" check, and include it in the three-way score comparison.
4. **`prompt_for_company()`** — route the new company id to its prompt.
5. **`company_signals()` / `company_edge_voices()`** — add its `_SIGNALS`
   and `_EDGE_VOICES` lists and route them.
6. **`AGENT_FULL_PROFILES` injection guard** — make sure detailed bios only
   inject for the company they belong to (`if active_company == "..."`,
   never a bare `!=` check against one other company - that inverted
   condition was the DeskLabs/group bio-leak bug).
7. **Frontend JS** — add a `<NAME>_AGENT_NAMES` object, route it in
   `namesForCompany()`, and add an entry to `BIZ_ACCENT` and `bizForCompany()`.
8. **HUD + dashboard** — decide whether the new company shows revenue or a
   different metric, and add its id to the relevant `if key in (...)` /
   `if cid in (...)` checks in `build_hud_stats()` and
   `build_dashboard_snapshot()`.
9. **Competitive intel** — add its search queries to
   `COMPETITIVE_INTEL_QUERIES` and, if it needs opportunity-framing rather
   than competitor-move framing (like DeskLabs), an entry in
   `COMPETITIVE_INTEL_FRAMING`.
10. **`GITHUB_REPO_<NAME>` env var** — set it so `get_ci_status` and the
    live dashboard can report real build health for its repo.
11. Run `python3 verify.py`, then functionally check `resolve_company()`
    for a few real phrases and confirm the new prompt contains none of
    another company's names/people before shipping.

## Authority & autonomy — what executes immediately vs what waits for you
Everything that changes the real world goes through one gated dispatcher
(`execute_action`) and a deny-by-default action registry. Within that, two
different behaviors are deliberate:

- **Always queued for your explicit approval, no exceptions**: Stripe
  actions (refund/payout), calendar create/delete, email, publishing,
  product creation. Money and anything hard to undo never becomes
  autonomous regardless of who's asking.
- **Executes immediately when it's genuinely YOU asking, live, in
  conversation**: platform writes to DirectOrder/Eclipse (`send_to_platform`
  - order status, flags, notifications) and Discord posts
  (`post_discord_message`). Your live, explicit request in chat IS the
  authorization - the system has already verified it's really you
  (`authority_context`) before JARVIS ever sees the message, so a second
  manual "approve" click on your own direct ask is friction, not safety.
  Anyone who isn't verified as you (an automated trigger, an unverified
  caller) still gets queued for real approval, exactly as before - this
  distinction is handled in code (`request_authority` threaded through
  every tool call), not left to the model's judgement.

## Board Agents
- CEO — strategy and final decisions
- CTO — tech decisions and Lovable build specs
- COO — operations across both businesses
- CMO — growth, social media, marketing
- Risk — flags problems before they happen

## Stack
- Python, Anthropic Claude API (Gemini as an adversarial "second mind")
- Flask + gunicorn (see `Procfile`); PWA frontend embedded in `webhook.py`
- Supabase for durable memory, reminders, approvals, push subscriptions
- Connects to DirectOrder via webhook, Lovable via API, Discord via a bot bridge

## Voice
Voice input runs on the browser's native SpeechRecognition (Chrome/Safari) -
tap the mic once to enter hands-free mode, JARVIS keeps listening after every
reply until you tap out again. `DEEPGRAM_API_KEY` / `GET /stt/token` exist in
the backend but are **not currently wired to the frontend** - a real
Deepgram-based streaming STT upgrade (better accuracy, works uniformly across
browsers) is a genuine follow-up project, not something silently half-built.

## PWA install / service worker
`/sw.js` handles push delivery only - it deliberately does no app-shell
caching, so the live HTML/CSS/JS is always fetched fresh (`/chat` sets
`Cache-Control: no-store`). To make sure a fix actually reaches an already
**installed** dock/home-screen app (which is often never fully closed, so a
new worker would otherwise sit "waiting" indefinitely): the worker calls
`skipWaiting()`/`clients.claim()` on install/activate, wipes any Cache
Storage left behind by an older worker version, and the response itself is
served with `Cache-Control: no-store` so the worker script can never get
stuck cached. The frontend calls `reg.update()` on every load and reloads
the page once via the `controllerchange` event when a new worker takes
over.

## Layout
- `webhook.py` — the deployed app (everything lives here by design)
- `verify.py` — pre-deploy safety net; run `python3 verify.py` before deploying
- `main.py` + `core/` + `memory/` — minimal local CLI harness (experimental)
- `config.yaml` — agent personality/config for the CLI harness

## Launch City
London

## Social Media
Facebook and Instagram
