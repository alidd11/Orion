# Orion — EclipseRBLX & DirectOrder Automation Agent

A personal J.A.R.V.I.S-style assistant and AI board of directors, deployed as a
single Flask app (`webhook.py`) with a PWA chat frontend, voice, push
notifications, and real integrations (Stripe, Google Calendar, Discord,
Lovable/Supabase platforms).

## Businesses
- EclipseRBLX.com — Roblox marketplace Discord server
- DirectOrder.uk — London food & retail ordering platform

## What Orion Does
- Grows DirectOrder by onboarding restaurants and stores
- Writes social media content for Facebook and Instagram
- Manages EclipseRBLX Discord automation
- Acts as a CEO board with specialist agents
- Monitors both businesses and surfaces what needs attention
- **Timed reminders** — "remind me at 5pm to call X" arrives as a push
  notification at 5pm (`set_reminder` / `list_reminders` / `cancel_reminder`
  tools, `/reminders` endpoint)
- **Heartbeat** — an in-process scheduler that makes JARVIS proactive without
  any external cron:
  - fires due reminders every minute
  - sends a short daily morning briefing push (calendar, reminders due today,
    pending approvals, threads waiting on you)
  - runs the monitoring sweep (`/monitor` logic) on an interval, respecting
    quiet hours (23:00–08:00 local)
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

## DeskLabs — the Eclipse Discord bot suite
DeskLabs is the umbrella name for the standalone bots that run the Eclipse
Discord server day to day. Orion does not duplicate their job — it reads
their real state, read-only, through a shared HMAC-signed bridge
(`_desklabs_call`), and reports it honestly rather than guessing:

| Bot | Env vars | Tools |
|---|---|---|
| Community bot | `DISCORD_ADMIN_URL`, `DISCORD_ADMIN_SECRET` | `discord_overview`, `discord_member`, `discord_recent_messages`, `get_discord_stats` |
| ModerationDesk | `DESKLABS_MODERATION_URL`, `DESKLABS_MODERATION_SECRET` | `moderation_overview`, `moderation_case` |
| TicketDesk | `DESKLABS_TICKET_URL`, `DESKLABS_TICKET_SECRET` | `ticket_overview`, `get_ticket` |

Any real DeskLabs action (a ban, a mute, closing a ticket) happens in
DeskLabs itself — JARVIS is explicitly instructed never to attempt one via
`propose_action`, since none of these are registered actions.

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

## Layout
- `webhook.py` — the deployed app (everything lives here by design)
- `verify.py` — pre-deploy safety net; run `python3 verify.py` before deploying
- `main.py` + `core/` + `memory/` — minimal local CLI harness (experimental)
- `config.yaml` — agent personality/config for the CLI harness

## Launch City
London

## Social Media
Facebook and Instagram
