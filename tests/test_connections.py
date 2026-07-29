import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("ORION_HEARTBEAT", "off")

import webhook


class ConnectionRegistryTests(unittest.TestCase):
    def tearDown(self):
        webhook._GITHUB_CI_CACHE.clear()

    def test_github_app_credentials_count_as_configured(self):
        with patch.object(webhook, "GITHUB_TOKEN", ""), \
             patch.object(webhook, "GITHUB_APP_ID", "123"), \
             patch.object(webhook, "GITHUB_APP_INSTALLATION_ID", "456"), \
             patch.object(webhook, "GITHUB_APP_PRIVATE_KEY", "private-key"):
            self.assertTrue(webhook._github_credentials_configured())

    def test_partial_github_app_credentials_do_not_count_as_configured(self):
        with patch.object(webhook, "GITHUB_TOKEN", ""), \
             patch.object(webhook, "GITHUB_APP_ID", "123"), \
             patch.object(webhook, "GITHUB_APP_INSTALLATION_ID", ""), \
             patch.object(webhook, "GITHUB_APP_PRIVATE_KEY", "private-key"):
            self.assertFalse(webhook._github_credentials_configured())

    def test_legacy_github_token_remains_a_supported_fallback(self):
        with patch.object(webhook, "GITHUB_TOKEN", "legacy-token"), \
             patch.object(webhook, "GITHUB_APP_ID", ""), \
             patch.object(webhook, "GITHUB_APP_INSTALLATION_ID", ""), \
             patch.object(webhook, "GITHUB_APP_PRIVATE_KEY", ""):
            self.assertTrue(webhook._github_credentials_configured())

    def test_github_api_distinguishes_rate_limit_from_auth_error(self):
        response = SimpleNamespace(
            status_code=403,
            headers={
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": "1785348000",
                "X-GitHub-Request-Id": "request-id",
            },
            text='{"message":"API rate limit exceeded"}',
            ok=False,
            json=lambda: {"message": "API rate limit exceeded"},
        )
        with patch.object(webhook, "_github_auth_token", return_value="token"), \
             patch.object(webhook.requests, "get", return_value=response):
            self.assertEqual(
                webhook._github_api("/repos/alidd11/directorder"),
                (False, "rate_limited"),
            )

    def test_github_api_keeps_real_auth_failures_distinct(self):
        response = SimpleNamespace(
            status_code=401,
            headers={
                "X-RateLimit-Remaining": "4999",
                "X-GitHub-Request-Id": "request-id",
            },
            text='{"message":"Bad credentials"}',
            ok=False,
            json=lambda: {"message": "Bad credentials"},
        )
        with patch.object(webhook, "_github_auth_token", return_value="token"), \
             patch.object(webhook.requests, "get", return_value=response):
            self.assertEqual(
                webhook._github_api("/repos/alidd11/directorder"),
                (False, "auth_error"),
            )

    def test_ci_status_cache_prevents_duplicate_github_probes(self):
        expected = {"state": "success", "sha": "abc123", "text": "Build is green."}
        with patch.object(
            webhook, "_get_ci_status_uncached", return_value=expected
        ) as probe:
            self.assertEqual(webhook.get_ci_status("directorder"), expected)
            self.assertEqual(webhook.get_ci_status("directorder"), expected)
        probe.assert_called_once_with("directorder")

    def test_bot_overview_without_ok_flag_is_connected(self):
        payload = {"members": 42, "open_tickets": 3}
        with patch.object(webhook, "_desklabs_call", return_value=payload):
            result = webhook._probe_bot("Community", "https://bot.test", "secret", "missing")
        self.assertEqual(result["state"], "connected")
        self.assertTrue(result["live"])

    def test_bot_error_remains_visible(self):
        with patch.object(
            webhook, "_desklabs_call", return_value={"ok": False, "error": "http_401"}
        ):
            result = webhook._probe_bot("Community", "https://bot.test", "secret", "missing")
        self.assertEqual(result["state"], "error")
        self.assertIn("401", result["detail"])

    def test_snapshot_never_silently_omits_configured_platforms(self):
        healthy = webhook._connection(
            "Example", "test", "connected", "Working.", configured=True, live=True
        )
        with patch.object(webhook, "_probe_supabase", return_value=healthy), \
             patch.object(webhook, "_probe_calendar", return_value=healthy), \
             patch.object(webhook, "_probe_stripe", return_value=healthy), \
             patch.object(webhook, "_probe_bot", return_value=healthy), \
             patch.object(webhook, "_probe_github", return_value=healthy):
            snapshot = webhook.get_connections_snapshot()
        names = [item["name"] for item in snapshot["connections"]]
        self.assertIn("DirectOrder platform", names)
        self.assertIn("EclipseRBLX platform", names)
        self.assertNotIn("DeskLabs platform", names)
        self.assertGreaterEqual(len(snapshot["connections"]), 11)

    def test_text_status_uses_structured_registry(self):
        snapshot = {
            "connections": [
                webhook._connection(
                    "Supabase", "data", "action_required",
                    "Reconnect the credential.", configured=True, live=False
                )
            ],
            "counts": {"action_required": 1},
            "all_operational": False,
        }
        with patch.object(webhook, "get_connections_snapshot", return_value=snapshot):
            text = webhook.get_connections_status()
        self.assertIn("Supabase: ACTION REQUIRED", text)
        self.assertIn("Reconnect the credential.", text)

    def test_owner_login_creates_authenticated_device_session(self):
        client = webhook.app.test_client()
        with patch.object(webhook, "ORION_PIN", "2468"):
            before = client.get("/auth/status").get_json()
            self.assertFalse(before["authenticated"])
            response = client.post("/auth/login", json={"pin": "2468"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("HttpOnly", response.headers.get("Set-Cookie", ""))
            after = client.get("/auth/status").get_json()
            self.assertTrue(after["authenticated"])

    def test_owner_login_rejects_wrong_pin(self):
        client = webhook.app.test_client()
        with patch.object(webhook, "ORION_PIN", "2468"):
            response = client.post("/auth/login", json={"pin": "0000"})
            self.assertEqual(response.status_code, 401)
            self.assertFalse(client.get("/auth/status").get_json()["authenticated"])

    def test_speak_route_calls_request_handler_not_edge_tts_helper(self):
        client = webhook.app.test_client()
        with patch.object(webhook, "ELEVENLABS_API_KEY", ""), \
             patch.object(webhook, "generate_edge_tts", return_value=b"a" * 600):
            response = client.post(
                "/speak",
                json={"text": "Verification", "agent_id": "orion"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content_type, "audio/mpeg")
        self.assertEqual(response.headers["X-Voice-Source"], "edge")

    def test_chat_keeps_the_primary_command_composer_accessible(self):
        self.assertIn('aria-label="Message JARVIS"', webhook.CHAT_PAGE)
        self.assertIn('role="log" aria-live="polite"', webhook.CHAT_PAGE)
        self.assertIn('aria-label="Primary navigation"', webhook.CHAT_PAGE)

    def test_chat_does_not_disable_mobile_zoom(self):
        self.assertNotIn("user-scalable=no", webhook.CHAT_PAGE)

    def test_chat_motion_avoids_unbounded_transitions(self):
        self.assertNotIn("transition:all", webhook.CHAT_PAGE)
        self.assertIn("--ease-out:cubic-bezier(.23,1,.32,1)", webhook.CHAT_PAGE)
        self.assertIn("--ease-drawer:cubic-bezier(.32,.72,0,1)", webhook.CHAT_PAGE)

    def test_chat_mobile_navigation_surface_extends_through_safe_area(self):
        self.assertIn(
            "--mobile-safe-bottom:max(env(safe-area-inset-bottom,0px),20px)",
            webhook.CHAT_PAGE,
        )
        self.assertIn("#mobile-tabs::after", webhook.CHAT_PAGE)
        self.assertIn(
            "max(env(safe-area-inset-bottom,0px),80px)",
            webhook.CHAT_PAGE,
        )

    def test_pwa_canvas_matches_mobile_navigation_surface(self):
        self.assertIn(
            '<meta name="theme-color" content="#070d14">',
            webhook.CHAT_PAGE,
        )
        response = webhook.app.test_client().get("/manifest.json")
        manifest = response.get_json()
        self.assertEqual(manifest["background_color"], "#070d14")
        self.assertEqual(manifest["theme_color"], "#070d14")
        self.assertIn("no-store", response.headers["Cache-Control"])

    def test_operations_inbox_normalizes_connection_and_approval_work(self):
        snapshot = {
            "connections": [
                webhook._connection(
                    "Calendar", "productivity", "action_required",
                    "Reconnect Calendar.", configured=True, live=False
                )
            ],
            "counts": {"action_required": 1},
        }
        approval = {
            "id": 7,
            "action": "discord.post",
            "context": "Approve an announcement.",
            "status": "pending",
            "created_at": "2026-07-29T12:00:00Z",
        }
        with patch.object(webhook, "list_pending_actions", return_value=[approval]), \
             patch.object(
                 webhook,
                 "get_automation_snapshot",
                 return_value={"work_items": []},
             ):
            inbox = webhook.build_operations_inbox(snapshot)
        kinds = {item["kind"] for item in inbox["items"]}
        self.assertEqual(kinds, {"connection", "approval"})
        self.assertEqual(inbox["counts"]["approval"], 1)
        self.assertEqual(inbox["counts"]["attention"], 1)

    def test_operations_inbox_includes_durable_autonomous_work(self):
        snapshot = {"connections": [], "counts": {}}
        automation = {
            "work_items": [{
                "id": "work-1",
                "company": "EclipseRBLX",
                "kind": "monitor",
                "title": "Orders need review",
                "detail": "The monitor found a material change.",
                "created_at": "2026-07-29T12:00:00Z",
            }]
        }
        with patch.object(webhook, "list_pending_actions", return_value=[]), \
             patch.object(webhook, "get_automation_snapshot", return_value=automation):
            inbox = webhook.build_operations_inbox(snapshot)
        self.assertEqual(len(inbox["items"]), 1)
        self.assertEqual(inbox["items"][0]["kind"], "automation")
        self.assertEqual(inbox["items"][0]["meta"]["work_item_id"], "work-1")

    def test_automation_schedule_baselines_without_startup_replay(self):
        state = {"scheduler": {}, "alert_state": {}, "activity": [], "work_items": []}
        with patch.object(webhook, "_automation_state", return_value=state), \
             patch.object(webhook, "_save_automation_state") as save:
            self.assertFalse(webhook._automation_job_due("monitor", 30))
            self.assertEqual(state["scheduler"]["monitor"]["status"], "baseline")
            self.assertFalse(webhook._automation_job_due("monitor", 30))
        save.assert_called_once_with(state)

    def test_persistent_push_guard_suppresses_same_finding_across_processes(self):
        body = "A material outage is still affecting the same endpoint."
        fingerprint = webhook.hashlib.sha256(body.encode()).hexdigest()[:20]
        state = {
            "scheduler": {},
            "alert_state": {
                "monitor:eclipse": {
                    "fingerprint": fingerprint,
                    "body": body,
                    "last_sent": "2026-07-29T12:00:00",
                }
            },
            "activity": [],
            "work_items": [],
        }
        payload = {
            "body": body,
            "alert_slot": "monitor:eclipse",
            "dedupe_key": body,
        }
        with patch.object(webhook, "_automation_state", return_value=state):
            should_send, token, reason = webhook._prepare_persistent_push(payload, "test")
        self.assertFalse(should_send)
        self.assertEqual(token["fingerprint"], fingerprint)
        self.assertIn("already delivered", reason)

    def test_automation_activity_is_persistent_and_creates_reviewable_work(self):
        state = {"scheduler": {}, "alert_state": {}, "activity": [], "work_items": []}
        payload = {
            "title": "EclipseRBLX - JARVIS",
            "body": "A material change needs review.",
            "company": "EclipseRBLX",
            "kind": "monitor",
            "alert_slot": "monitor:eclipse",
            "create_work_item": True,
        }
        token = {
            "slot": "monitor:eclipse",
            "fingerprint": "finding-1",
            "body": payload["body"],
            "caller": "monitor",
        }
        with patch.object(webhook, "_automation_state", return_value=state), \
             patch.object(webhook, "_save_automation_state") as save:
            webhook._append_automation_activity(
                payload, "monitor", "delivered", alert_token=token
            )
        save.assert_called_once_with(state)
        self.assertEqual(state["activity"][0]["delivery"], "delivered")
        self.assertEqual(state["work_items"][0]["status"], "open")
        self.assertEqual(
            state["alert_state"]["monitor:eclipse"]["fingerprint"],
            "finding-1",
        )

    def test_live_panel_surfaces_autonomy_and_supports_notification_deep_links(self):
        self.assertIn("Recent activity", webhook.CHAT_PAGE)
        self.assertIn("Open autonomous work", webhook.CHAT_PAGE)
        self.assertIn("new URLSearchParams(window.location.search).get('panel')", webhook.CHAT_PAGE)
        self.assertIn("/automation/work/", webhook.CHAT_PAGE)

    def test_autonomous_work_can_be_closed_without_deleting_history(self):
        state = {
            "scheduler": {},
            "alert_state": {},
            "activity": [{"id": "activity-1"}],
            "work_items": [{"id": "work-1", "status": "open"}],
        }
        client = webhook.app.test_client()
        with patch.object(webhook, "authority_context", return_value=webhook.AUTHORITY_OWNER), \
             patch.object(webhook, "_automation_state", return_value=state), \
             patch.object(webhook, "_save_automation_state") as save:
            response = client.post("/automation/work/work-1/resolve")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["resolved"])
        self.assertEqual(state["work_items"][0]["status"], "done")
        self.assertEqual(state["activity"], [{"id": "activity-1"}])
        save.assert_called_once_with(state)

    def test_memory_only_learns_durable_owner_statements(self):
        memory = {"facts": []}
        added = webhook.record_owner_memory(
            "We decided to launch on Friday. Can you check Stripe?", memory
        )
        self.assertEqual(added, 1)
        self.assertEqual(memory["facts"][0]["source"], "owner_statement")
        self.assertEqual(memory["facts"][0]["confidence"], "high")
        self.assertNotIn("Stripe", memory["facts"][0]["fact"])

    def test_memory_learns_plain_owner_assertions_about_a_business(self):
        memory = {"facts": []}
        added = webhook.record_owner_memory(
            "DirectOrder is not publicly available.", memory
        )
        self.assertEqual(added, 1)
        self.assertEqual(
            memory["facts"][0]["fact"],
            "DirectOrder is not publicly available.",
        )
        self.assertGreaterEqual(memory["facts"][0]["score"], 4)

    def test_latest_owner_assertion_replaces_its_contradiction(self):
        memory = {"facts": []}
        webhook.record_owner_memory(
            "DirectOrder is publicly available.", memory
        )
        webhook.record_owner_memory(
            "DirectOrder is not publicly available.", memory
        )
        self.assertEqual(len(memory["facts"]), 1)
        self.assertEqual(
            memory["facts"][0]["fact"],
            "DirectOrder is not publicly available.",
        )
        self.assertEqual(
            memory["facts"][0]["subject_key"],
            "directorder availability",
        )

    def test_owner_truth_is_available_to_a_fresh_priority_query(self):
        memory = {"session_count": 2, "facts": []}
        webhook.record_owner_memory(
            "DirectOrder is not publicly available.", memory
        )
        reloaded_memory = {
            "session_count": 3,
            "facts": [dict(memory["facts"][0])],
        }
        block = webhook.build_memory_block(
            reloaded_memory,
            "What do you remember about our current priorities?",
        )
        self.assertIn("DirectOrder is not publicly available", block)
        self.assertIn("OWNER-STATED", block)

    def test_explicit_memory_tool_remains_authoritative_owner_truth(self):
        memory = {"session_count": 2, "facts": []}
        webhook.upsert_fact(
            memory,
            "DirectOrder is not publicly available.",
            source="explicit_tool",
            confidence="high",
            score=5,
        )
        block = webhook.build_memory_block(
            memory,
            "What do you remember about our current priorities?",
        )
        self.assertIn("OWNER-STATED DURABLE TRUTHS", block)
        self.assertIn("DirectOrder is not publicly available", block)

    def test_fresh_group_context_reads_isolated_business_truths(self):
        directorder = {"session_count": 8, "facts": []}
        webhook.record_owner_memory(
            "DirectOrder is not publicly available.", directorder
        )
        empty = {"session_count": 1, "facts": []}
        with patch.object(
            webhook,
            "load_memory",
            side_effect=[directorder, empty, empty],
        ):
            context = webhook.build_group_memory_context(
                {"session_count": 2, "facts": []}
            )
        block = webhook.build_memory_block(
            context,
            "What do you remember about our current priorities?",
        )
        self.assertIn("[DirectOrder]", block)
        self.assertIn("not publicly available", block)

    def test_memory_does_not_store_questions_or_short_commands(self):
        memory = {"facts": []}
        added = webhook.record_owner_memory(
            "Do we have eleven integrations? Check it.", memory
        )
        self.assertEqual(added, 0)
        self.assertEqual(memory["facts"], [])

    def test_memory_retrieval_prefers_query_relevant_facts(self):
        memory = {
            "session_count": 4,
            "facts": [
                {
                    "fact": "We decided the Eclipse launch is Friday.",
                    "score": 3,
                    "ts": "2026-07-29T12:00:00",
                    "source": "owner_statement",
                },
                {
                    "fact": "DirectOrder uses blue buttons.",
                    "score": 1,
                    "ts": "2026-07-29T13:00:00",
                    "source": "legacy",
                },
            ],
        }
        block = webhook.build_memory_block(memory, "When is the Eclipse launch?")
        self.assertIn("Eclipse launch is Friday", block)
        self.assertNotIn("blue buttons", block)

    def test_owner_corrections_are_durable_constraints(self):
        memory = {}
        recorded = webhook.record_memory_correction(
            memory,
            "That's wrong, Calendar is connected now.",
            "Calendar is disconnected.",
        )
        self.assertTrue(recorded)
        block = webhook.build_memory_block(memory, "Is Calendar connected?")
        self.assertIn("Calendar is connected now", block)

    def test_reflection_does_not_save_to_the_wrong_company_row(self):
        memory = {}
        with patch.object(webhook, "save_memory") as save:
            webhook.extract_session_reflection(
                [{"agent": "orion", "text": "It is connected."}],
                memory,
                "Check Eclipse Discord.",
            )
        save.assert_not_called()
        self.assertEqual(
            memory["reflections"][0]["request"],
            "Check Eclipse Discord.",
        )
        self.assertNotIn("summary", memory["reflections"][0])

    def test_assistant_reflection_summaries_are_not_replayed_as_memory(self):
        memory = {
            "reflections": [{
                "request": "What are our priorities?",
                "summary": "JARVIS invented an urgent restaurant churn priority.",
                "ts": "2026-07-29T12:00:00",
            }],
        }
        block = webhook.build_memory_block(
            memory,
            "What are our priorities?",
        )
        self.assertIn("What are our priorities", block)
        self.assertNotIn("invented an urgent restaurant", block)

    def test_structured_response_fields_survive_parsing(self):
        turns = webhook.parse_turns(
            '{"turns":[{"agent":"orion","title":"Connections healthy",'
            '"text":"All eleven are connected.","confidence":"high",'
            '"status":"done","evidence":["Live connection registry"]}]}'
        )
        self.assertEqual(turns[0]["title"], "Connections healthy")
        self.assertEqual(turns[0]["status"], "done")
        self.assertEqual(turns[0]["evidence"], ["Live connection registry"])

    def test_malformed_trailing_envelope_never_leaks_into_reply(self):
        raw = (
            "DirectOrder is not publicly available. That remains a current "
            "constraint. "
            '{"turns":[{"agent":"orion","title":"Current priority",'
            '"text":"DirectOrder remains private., "status":"answer",'
            '"evidence":["Owner statement"]}]}'
        )
        turns = webhook.parse_turns(raw)
        self.assertEqual(len(turns), 1)
        self.assertIn("DirectOrder is not publicly available", turns[0]["text"])
        self.assertNotIn('{"turns"', turns[0]["text"])
        self.assertNotIn('"status"', turns[0]["text"])

    def test_malformed_pure_envelope_salvages_text_without_json(self):
        raw = (
            '{"turns":[{"agent":"orion","title":"Current priority",'
            '"text":"DirectOrder remains private., "status":"answer",'
            '"evidence":["Owner statement"]}]}'
        )
        turns = webhook.parse_turns(raw)
        self.assertEqual(len(turns), 1)
        self.assertIn("DirectOrder remains private", turns[0]["text"])
        self.assertNotIn('"status"', turns[0]["text"])
        self.assertNotIn('{"turns"', turns[0]["text"])

    def test_workspace_surfaces_memory_automation_and_safe_response_rendering(self):
        self.assertIn('id="empty-memory-title"', webhook.CHAT_PAGE)
        self.assertIn('id="empty-automation-title"', webhook.CHAT_PAGE)
        self.assertIn("lp-memory-grid", webhook.CHAT_PAGE)
        self.assertIn("Saved to durable memory", webhook.CHAT_PAGE)
        self.assertIn("#command-empty[hidden]{display:none}", webhook.CHAT_PAGE)
        self.assertIn("body.textContent = text", webhook.CHAT_PAGE)
        self.assertNotIn("d.innerHTML = '<span class=\"tmeta\">'+label", webhook.CHAT_PAGE)

    def test_eclipse_discord_tool_is_blocked_from_directorder_context(self):
        tool = SimpleNamespace(name="discord_overview", input={})
        result, _ = webhook.handle_tool(
            tool, {}, company="directorder",
            request_authority=webhook.AUTHORITY_OWNER,
        )
        self.assertIn("isolated", result)
        self.assertIn("EclipseRBLX", result)

    def test_discord_post_rejects_directorder_content_before_external_call(self):
        payload = {
            "company": "eclipse",
            "channelId": "123",
            "content": "DirectOrder restaurant update",
        }
        with patch.object(webhook, "_execute_registered_action") as execute:
            result = webhook.execute_action(
                "discord.post", payload, webhook.AUTHORITY_OWNER, caller="test"
            )
        self.assertFalse(result["ok"])
        self.assertIn("DirectOrder-specific", result["reason"])
        execute.assert_not_called()

    def test_discord_wording_routes_to_eclipse(self):
        company, _ = webhook.resolve_company(
            "Send this to the Discord channel", "directorder"
        )
        self.assertEqual(company, "eclipse")


if __name__ == "__main__":
    unittest.main()
