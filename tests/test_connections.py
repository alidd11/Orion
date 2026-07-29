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
        with patch.object(webhook, "list_pending_actions", return_value=[approval]):
            inbox = webhook.build_operations_inbox(snapshot)
        kinds = {item["kind"] for item in inbox["items"]}
        self.assertEqual(kinds, {"connection", "approval"})
        self.assertEqual(inbox["counts"]["approval"], 1)
        self.assertEqual(inbox["counts"]["attention"], 1)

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
