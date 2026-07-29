import os
import unittest
from unittest.mock import patch

os.environ.setdefault("ORION_HEARTBEAT", "off")

import webhook


class ConnectionRegistryTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
