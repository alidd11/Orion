"""
webhook.py — Orion webhook server
Receives data from DirectOrder and responds with instructions.
"""

import os
import hmac
import hashlib
import json
import logging
from datetime import datetime

from flask import Flask, request, jsonify

app = Flask(__name__)
logger = logging.getLogger(__name__)

HMAC_SECRET = os.environ.get("ORION_HMAC_SECRET", "")


def verify_signature(payload: bytes, signature: str) -> bool:
    if not HMAC_SECRET:
        return True
    expected = hmac.new(
        HMAC_SECRET.encode(),
        payload,
        hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Orion is online", "time": datetime.utcnow().isoformat()})


@app.route("/hooks/directorder", methods=["POST"])
def directorder_webhook():
    signature = request.headers.get("X-Orion-Signature", "")
    if not verify_signature(request.data, signature):
        return jsonify({"error": "Invalid signature"}), 401

    payload = request.get_json()
    logger.info("Received from DirectOrder: %s", json.dumps(payload))

    # Acknowledge receipt — Orion processing happens here in Tier 3+
    return jsonify({
        "status": "received",
        "message": "Orion acknowledged",
        "timestamp": datetime.utcnow().isoformat()
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
