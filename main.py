"""
main.py — Orion entry point
"""

import logging
import os
import sys

import yaml
from dotenv import load_dotenv

load_dotenv()

with open("config.yaml") as f:
    CONFIG = yaml.safe_load(f)

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=getattr(logging, CONFIG["logging"]["level"], logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(CONFIG["logging"]["file"]),
    ],
)
logger = logging.getLogger("orion.main")

from core.brain import send_turn
from core.registry import get_schemas, dispatch, requires_confirmation

SYSTEM_PROMPT = CONFIG["agent"]["personality"]


def run_text_loop() -> None:
    agent_name = CONFIG["agent"]["name"]
    model = CONFIG["model"]["model_name"]
    max_tokens = CONFIG["model"]["max_tokens"]
    history: list[dict] = []

    print(f"\n{'='*60}")
    print(f"  {agent_name} — DirectOrder.uk")
    print(f"  Type your message. 'exit' to quit.")
    print(f"{'='*60}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{agent_name}: Shutting down.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            print(f"{agent_name}: Shutting down.")
            break

        history.append({"role": "user", "content": user_input})

        print(f"\n{agent_name}: ", end="", flush=True)
        reply_chunks = []
        tool_calls = []

        for chunk in send_turn(
            system_prompt=SYSTEM_PROMPT,
            history=history,
            tools=get_schemas() or None,
            model=model,
            max_tokens=max_tokens,
        ):
            if isinstance(chunk, str):
                print(chunk, end="", flush=True)
                reply_chunks.append(chunk)
            elif isinstance(chunk, dict) and chunk.get("type") == "tool_use":
                tool_calls.append(chunk)

        print("\n")
        reply = "".join(reply_chunks)
        if reply:
            history.append({"role": "assistant", "content": reply})

        for call in tool_calls:
            name = call["name"]
            if requires_confirmation(name):
                answer = input(
                    f"{agent_name} wants to run '{name}' with {call['input']}. Allow? [y/N] "
                ).strip().lower()
                if answer != "y":
                    print(f"{agent_name}: Skipped '{name}'.")
                    continue
            result = dispatch(name, call["input"])
            # send_turn streams text and tool_use events but does not expose the
            # raw assistant content blocks, so feed results back as a plain
            # follow-up turn - sufficient for this simple local CLI loop.
            history.append({"role": "user",
                            "content": f"[tool result for {name}]: {result}"})


if __name__ == "__main__":
    run_text_loop()