"""
core/brain.py — provider seam. Nothing else touches the Anthropic SDK.
"""

import os
import logging
import anthropic

logger = logging.getLogger(__name__)
_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def send_turn(*, system_prompt, history, tools=None,
              model="claude-sonnet-4-6", max_tokens=1024):
    client = _get_client()
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=history,
    )
    if tools:
        kwargs["tools"] = tools

    try:
        with client.messages.stream(**kwargs) as stream:
            for event in stream:
                if (hasattr(event, "type")
                        and event.type == "content_block_delta"
                        and hasattr(event.delta, "text")):
                    yield event.delta.text

            final = stream.get_final_message()
            for block in final.content:
                if block.type == "tool_use":
                    yield {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }

            usage = final.usage
            logger.debug("Tokens — in: %d, out: %d",
                         usage.input_tokens, usage.output_tokens)

    except anthropic.APIConnectionError:
        yield "\n[Orion: Can't reach the API. Check your connection.]"
    except anthropic.RateLimitError:
        yield "\n[Orion: Rate limited. Try again in a moment.]"
    except anthropic.APIStatusError as e:
        yield f"\n[Orion: API error {e.status_code}. Check logs.]"
