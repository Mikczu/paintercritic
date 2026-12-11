"""Entry point for the Painter/Critic multi-agent system using Google ADK."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import os
import sys
from typing import Any, TextIO
import warnings

from dotenv import load_dotenv
from google.genai import types

# Suppress ADK's informational LoopAgent deprecation notice so console logs stay clean.
warnings.filterwarnings(
    "ignore",
    message="LoopAgent is deprecated.*",
    category=DeprecationWarning,
)

from google.adk.runners import InMemoryRunner  # noqa: E402

from agents import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    MAX_LOOP_ITERATIONS,
    SUBJECT_PROMPT,
    create_agents,
    create_lehmus_model,
    resolve_lehmus_api_base,
    resolve_lehmus_api_key,
    resolve_lehmus_model_id,
)
from canvas import canvas_manager  # noqa: E402

APP_NAME = "painter_critic_adk"
USER_ID = "university_assignment_user"


class ConversationLogger:
    """Simultaneously prints to stdout and writes/flushes to conversation_log.txt."""

    def __init__(self, log_file: TextIO) -> None:
        self._file = log_file

    def log(self, message: str = "") -> None:
        print(message, flush=True)
        self._file.write(message + "\n")
        self._file.flush()


def validate_environment() -> tuple[str, str, str]:
    """Ensure LEHMUS_API_KEY, LEHMUS_MODEL, and LEHMUS_API_BASE are configured in .env."""
    load_dotenv()
    errors: list[str] = []
    api_key = ""
    model_id = ""
    api_base = ""

    for resolver, label in (
        (resolve_lehmus_api_key, "api_key"),
        (resolve_lehmus_model_id, "model_id"),
        (resolve_lehmus_api_base, "api_base"),
    ):
        try:
            val = resolver()
            if label == "api_key":
                api_key = val
            elif label == "model_id":
                model_id = val
            else:
                api_base = val
        except RuntimeError as exc:
            errors.append(f"  - {exc}")

    if errors:
        joined = "\n".join(errors)
        raise RuntimeError(
            "Incomplete environment configuration:\n"
            f"{joined}\n\n"
            "Please copy '.env.example' to '.env' and set LEHMUS_API_KEY, "
            "LEHMUS_MODEL, and LEHMUS_API_BASE.\n"
            "Note: Ensure you are connected to the University network or VPN."
        )
    return api_key, model_id, api_base


def _format_json(payload: Any) -> str:
    """Format tool arguments/responses cleanly on a single readable line."""
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(payload)


def log_event(event: Any, logger: ConversationLogger, current_round: int) -> int:
    """Log an ADK Event (author, tool calls, tool responses, text, and snapshots).

    Returns the updated round counter for display headers.
    """
    if getattr(event, "partial", False):
        return current_round

    author = getattr(event, "author", "unknown") or "unknown"
    function_calls = event.get_function_calls() if hasattr(event, "get_function_calls") else []
    function_responses = (
        event.get_function_responses() if hasattr(event, "get_function_responses") else []
    )

    text_parts: list[str] = []
    if getattr(event, "content", None) and getattr(event.content, "parts", None):
        for part in event.content.parts:
            if getattr(part, "text", None):
                cleaned = part.text.strip()
                if cleaned:
                    text_parts.append(cleaned)

    state_delta: dict[str, Any] = {}
    if getattr(event, "actions", None) and getattr(event.actions, "state_delta", None):
        state_delta = dict(event.actions.state_delta)

    escalated = bool(getattr(getattr(event, "actions", None), "escalate", False))

    for fc in function_calls:
        args_str = _format_json(fc.args or {})
        logger.log(f"[{author}] TOOL CALL -> {fc.name}({args_str})")

    for fr in function_responses:
        resp_str = _format_json(fr.response or {})
        logger.log(f"[{author}] TOOL RESPONSE <- {fr.name}: {resp_str}")

    for text in text_parts:
        logger.log(f"\n[{author}] TEXT RESPONSE:\n{text}\n")

    if "latest_round_image" in state_delta:
        saved_img = state_delta["latest_round_image"]
        completed_round = state_delta.get("completed_rounds", current_round)
        current_round = int(completed_round)
        logger.log(
            f"[{author}] SNAPSHOT SAVED -> {saved_img} (Round {current_round} complete)"
        )
        logger.log("-" * 78)

    if escalated:
        logger.log(f"[{author}] LOOP EXIT -> exit_loop triggered; stopping painting_loop.")

    return current_round


async def run_painting_session(
    subject_prompt: str = SUBJECT_PROMPT,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> int:
    """Execute the ADK Painter/Critic LoopAgent session and log all events."""
    api_key, resolved_model, resolved_base = validate_environment()

    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.abspath(os.path.join(output_dir, "conversation_log.txt"))
    abs_output_dir = os.path.abspath(output_dir)

    canvas_manager.reset()
    saved_images: list[str] = []

    llm_model = create_lehmus_model(
        api_key=api_key,
        model_id=resolved_model,
        api_base=resolved_base,
    )
    _, _, loop_agent = create_agents(llm_model=llm_model, output_dir=output_dir)

    with open(log_path, "w", encoding="utf-8") as log_file:
        logger = ConversationLogger(log_file)
        started_at = datetime.now().isoformat(timespec="seconds")

        logger.log("=" * 78)
        logger.log("PAINTER / CRITIC MULTI-AGENT SYSTEM (Google ADK 2.14.1)")
        logger.log("=" * 78)
        logger.log(f"Started at     : {started_at}")
        logger.log("Model Config   : Loaded from .env (LiteLLM OpenAI-compatible endpoint)")
        logger.log(f"Canvas Size    : {canvas_manager.width}x{canvas_manager.height} RGB")
        logger.log(f"Max Iterations : {MAX_LOOP_ITERATIONS}")
        logger.log(f"Subject Prompt : {subject_prompt}")
        logger.log("=" * 78 + "\n")

        initial_message = types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        "Please paint and iteratively refine the following 200x200 scene:\n\n"
                        f"{subject_prompt}"
                    )
                )
            ],
        )

        current_round = 0
        last_author: str | None = None

        try:
            async with InMemoryRunner(agent=loop_agent, app_name=APP_NAME) as runner:
                session = await runner.session_service.create_session(
                    app_name=APP_NAME,
                    user_id=USER_ID,
                )

                async for event in runner.run_async(
                    user_id=USER_ID,
                    session_id=session.id,
                    new_message=initial_message,
                ):
                    author = getattr(event, "author", None)
                    if author == "painter_agent" and last_author != "painter_agent":
                        upcoming_round = canvas_manager.round_counter + 1
                        logger.log(f"\n>>> ROUND {upcoming_round:02d} — PAINTER TURN <<<")
                    elif author == "critic_agent" and last_author != "critic_agent":
                        eval_round = max(1, canvas_manager.round_counter)
                        logger.log(f"\n>>> ROUND {eval_round:02d} — CRITIC EVALUATION <<<")
                    if author in {"painter_agent", "critic_agent"}:
                        last_author = author

                    current_round = log_event(event, logger, current_round)

                    if (
                        getattr(event, "actions", None)
                        and getattr(event.actions, "state_delta", None)
                        and "latest_round_image" in event.actions.state_delta
                    ):
                        saved_images.append(
                            os.path.abspath(event.actions.state_delta["latest_round_image"])
                        )
        except KeyboardInterrupt:
            logger.log("\n[SYSTEM] Execution interrupted by user (KeyboardInterrupt).")
        finally:
            total_rounds = canvas_manager.round_counter
            logger.log("\n" + "=" * 78)
            logger.log("EXECUTION SUMMARY")
            logger.log("=" * 78)
            logger.log(f"Total rounds completed : {total_rounds}")
            logger.log(f"Saved images directory : {abs_output_dir}")
            if saved_images:
                logger.log(
                    f"Saved round snapshots  : {os.path.basename(saved_images[0])} .. "
                    f"{os.path.basename(saved_images[-1])} ({len(saved_images)} files)"
                )
                for img_path in saved_images:
                    logger.log(f"  - {img_path}")
            else:
                logger.log("Saved round snapshots  : None")
            logger.log(f"Conversation log path  : {log_path}")
            logger.log("=" * 78)

    return canvas_manager.round_counter


def main() -> None:
    """CLI entry point."""
    try:
        asyncio.run(run_painting_session())
    except RuntimeError as exc:
        print(f"Configuration Error:\n{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
