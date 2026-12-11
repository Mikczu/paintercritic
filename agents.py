"""Multi-agent Painter/Critic orchestration and multimodal vision callbacks using Google ADK."""

from __future__ import annotations

import os
from typing import Callable

from dotenv import load_dotenv
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import exit_loop
from google.genai import types

from canvas import DRAWING_TOOLS, canvas_manager

load_dotenv()

_PLACEHOLDER_ENV_VALUES = frozenset({
    "your_api_key_here",
    "your_model_id_here",
    "openai/your_model_id_here",
    "https://your_api_base_url_here/v1",
})


def resolve_lehmus_api_key(raw_api_key: str | None = None) -> str:
    """Resolve and validate LEHMUS_API_KEY from argument or environment."""
    candidate = (
        raw_api_key
        if raw_api_key is not None
        else os.environ.get("LEHMUS_API_KEY", "")
    ).strip()
    if not candidate or candidate in _PLACEHOLDER_ENV_VALUES:
        raise RuntimeError(
            "Missing or placeholder LEHMUS_API_KEY. Set LEHMUS_API_KEY in your .env file."
        )
    return candidate


def resolve_lehmus_model_id(raw_model: str | None = None) -> str:
    """Resolve and validate LEHMUS_MODEL from argument or environment.

    Automatically prefixes bare deployment IDs with 'openai/' so LiteLLM
    routes requests through its OpenAI-compatible provider.
    """
    candidate = (
        raw_model
        if raw_model is not None
        else os.environ.get("LEHMUS_MODEL") or os.environ.get("LEHMUS_MODEL_ID") or ""
    ).strip()
    if not candidate or candidate in _PLACEHOLDER_ENV_VALUES:
        raise RuntimeError(
            "Missing or placeholder LEHMUS_MODEL. Set LEHMUS_MODEL in your .env file."
        )
    if "/" not in candidate:
        return f"openai/{candidate}"
    return candidate


def resolve_lehmus_api_base(raw_api_base: str | None = None) -> str:
    """Resolve and validate LEHMUS_API_BASE from argument or environment."""
    candidate = (
        raw_api_base
        if raw_api_base is not None
        else os.environ.get("LEHMUS_API_BASE", "")
    ).strip()
    if not candidate or candidate in _PLACEHOLDER_ENV_VALUES:
        raise RuntimeError(
            "Missing or placeholder LEHMUS_API_BASE. Set LEHMUS_API_BASE in your .env file."
        )
    return candidate


MAX_LOOP_ITERATIONS = 30
DEFAULT_OUTPUT_DIR = "output"

CANVAS_IMAGE_PROMPT = "Here is the current 200x200 canvas image:"

SUBJECT_PROMPT = (
    "A cozy red Nordic cottage with a pitched dark-gray roof, a chimney with curling "
    "white smoke, a yellow door and two lit windows, standing on a rolling green hill "
    "under a bright blue sky with a warm yellow sun, two fluffy white clouds, and two "
    "dark-green pine trees beside the house."
)

PAINTER_INSTRUCTION = f"""You are a skilled geometric digital illustrator working on a persistent **200x200 pixel** RGB canvas.

### Target Subject
"{SUBJECT_PROMPT}"

### Canvas Coordinate System
- Resolution: **200 x 200 pixels**.
- Origin `(0, 0)` is at the **top-left** corner.
- `(199, 199)` is at the **bottom-right** corner.
- `x` increases left-to-right (`0` to `199`); `y` increases top-to-bottom (`0` to `199`).
- The canvas persists across turns: every drawing tool paints directly on top of existing pixels. Calling `fill_background` overwrites the entire canvas, so only call `fill_background` on Round 1 (blank white canvas) or if you intentionally need to rebuild the entire scene from back to front.

### Workflow Rules
1. **Always inspect the attached 200x200 canvas image first** before choosing tool calls so your coordinates align accurately with what is currently rendered.
2. **On Round 1 (when the canvas is blank white):**
   Build the complete scene in painter's order (back-to-front layers) by making multiple tool calls in a single turn:
   - **Layer 1 (Sky):** Fill the background with a bright blue sky (e.g., `#87CEEB` or `#5DADE2`).
   - **Layer 2 (Sun & Clouds):** Draw a warm yellow sun (`draw_ellipse`) in the upper sky and two fluffy white clouds (compose each cloud from 3 overlapping white ellipses so they look genuinely fluffy rather than flat single ovals).
   - **Layer 3 (Rolling Green Hill):** Draw a rolling green hill across the lower canvas (`y` roughly `130..199`) using wide overlapping green ellipses and base fill so no blank gaps remain at the bottom corners.
   - **Layer 4 (Cottage, Chimney, Smoke & Roof):** Draw a chimney with 3-4 ascending, slightly drifting white/light-gray smoke ellipses (`draw_ellipse`), the red Nordic cottage walls (`draw_rectangle`, e.g. `#B22222` or `#C0392B`, optionally with crisp white Nordic corner trim), and a pitched dark-gray triangular roof (`draw_polygon`, e.g. `#3A3F44`) slightly overhanging the walls.
   - **Layer 5 (Pine Trees):** Draw two dark-green pine trees beside the cottage (brown rectangular trunks grounded on the hill + 2-3 stacked dark-green triangular `draw_polygon` foliage tiers per tree).
   - **Layer 6 (Door & Lit Windows):** Draw a yellow door resting cleanly on the bottom edge of the cottage wall (plus a small doorknob or trim) and two warm lit windows (`#FFE066` / `#FFF3B0`) symmetrically positioned on the cottage facade with window crossbars (`draw_line`).
3. **On Subsequent Rounds:**
   - Read the Critic's feedback carefully and cross-check it against the attached canvas image.
   - Latest Critic feedback (if any):
     {{critic_feedback?}}
   - Apply targeted fixes using your drawing tools. Remember layer order: if you repaint a background region (like sky or cottage wall) to erase an artifact, redraw any foreground details (like windows, door, roof overhang, or smoke) that overlap that region.
4. **Turn Summary:**
   - After your tool calls succeed, conclude your turn with a concise summary of what you drew or modified.
"""

CRITIC_INSTRUCTION = f"""You are a rigorous visual art critic evaluating a **200x200 pixel** digital illustration.

### Target Subject
"{SUBJECT_PROMPT}"

### Canvas Coordinate System
- Resolution: **200 x 200 pixels** (`(0, 0)` top-left to `(199, 199)` bottom-right).
- Current completed Painter rounds: {{completed_rounds?}}

### Evaluation Rules
1. **Judge strictly from the attached 200x200 canvas image**, NEVER from what the Painter claimed to draw in text. If the Painter says they drew windows, clouds, or pine trees, verify that they are actually visible, unoccluded, properly colored, and recognizable in the PNG image.
2. Check every required element from the prompt:
   - Cozy red Nordic cottage body
   - Pitched dark-gray roof properly seated on and slightly overhanging the cottage walls
   - Chimney emerging from the roof with curling white smoke puffs rising cleanly
   - Yellow door grounded at the bottom of the cottage wall
   - Two clearly visible lit windows (balanced placement, readable frames/panes)
   - Rolling green hill filling the lower foreground cleanly
   - Bright blue sky with a warm yellow sun
   - Two distinct fluffy white clouds
   - Two dark-green pine trees beside the house (grounded on the hill, layered conifer silhouette)
3. Unless you are calling `exit_loop`, structure your critique into **exactly these three sections**:
   1. **What works well**
   2. **Visual issues to fix** (cite specific visual locations / approximate pixel regions `[x, y]`, overlaps, missing or covered elements, proportions, or contrast issues)
   3. **Actionable next steps** (2-4 concrete, coordinate-guided instructions for the Painter's next round)

### Stopping Criteria (`exit_loop`)
- **Do NOT stop prematurely on Round 1 or Round 2** if the illustration can still be meaningfully improved in composition, detail, fluffiness of clouds, curling smoke trajectory, window panes/trim, or pine tree layering.
- Call `exit_loop` **only** when ALL elements of the target subject are clearly recognizable in the attached image, proportions and placement look balanced, and there are no major visual defects (such as floating objects, overwritten details, or misaligned geometry).
- When calling `exit_loop`, also provide a brief final appraisal summarizing why the painting is complete.
"""


def _is_injected_canvas_content(content: types.Content) -> bool:
    """Return True if a Content object is a previously injected canvas snapshot."""
    if content.role != "user" or not content.parts:
        return False
    return any(
        part.text == CANVAS_IMAGE_PROMPT
        for part in content.parts
        if part.text is not None
    )


def inject_canvas_before_model_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Attach the latest rendered 200x200 PNG canvas to the outgoing LlmRequest.

    Ensures both Painter and Critic inspect the real rendered pixels via LiteLLM's
    multimodal vision conversion without accumulating duplicate stale images across
    tool calls within a turn.
    """
    _ = callback_context
    png_bytes = canvas_manager.get_png_bytes()
    image_part = types.Part.from_bytes(data=png_bytes, mime_type="image/png")

    # Defensively strip any earlier injected canvas block on this request instance.
    llm_request.contents = [
        content
        for content in llm_request.contents
        if not _is_injected_canvas_content(content)
    ]

    llm_request.contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=CANVAS_IMAGE_PROMPT),
                image_part,
            ],
        )
    )
    return None


def make_save_round_after_agent_callback(
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> Callable[[CallbackContext], types.Content | None]:
    """Create an after_agent_callback for Painter that saves output/round_NNN.png."""

    def save_round_after_agent_callback(
        callback_context: CallbackContext,
    ) -> types.Content | None:
        saved_path = canvas_manager.save_round_image(output_dir=output_dir)
        callback_context.state["completed_rounds"] = canvas_manager.round_counter
        callback_context.state["latest_round_image"] = saved_path
        return None

    return save_round_after_agent_callback


save_round_after_agent_callback = make_save_round_after_agent_callback(DEFAULT_OUTPUT_DIR)


def create_lehmus_model(
    api_key: str | None = None,
    model_id: str | None = None,
    api_base: str | None = None,
) -> LiteLlm:
    """Instantiate the Lehmus AI LiteLlm model wrapper strictly from .env / environment."""
    load_dotenv()
    resolved_key = resolve_lehmus_api_key(api_key)
    resolved_model = resolve_lehmus_model_id(model_id)
    resolved_base = resolve_lehmus_api_base(api_base)
    return LiteLlm(
        model=resolved_model,
        api_base=resolved_base,
        api_key=resolved_key,
    )


def create_agents(
    llm_model: BaseLlm | None = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> tuple[LlmAgent, LlmAgent, LoopAgent]:
    """Build (painter_agent, critic_agent, painting_loop) using ADK primitives."""
    active_model = llm_model if llm_model is not None else create_lehmus_model()

    painter = LlmAgent(
        name="painter_agent",
        description="Geometric digital painter that draws on the 200x200 canvas using drawing tools.",
        model=active_model,
        instruction=PAINTER_INSTRUCTION,
        tools=DRAWING_TOOLS,
        before_model_callback=inject_canvas_before_model_callback,
        after_agent_callback=make_save_round_after_agent_callback(output_dir=output_dir),
    )

    critic = LlmAgent(
        name="critic_agent",
        description="Visual art critic that inspects the 200x200 PNG canvas and calls exit_loop when complete.",
        model=active_model,
        instruction=CRITIC_INSTRUCTION,
        tools=[exit_loop],
        output_key="critic_feedback",
        before_model_callback=inject_canvas_before_model_callback,
    )

    loop = LoopAgent(
        name="painting_loop",
        description="Iteratively alternates between painter_agent and critic_agent.",
        sub_agents=[painter, critic],
        max_iterations=MAX_LOOP_ITERATIONS,
    )
    return painter, critic, loop


# Expose module-level model and agents when .env is configured, without hardcoding
# any model ID, endpoint URL, or API key in source code.
model: LiteLlm | None
painter_agent: LlmAgent | None
critic_agent: LlmAgent | None
painting_loop: LoopAgent | None

try:
    model = create_lehmus_model()
    painter_agent, critic_agent, painting_loop = create_agents(
        llm_model=model,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
except RuntimeError:
    model = None
    painter_agent = None
    critic_agent = None
    painting_loop = None
