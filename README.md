# Painter / Critic Multi-Agent System (Google ADK 2.14.1)

A modular multi-agent digital illustration system built with **Google's Agent Development Kit (`google-adk==2.14.1`)**, **LiteLLM (`litellm==1.109.1`)**, and **Pillow**. Two multimodal vision agents—a **Painter** and a **Critic**—collaborate iteratively inside an ADK `LoopAgent` to render and refine a 200x200 RGB geometric illustration using Lehmus AI's OpenAI-compatible vision endpoint.

---

## 1. Overview & Subject Prompt

In each iteration of the `painting_loop`:

1. **`painter_agent`** inspects the actual rendered 200x200 PNG canvas alongside any prior feedback from the Critic, invokes multi-pixel geometric drawing tools on the shared Pillow canvas, and summarizes its changes.
2. When `painter_agent` finishes its turn, an `after_agent_callback` automatically snapshots the canvas to `output/round_001.png`, `output/round_002.png`, and so on.
3. **`critic_agent`** inspects the newly rendered 200x200 PNG snapshot (ignoring unverified claims in text), produces structured three-part visual feedback (`output_key="critic_feedback"`), or invokes ADK's built-in `exit_loop` tool once every element of the prompt is clearly recognizable, balanced, and free of major defects.

### Target Subject Prompt

> *"A cozy red Nordic cottage with a pitched dark-gray roof, a chimney with curling white smoke, a yellow door and two lit windows, standing on a rolling green hill under a bright blue sky with a warm yellow sun, two fluffy white clouds, and two dark-green pine trees beside the house."*

---

## 2. Project Structure

```text
painter-critic-adk/
├── .env.example         # Template for LEHMUS_API_KEY, LEHMUS_MODEL, and LEHMUS_API_BASE
├── .gitignore           # Excludes .env, .venv/, __pycache__/, *.pyc, .DS_Store
├── requirements.txt     # Pinned dependencies (google-adk==2.14.1, litellm==1.109.1, pillow, python-dotenv)
├── README.md            # Architecture, setup guide, design decisions, and observation template
├── main.py              # Entry point: API key validation, InMemoryRunner, event streaming & dual logging
├── canvas.py            # 200x200 RGB Pillow CanvasManager + 5 ADK drawing tool functions
├── agents.py            # LiteLlm config, Painter & Critic LlmAgents, callbacks, and LoopAgent
├── test_canvas.py       # Unit & integration tests for CanvasManager, tools, callbacks, and LoopAgent
└── output/              # Auto-created at runtime for round_001.png... and conversation_log.txt
```

---

## 3. Setup & Execution Instructions

### Prerequisites

- **Python 3.11+** (tested on Python 3.12)
- **University Network or VPN**: The Lehmus AI OpenAI-compatible endpoint requires active access to the University network or campus VPN.
- Valid **`LEHMUS_API_KEY`**, **`LEHMUS_MODEL`**, and **`LEHMUS_API_BASE`** values in `.env`.

### Step 1: Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure `.env`

Copy `.env.example` to `.env` and fill in your Lehmus AI credentials, model ID, and base URL (never commit `.env`):

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
LEHMUS_API_KEY=your_actual_lehmus_api_key
LEHMUS_MODEL=openai/your_actual_model_id
LEHMUS_API_BASE=https://your_actual_api_base_url/v1
```

*(Note: If you enter a bare Lehmus deployment ID for `LEHMUS_MODEL` without `openai/`, the loader automatically adds the `openai/` prefix required by LiteLLM.)*

### Step 4: Run Unit & Smoke Tests

```bash
python test_canvas.py
# or, if pytest is installed:
pytest test_canvas.py
```

### Step 5: Run the Painter / Critic System

```bash
python main.py
```

During execution, all agent events (author headers, tool calls with JSON arguments, tool responses, text responses, and snapshot notifications) stream live to `stdout` and are continuously flushed to `output/conversation_log.txt`. Round images are saved sequentially as `output/round_001.png`, `output/round_002.png`, etc.

---

## 4. Design Decisions

### Why the Generator–Critic Pattern with ADK `LoopAgent` and `exit_loop`

Single-pass LLM vector/raster coordinate generation almost always suffers from spatial blind spots—such as overlapping shapes in the wrong painter's order, floating doors or trees detached from the ground line, clipped roofs, or forgotten prompt details. Separating generation (`painter_agent`) from visual verification (`critic_agent`) inside ADK's native `LoopAgent(name="painting_loop", sub_agents=[painter_agent, critic_agent], max_iterations=30)` solves this cleanly without custom imperative loops:

- **Dedicated roles & separation of concerns**: `painter_agent` only holds the 5 drawing tools and focuses on layered coordinate composition and targeted repairs. `critic_agent` only holds `exit_loop` (`output_key="critic_feedback"`), preventing it from hallucinating edits itself and forcing grounded visual inspection.
- **Dynamic convergence via `exit_loop`**: Using ADK's built-in `google.adk.tools.exit_loop` sets `escalate=True` on the event actions when quality criteria are met, terminating `LoopAgent` cleanly as soon as the illustration converges while `max_iterations=30` guarantees bounded execution.

### Why These 5 Multi-Pixel Drawing Tools for a 200x200 Canvas

At a `200x200` (`40,000`-pixel) resolution, pixel-by-pixel plotting tools would require tens of thousands of tool calls and overwhelm the context window. Instead, exposing 5 expressive, multi-pixel geometric primitives maps directly onto the visual vocabulary of landscapes and architecture:

1. **`fill_background(color)`**: Establishes the full-canvas sky base in a single O(1) tool call.
2. **`draw_rectangle(x1, y1, x2, y2, fill_color, outline_color="")`**: Builds orthogonal architectural structures—cottage walls, chimney shafts, doors, lit window panes, trim, and tree trunks.
3. **`draw_ellipse(x1, y1, x2, y2, fill_color, outline_color="")`**: Renders organic curved forms—the rolling green hill, warm yellow sun, multi-puff white clouds, and curling chimney smoke puffs.
4. **`draw_polygon(points, fill_color, outline_color="")`**: Essential for non-axis-aligned geometry—pitched Nordic roofs and layered triangular conifer/pine tiers.
5. **`draw_line(x1, y1, x2, y2, color, width=3)`**: Adds crisp linear details such as window crossbars/mullions, roof ridges, door frames, and accents.

All tools normalize bounding boxes, clamp coordinates to `[0, 199]` (and line widths to `[1, 30]`), accept standard CSS names (including hyphenated forms like `"dark-gray"`) or `#RRGGBB` hex strings, and catch `ValueError` / `TypeError` to return structured `{"status": "error", "message": "..."}` payloads so the LLM can self-correct without crashing the ADK runner.

### Multimodal Vision Injection (`before_model_callback`) & Snapshot Persistence (`after_agent_callback`)

- **Live visual grounding (`before_model_callback`)**: Attached to both `painter_agent` and `critic_agent`, `inject_canvas_before_model_callback(callback_context, llm_request)` encodes the live Pillow `Image` to in-memory PNG bytes via `canvas_manager.get_png_bytes()`, wraps it in `google.genai.types.Part.from_bytes(data=png_bytes, mime_type="image/png")`, and appends a user `types.Content` block (`"Here is the current 200x200 canvas image:"` + PNG part) to the ephemeral `LlmRequest`.
  - Because ADK constructs a fresh `LlmRequest` from session events on each model invocation (and our callback defensively strips any prior canvas prompt on that request), `LiteLlm` automatically translates the single freshest PNG into an OpenAI `image_url` (`data:image/png;base64,...`) content block without accumulating stale base64 images across tool calls or loop iterations.
  - Crucially, when `painter_agent` executes tool calls mid-turn, the follow-up model call within the same turn immediately receives the updated canvas reflecting those strokes.
- **Per-round snapshots (`after_agent_callback`)**: Attached exclusively to `painter_agent`, `save_round_after_agent_callback(callback_context)` triggers once `painter_agent` completes all tool calls for its turn—immediately saving `output/round_001.png`, `output/round_002.png`, etc., and recording `completed_rounds` and `latest_round_image` in ADK session state right before `critic_agent` evaluates the round.

---

## 5. Observations on Generated Images

The live execution (`output/conversation_log.txt`) converged in **2 rounds**, producing `output/round_001.png` and `output/round_002.png` before `critic_agent` invoked `exit_loop`.

### What Went Well

- **Coherent layered composition on Round 1**: In a single multi-tool turn (32 tool calls), `painter_agent` painted back-to-front layers accurately—establishing the `#87CEEB` sky, golden sun (`#FFD700`), two multi-ellipse fluffy white clouds, layered green hill, red Nordic cottage (`#B22222`) with white trim, yellow door, two lit windows (`#FFE066`) with 1px `#4A4A4A` crossbars, and two symmetrical three-tier `#006400` pine trees.
- **Grounded multimodal critique**: Inspecting `round_001.png` visually, `critic_agent` caught an occlusion bug that could only be seen in the rendered pixels: although `painter_agent` *had* called `draw_rectangle` for the chimney (`x=110..120, y=85..100`), the subsequent roof polygon (`[[75, 100], [105, 70], [135, 100]]`) completely covered the chimney shaft, leaving smoke puffs emerging straight out of the roof slope. The Critic also noted the narrow roof eaves and thin 5px tree trunks.
- **Layer-aware targeted refinement**: In Round 2, `painter_agent` widened the roof overhang (`x=70..140, y=65..100`), raised the chimney (`y=75..95`) so it visibly protrudes above the right roof slope, widened both pine trunks (`9px` wide), and—recognizing that repainting the red cottage wall overwrote interior details—explicitly redrew the yellow door, both lit windows, and all four window crossbar lines on top.

### What Went Wrong / Challenges Observed

- **Additive overpainting artifacts (ghost smoke puffs)**: Because the canvas persists across rounds and `painter_agent` drew the shifted Round 2 smoke ellipses (`x=112..128, y=45..75`) without first repainting a sky-blue patch over the Round 1 smoke ellipses (`x=115..135, y=55..85`), both sets of puffs remained visible in `round_002.png`, forming a wider double plume rising into the right cloud.
- **Elliptical hill corners**: Using `draw_ellipse(0, 130, 199, 199)` for the rolling green hill left small triangles of `#87CEEB` sky visible in the bottom-left and bottom-right corners (`y=170..199`), giving the hill a slightly island-like silhouette rather than extending solid green all the way into the lower corners.
- **Cloud–sun overlap**: The right cloud (`x=110..170, y=30..60`) partially overlaps the lower-left edge of the sun (`x=150..180, y=20..50`); while natural-looking (sun peeking behind a cloud), tighter coordinate spacing could separate them completely if desired.

### Iterative Progression Across Rounds

- **Round 1 (`output/round_001.png`)**: Complete recognizable scene with balanced symmetry, crisp window mullions, and three-tier conifers, but the dark-gray chimney was completely occluded behind the roof polygon, roof eaves were tight (`5px`), and tree trunks were narrow (`5px`).
- **Round 2 (`output/round_002.png`)**: Wider Nordic roof overhang (`10px` eaves), chimney shaft clearly visible above the right roof slope with denser rising white smoke, consistent white cottage outline trim, and sturdier `9px` pine tree trunks; `critic_agent` verified all prompt elements were present and called `exit_loop`.
