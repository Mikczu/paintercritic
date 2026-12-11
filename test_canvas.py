"""Unit and smoke tests for CanvasManager, ADK drawing tools, callbacks, and LoopAgent."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
import unittest
from unittest.mock import patch

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types
from PIL import Image

from agents import (
    CANVAS_IMAGE_PROMPT,
    SUBJECT_PROMPT,
    create_agents,
    create_lehmus_model,
    inject_canvas_before_model_callback,
    resolve_lehmus_api_base,
    resolve_lehmus_model_id,
)
from canvas import (
    DRAWING_TOOLS,
    CanvasManager,
    canvas_manager,
    draw_ellipse,
    draw_line,
    draw_polygon,
    draw_rectangle,
    fill_background,
)
from main import ConversationLogger, log_event, validate_environment


class _ScriptedMockLlm(BaseLlm):
    """Deterministic ADK BaseLlm double for testing the full Painter/Critic LoopAgent."""

    model: str = "mock-lehmus-vlm"
    step: int = 0
    observed_image_counts: list[int] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False):
        _ = stream
        self.step += 1
        img_parts = [
            part
            for content in llm_request.contents
            for part in (content.parts or [])
            if part.inline_data is not None and part.inline_data.mime_type == "image/png"
        ]
        self.observed_image_counts.append(len(img_parts))

        if self.step == 1:
            # Round 1 Painter: calls multiple drawing tools
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="call_sky",
                                name="fill_background",
                                args={"color": "#87CEEB"},
                            )
                        ),
                        types.Part(
                            function_call=types.FunctionCall(
                                id="call_cottage",
                                name="draw_rectangle",
                                args={
                                    "x1": 70,
                                    "y1": 95,
                                    "x2": 130,
                                    "y2": 150,
                                    "fill_color": "#B22222",
                                    "outline_color": "#FFFFFF",
                                },
                            )
                        ),
                    ],
                )
            )
        elif self.step == 2:
            # Round 1 Painter summary
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Painted sky and red cottage body.")],
                )
            )
        elif self.step == 3:
            # Round 1 Critic feedback (does not exit yet)
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "1. What works well: Sky and cottage base.\n"
                                "2. Visual issues to fix: Missing roof, hill, sun, trees.\n"
                                "3. Actionable next steps: Add dark-gray roof and green hill."
                            )
                        )
                    ],
                )
            )
        elif self.step == 4:
            # Round 2 Painter applies Critic feedback
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="call_roof",
                                name="draw_polygon",
                                args={
                                    "points": [[62, 95], [100, 62], [138, 95]],
                                    "fill_color": "#3A3F44",
                                    "outline_color": "",
                                },
                            )
                        )
                    ],
                )
            )
        elif self.step == 5:
            # Round 2 Painter summary
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Added pitched dark-gray roof.")],
                )
            )
        else:
            # Round 2 Critic approves and triggers exit_loop
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(text="All elements look balanced and complete."),
                        types.Part(
                            function_call=types.FunctionCall(
                                id="call_exit",
                                name="exit_loop",
                                args={},
                            )
                        ),
                    ],
                )
            )


class TestCanvasManager(unittest.TestCase):
    """Tests for CanvasManager core functionality and persistence."""

    def setUp(self) -> None:
        self.cm = CanvasManager()

    def test_initial_state_is_white_200x200(self) -> None:
        img = self.cm.image
        self.assertEqual(img.size, (200, 200))
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(self.cm.round_counter, 0)
        self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(img.getpixel((199, 199)), (255, 255, 255))

    def test_get_png_bytes_returns_valid_png(self) -> None:
        self.cm.fill_background("#87CEEB")
        png_bytes = self.cm.get_png_bytes()
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        decoded = Image.open(io.BytesIO(png_bytes))
        self.assertEqual(decoded.size, (200, 200))
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.getpixel((100, 100)), (135, 206, 235))

    def test_save_round_image_creates_directory_and_increments_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            nested_out = os.path.join(tmp_dir, "output")
            self.cm.fill_background("#FF0000")

            path1 = self.cm.save_round_image(nested_out)
            self.assertEqual(self.cm.round_counter, 1)
            self.assertTrue(path1.endswith("round_001.png"))
            self.assertTrue(os.path.isfile(path1))

            with Image.open(path1) as saved_img:
                self.assertEqual(saved_img.size, (200, 200))
                self.assertEqual(saved_img.getpixel((50, 50)), (255, 0, 0))

            path2 = self.cm.save_round_image(nested_out)
            self.assertEqual(self.cm.round_counter, 2)
            self.assertTrue(path2.endswith("round_002.png"))
            self.assertTrue(os.path.isfile(path2))

    def test_reset_restores_blank_white_and_zero_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.cm.fill_background("#000000")
            self.cm.save_round_image(tmp_dir)
            self.assertEqual(self.cm.round_counter, 1)
            self.assertEqual(self.cm.image.getpixel((10, 10)), (0, 0, 0))

            self.cm.reset()
            self.assertEqual(self.cm.round_counter, 0)
            self.assertEqual(self.cm.image.getpixel((10, 10)), (255, 255, 255))


class TestDrawingTools(unittest.TestCase):
    """Tests for the 5 ADK module-level drawing tools, clamping, and error handling."""

    def setUp(self) -> None:
        canvas_manager.reset()

    def tearDown(self) -> None:
        canvas_manager.reset()

    def test_fill_background_valid_and_invalid_colors(self) -> None:
        res = fill_background("#112233")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(canvas_manager.image.getpixel((0, 0)), (0x11, 0x22, 0x33))

        res_css = fill_background("dark-green")
        self.assertEqual(res_css["status"], "ok")

        err = fill_background("not_a_valid_color_xyz")
        self.assertEqual(err["status"], "error")
        self.assertIn("message", err)

        err_empty = fill_background("")
        self.assertEqual(err_empty["status"], "error")

    def test_draw_rectangle_normalizes_and_clamps(self) -> None:
        res = draw_rectangle(250, 180, 150, -20, fill_color="#FF0000", outline_color="#000000")
        self.assertEqual(res["status"], "ok")

        img = canvas_manager.image
        self.assertEqual(img.getpixel((199, 0)), (0, 0, 0))
        self.assertEqual(img.getpixel((170, 50)), (255, 0, 0))
        self.assertEqual(img.getpixel((100, 50)), (255, 255, 255))

    def test_draw_rectangle_error_handling(self) -> None:
        err_color = draw_rectangle(10, 10, 50, 50, fill_color="#GGGGGG")
        self.assertEqual(err_color["status"], "error")

        err_coord = draw_rectangle("bad", 10, 50, 50, fill_color="red")  # type: ignore[arg-type]
        self.assertEqual(err_coord["status"], "error")

        err_bool = draw_rectangle(True, 10, 50, 50, fill_color="red")  # type: ignore[arg-type]
        self.assertEqual(err_bool["status"], "error")

        err_both_empty = draw_rectangle(10, 10, 50, 50, fill_color="", outline_color="")
        self.assertEqual(err_both_empty["status"], "error")

    def test_draw_ellipse_normalizes_and_clamps(self) -> None:
        res = draw_ellipse(120, 120, 80, 80, fill_color="#00FF00", outline_color="black")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(canvas_manager.image.getpixel((100, 100)), (0, 255, 0))

        res_oob = draw_ellipse(-50, -50, 30, 30, fill_color="yellow")
        self.assertEqual(res_oob["status"], "ok")

        err = draw_ellipse(10, 10, 40, 40, fill_color="bogus_color")
        self.assertEqual(err["status"], "error")

    def test_draw_polygon_valid_clamped_and_errors(self) -> None:
        res = draw_polygon(
            points=[[50, 100], [100, -25], [150, 100]],
            fill_color="#0000FF",
            outline_color="#000000",
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(canvas_manager.image.getpixel((100, 60)), (0, 0, 255))

        err_few = draw_polygon(points=[[10, 10], [50, 50]], fill_color="red")
        self.assertEqual(err_few["status"], "error")

        err_malformed = draw_polygon(
            points=[[10, 10], [50], [80, 80]],  # type: ignore[list-item]
            fill_color="red",
        )
        self.assertEqual(err_malformed["status"], "error")

        err_color = draw_polygon(
            points=[[10, 10], [50, 10], [30, 50]],
            fill_color="not_a_color",
        )
        self.assertEqual(err_color["status"], "error")

    def test_draw_line_clamps_coords_and_width(self) -> None:
        res = draw_line(-10, 100, 250, 100, color="#FF00FF", width=100)
        self.assertEqual(res["status"], "ok")
        self.assertIn("width=30", res["action"])
        self.assertEqual(canvas_manager.image.getpixel((100, 100)), (255, 0, 255))

        res_thin = draw_line(0, 50, 199, 50, color="black", width=-5)
        self.assertEqual(res_thin["status"], "ok")
        self.assertIn("width=1", res_thin["action"])

        err = draw_line(0, 0, 50, 50, color="invalid_color_999")
        self.assertEqual(err["status"], "error")

    def test_adk_function_tool_schemas_generate_cleanly(self) -> None:
        self.assertEqual(len(DRAWING_TOOLS), 5)
        for fn in DRAWING_TOOLS:
            tool = FunctionTool(fn)
            decl = tool._get_declaration()
            self.assertIsNotNone(decl)
            self.assertEqual(decl.name, fn.__name__)


class TestAgentsAndLoopIntegration(unittest.TestCase):
    """Tests for vision callback deduplication, env validation, and ADK LoopAgent flow."""

    def setUp(self) -> None:
        canvas_manager.reset()

    def tearDown(self) -> None:
        canvas_manager.reset()

    def test_before_model_callback_injects_png_without_duplicates(self) -> None:
        req = LlmRequest(
            model="openai/test-vision-model",
            contents=[types.Content(role="user", parts=[types.Part.from_text(text="Start")])],
        )
        # Calling twice on the same LlmRequest should still leave exactly 1 canvas image
        inject_canvas_before_model_callback(None, req)  # type: ignore[arg-type]
        fill_background("#87CEEB")
        inject_canvas_before_model_callback(None, req)  # type: ignore[arg-type]

        injected = [
            c
            for c in req.contents
            if any(p.text == CANVAS_IMAGE_PROMPT for p in (c.parts or []))
        ]
        self.assertEqual(len(injected), 1)
        png_parts = [p for p in (injected[0].parts or []) if p.inline_data is not None]
        self.assertEqual(len(png_parts), 1)
        self.assertEqual(png_parts[0].inline_data.mime_type, "image/png")

        # Verify the injected bytes reflect the updated sky-blue background
        decoded = Image.open(io.BytesIO(png_parts[0].inline_data.data))
        self.assertEqual(decoded.getpixel((10, 10)), (135, 206, 235))

    def test_validate_environment_raises_when_missing_or_placeholder(self) -> None:
        with patch("main.load_dotenv"), patch("agents.load_dotenv"):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    validate_environment()

            with patch.dict(
                os.environ,
                {
                    "LEHMUS_API_KEY": "your_api_key_here",
                    "LEHMUS_MODEL": "openai/your_model_id_here",
                    "LEHMUS_API_BASE": "https://your_api_base_url_here/v1",
                },
                clear=True,
            ):
                with self.assertRaises(RuntimeError):
                    validate_environment()

            with patch.dict(
                os.environ,
                {
                    "LEHMUS_API_KEY": "valid_test_token",
                    "LEHMUS_MODEL": "openai/test_model_id",
                    "LEHMUS_API_BASE": "https://api.example.test/v1",
                },
                clear=True,
            ):
                self.assertEqual(
                    validate_environment(),
                    ("valid_test_token", "openai/test_model_id", "https://api.example.test/v1"),
                )

    def test_lehmus_model_and_api_base_env_configuration(self) -> None:
        with patch("agents.load_dotenv"):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    resolve_lehmus_model_id()
                with self.assertRaises(RuntimeError):
                    resolve_lehmus_api_base()

            with patch.dict(
                os.environ,
                {
                    "LEHMUS_API_KEY": "k1",
                    "LEHMUS_MODEL": "custom_model_xyz",
                    "LEHMUS_API_BASE": "https://custom.example.test/v1",
                },
                clear=True,
            ):
                llm = create_lehmus_model()
                self.assertEqual(llm.model, "openai/custom_model_xyz")
                self.assertEqual(llm._additional_args["api_base"], "https://custom.example.test/v1")

    def test_end_to_end_adk_loop_agent_saves_rounds_and_logs(self) -> None:
        async def _exercise_loop() -> None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                mock_llm = _ScriptedMockLlm(observed_image_counts=[])
                _, _, loop_agent = create_agents(llm_model=mock_llm, output_dir=tmp_dir)
                log_buffer = io.StringIO()
                logger = ConversationLogger(log_buffer)

                current_round = 0
                with patch("builtins.print"):
                    async with InMemoryRunner(agent=loop_agent, app_name="test_loop") as runner:
                        session = await runner.session_service.create_session(
                            app_name="test_loop",
                            user_id="tester",
                        )
                        async for event in runner.run_async(
                            user_id="tester",
                            session_id=session.id,
                            new_message=types.Content(
                                role="user",
                                parts=[types.Part.from_text(text=SUBJECT_PROMPT)],
                            ),
                        ):
                            current_round = log_event(event, logger, current_round)

                # Two Painter turns completed before Critic called exit_loop
                self.assertEqual(canvas_manager.round_counter, 2)
                self.assertTrue(os.path.isfile(os.path.join(tmp_dir, "round_001.png")))
                self.assertTrue(os.path.isfile(os.path.join(tmp_dir, "round_002.png")))

                # Every single model call saw exactly 1 fresh PNG canvas image
                self.assertEqual(mock_llm.observed_image_counts, [1, 1, 1, 1, 1, 1])

                log_text = log_buffer.getvalue()
                self.assertIn("fill_background", log_text)
                self.assertIn("draw_polygon", log_text)
                self.assertIn("exit_loop", log_text)
                self.assertIn("round_001.png", log_text)
                self.assertIn("round_002.png", log_text)

        asyncio.run(_exercise_loop())


if __name__ == "__main__":
    unittest.main()
