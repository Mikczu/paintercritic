"""200x200 Pillow canvas manager and ADK drawing tool functions."""

from __future__ import annotations

import io
import math
import os
from typing import Any

from PIL import Image, ImageColor, ImageDraw

CANVAS_WIDTH = 200
CANVAS_HEIGHT = 200
MAX_COORD = 199


def _coerce_int(value: Any, name: str) -> int:
    """Convert a numeric coordinate/dimension to int, rejecting booleans and NaNs."""
    if isinstance(value, bool):
        raise TypeError(f"Parameter '{name}' must be an integer, got boolean.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Parameter '{name}' must be finite, got {value!r}.")
        return int(round(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"Parameter '{name}' cannot be an empty string.")
        num = float(stripped)
        if not math.isfinite(num):
            raise ValueError(f"Parameter '{name}' must be finite, got {value!r}.")
        return int(round(num))
    raise TypeError(
        f"Parameter '{name}' must be an integer, got {type(value).__name__}."
    )


def _clamp_coord(value: int, limit: int = MAX_COORD) -> int:
    """Clamp an integer pixel coordinate to [0, limit]."""
    return max(0, min(limit, value))


def _parse_color(color: Any, *, allow_empty: bool = False) -> tuple[int, int, int] | None:
    """Validate and convert a hex or CSS color string to an (R, G, B) tuple."""
    if color is None:
        if allow_empty:
            return None
        raise ValueError("Color cannot be None.")
    if not isinstance(color, str):
        raise TypeError(f"Color must be a string, got {type(color).__name__}.")

    cleaned = color.strip()
    if not cleaned or cleaned.lower() in {"none", "transparent"}:
        if allow_empty:
            return None
        raise ValueError("Color cannot be empty or transparent for this parameter.")

    try:
        rgb = ImageColor.getrgb(cleaned)
    except ValueError:
        # Normalize hyphenated/spaced CSS color names such as "dark-gray" or "dark green".
        if not cleaned.startswith("#") and not cleaned.lower().startswith(("rgb", "hsl", "hsv")):
            compact = cleaned.replace("-", "").replace("_", "").replace(" ", "")
            try:
                rgb = ImageColor.getrgb(compact)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid color '{color}'. Use a hex string like '#FF0000' or standard CSS name like 'red'."
                ) from exc
        else:
            raise ValueError(
                f"Invalid color '{color}'. Use a hex string like '#FF0000' or standard CSS name like 'red'."
            )

    return (rgb[0], rgb[1], rgb[2])


class CanvasManager:
    """Manages a 200x200 RGB Pillow canvas and round snapshot persistence."""

    def __init__(self, width: int = CANVAS_WIDTH, height: int = CANVAS_HEIGHT) -> None:
        self.width = width
        self.height = height
        self.round_counter: int = 0
        self._image: Image.Image = Image.new("RGB", (self.width, self.height), "#FFFFFF")
        self._draw: ImageDraw.ImageDraw = ImageDraw.Draw(self._image)

    @property
    def image(self) -> Image.Image:
        """Return a copy of the current Pillow Image for inspection."""
        return self._image.copy()

    def reset(self) -> None:
        """Reset the canvas to blank white (#FFFFFF) and round_counter to 0."""
        self.round_counter = 0
        self._image = Image.new("RGB", (self.width, self.height), "#FFFFFF")
        self._draw = ImageDraw.Draw(self._image)

    def get_png_bytes(self) -> bytes:
        """Return the current 200x200 canvas encoded as PNG bytes in memory."""
        buffer = io.BytesIO()
        self._image.save(buffer, format="PNG")
        return buffer.getvalue()

    def save_round_image(self, output_dir: str = "output") -> str:
        """Increment round_counter, ensure output_dir exists, and save round_NNN.png."""
        self.round_counter += 1
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, f"round_{self.round_counter:03d}.png")
        self._image.save(filepath, format="PNG")
        return filepath

    def fill_background(self, color: str) -> dict[str, str]:
        """Fill the entire canvas with a solid color."""
        try:
            rgb = _parse_color(color, allow_empty=False)
            self._draw.rectangle([(0, 0), (self.width - 1, self.height - 1)], fill=rgb)
            return {
                "status": "ok",
                "action": f"Filled 200x200 background with {color}",
            }
        except (ValueError, TypeError) as exc:
            return {"status": "error", "message": str(exc)}

    def draw_rectangle(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        fill_color: str,
        outline_color: str = "",
    ) -> dict[str, str]:
        """Draw a normalized, clamped rectangle on the canvas."""
        try:
            cx1 = _clamp_coord(_coerce_int(x1, "x1"), self.width - 1)
            cy1 = _clamp_coord(_coerce_int(y1, "y1"), self.height - 1)
            cx2 = _clamp_coord(_coerce_int(x2, "x2"), self.width - 1)
            cy2 = _clamp_coord(_coerce_int(y2, "y2"), self.height - 1)

            left, right = min(cx1, cx2), max(cx1, cx2)
            top, bottom = min(cy1, cy2), max(cy1, cy2)

            fill_rgb = _parse_color(fill_color, allow_empty=True)
            outline_rgb = _parse_color(outline_color, allow_empty=True)
            if fill_rgb is None and outline_rgb is None:
                raise ValueError(
                    "At least one of fill_color or outline_color must be a valid non-empty color."
                )

            self._draw.rectangle(
                [(left, top), (right, bottom)],
                fill=fill_rgb,
                outline=outline_rgb,
            )
            return {
                "status": "ok",
                "action": (
                    f"Drew rectangle from ({left}, {top}) to ({right}, {bottom}) "
                    f"with fill='{fill_color}', outline='{outline_color}'"
                ),
            }
        except (ValueError, TypeError) as exc:
            return {"status": "error", "message": str(exc)}

    def draw_ellipse(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        fill_color: str,
        outline_color: str = "",
    ) -> dict[str, str]:
        """Draw a normalized, clamped ellipse inside the bounding box."""
        try:
            cx1 = _clamp_coord(_coerce_int(x1, "x1"), self.width - 1)
            cy1 = _clamp_coord(_coerce_int(y1, "y1"), self.height - 1)
            cx2 = _clamp_coord(_coerce_int(x2, "x2"), self.width - 1)
            cy2 = _clamp_coord(_coerce_int(y2, "y2"), self.height - 1)

            left, right = min(cx1, cx2), max(cx1, cx2)
            top, bottom = min(cy1, cy2), max(cy1, cy2)

            fill_rgb = _parse_color(fill_color, allow_empty=True)
            outline_rgb = _parse_color(outline_color, allow_empty=True)
            if fill_rgb is None and outline_rgb is None:
                raise ValueError(
                    "At least one of fill_color or outline_color must be a valid non-empty color."
                )

            self._draw.ellipse(
                [(left, top), (right, bottom)],
                fill=fill_rgb,
                outline=outline_rgb,
            )
            return {
                "status": "ok",
                "action": (
                    f"Drew ellipse inside ({left}, {top}) to ({right}, {bottom}) "
                    f"with fill='{fill_color}', outline='{outline_color}'"
                ),
            }
        except (ValueError, TypeError) as exc:
            return {"status": "error", "message": str(exc)}

    def draw_polygon(
        self,
        points: list[list[int]],
        fill_color: str,
        outline_color: str = "",
    ) -> dict[str, str]:
        """Draw a clamped polygon from at least 3 [x, y] coordinate pairs."""
        try:
            if isinstance(points, (str, bytes)) or not hasattr(points, "__len__"):
                raise TypeError("Parameter 'points' must be a list of [x, y] coordinate pairs.")
            if len(points) < 3:
                raise ValueError(
                    f"Polygon requires at least 3 [x, y] points, got {len(points)}."
                )

            clamped_points: list[tuple[int, int]] = []
            for idx, pt in enumerate(points):
                if isinstance(pt, (str, bytes)) or not hasattr(pt, "__len__") or len(pt) != 2:
                    raise ValueError(
                        f"Point at index {idx} must be a 2-element [x, y] pair, got {pt!r}."
                    )
                px = _clamp_coord(_coerce_int(pt[0], f"points[{idx}][0]"), self.width - 1)
                py = _clamp_coord(_coerce_int(pt[1], f"points[{idx}][1]"), self.height - 1)
                clamped_points.append((px, py))

            fill_rgb = _parse_color(fill_color, allow_empty=True)
            outline_rgb = _parse_color(outline_color, allow_empty=True)
            if fill_rgb is None and outline_rgb is None:
                raise ValueError(
                    "At least one of fill_color or outline_color must be a valid non-empty color."
                )

            self._draw.polygon(clamped_points, fill=fill_rgb, outline=outline_rgb)
            return {
                "status": "ok",
                "action": (
                    f"Drew polygon with {len(clamped_points)} vertices {clamped_points} "
                    f"with fill='{fill_color}', outline='{outline_color}'"
                ),
            }
        except (ValueError, TypeError) as exc:
            return {"status": "error", "message": str(exc)}

    def draw_line(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: str,
        width: int = 3,
    ) -> dict[str, str]:
        """Draw a line between two clamped points with width clamped to [1, 30]."""
        try:
            cx1 = _clamp_coord(_coerce_int(x1, "x1"), self.width - 1)
            cy1 = _clamp_coord(_coerce_int(y1, "y1"), self.height - 1)
            cx2 = _clamp_coord(_coerce_int(x2, "x2"), self.width - 1)
            cy2 = _clamp_coord(_coerce_int(y2, "y2"), self.height - 1)
            clamped_width = max(1, min(30, _coerce_int(width, "width")))

            rgb = _parse_color(color, allow_empty=False)
            self._draw.line([(cx1, cy1), (cx2, cy2)], fill=rgb, width=clamped_width)
            return {
                "status": "ok",
                "action": (
                    f"Drew line from ({cx1}, {cy1}) to ({cx2}, {cy2}) "
                    f"with color='{color}', width={clamped_width}"
                ),
            }
        except (ValueError, TypeError) as exc:
            return {"status": "error", "message": str(exc)}


# Shared singleton canvas used by the ADK tools and vision/snapshot callbacks.
canvas_manager = CanvasManager()


def fill_background(color: str) -> dict:
    """Fill the entire 200x200 canvas with a solid background color.

    Args:
        color: Background color as a hex string (e.g. "#87CEEB") or standard CSS
            color name (e.g. "skyblue", "white").

    Returns:
        A status dictionary with {"status": "ok", "action": "..."} on success,
        or {"status": "error", "message": "..."} if the color is invalid.
    """
    return canvas_manager.fill_background(color=color)


def draw_rectangle(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    fill_color: str,
    outline_color: str = "",
) -> dict:
    """Draw a filled and/or outlined rectangle on the 200x200 canvas.

    Coordinates use (0, 0) as top-left and (199, 199) as bottom-right. They are
    automatically normalized (left <= right, top <= bottom) and clamped to [0, 199].

    Args:
        x1: First corner horizontal coordinate (0 to 199).
        y1: First corner vertical coordinate (0 to 199).
        x2: Opposite corner horizontal coordinate (0 to 199).
        y2: Opposite corner vertical coordinate (0 to 199).
        fill_color: Interior fill color as hex (e.g. "#B22222") or CSS name (e.g. "firebrick").
        outline_color: Optional border color as hex or CSS name. Pass "" for no outline.

    Returns:
        A status dictionary with {"status": "ok", "action": "..."} on success,
        or {"status": "error", "message": "..."} on invalid input.
    """
    return canvas_manager.draw_rectangle(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        fill_color=fill_color,
        outline_color=outline_color,
    )


def draw_ellipse(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    fill_color: str,
    outline_color: str = "",
) -> dict:
    """Draw an ellipse or circle inside the bounding box (x1, y1) to (x2, y2).

    Useful for suns, hills, clouds, smoke puffs, and rounded foliage. Coordinates
    are automatically normalized and clamped to [0, 199].

    Args:
        x1: Bounding box left/first X coordinate (0 to 199).
        y1: Bounding box top/first Y coordinate (0 to 199).
        x2: Bounding box right/second X coordinate (0 to 199).
        y2: Bounding box bottom/second Y coordinate (0 to 199).
        fill_color: Fill color as hex (e.g. "#FFD700") or CSS name (e.g. "gold").
        outline_color: Optional outline color as hex or CSS name. Pass "" for no outline.

    Returns:
        A status dictionary with {"status": "ok", "action": "..."} on success,
        or {"status": "error", "message": "..."} on invalid input.
    """
    return canvas_manager.draw_ellipse(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        fill_color=fill_color,
        outline_color=outline_color,
    )


def draw_polygon(
    points: list[list[int]],
    fill_color: str,
    outline_color: str = "",
) -> dict:
    """Draw a polygon from a list of at least 3 [x, y] coordinate pairs.

    Ideal for pitched roofs, triangular pine tree tiers, mountains, and custom shapes.
    All coordinates are automatically clamped to [0, 199].

    Args:
        points: List of [x, y] integer pairs (at least 3 vertices), e.g.
            [[60, 90], [100, 55], [140, 90]].
        fill_color: Fill color as hex (e.g. "#2F4F4F") or CSS name (e.g. "darkgray").
        outline_color: Optional outline color as hex or CSS name. Pass "" for no outline.

    Returns:
        A status dictionary with {"status": "ok", "action": "..."} on success,
        or {"status": "error", "message": "..."} on invalid input.
    """
    return canvas_manager.draw_polygon(
        points=points,
        fill_color=fill_color,
        outline_color=outline_color,
    )


def draw_line(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    width: int = 3,
) -> dict:
    """Draw a straight line segment between (x1, y1) and (x2, y2).

    Useful for window frames/crossbars, tree trunks, door details, and accents.
    Coordinates are clamped to [0, 199] and line width is clamped to [1, 30].

    Args:
        x1: Start X coordinate (0 to 199).
        y1: Start Y coordinate (0 to 199).
        x2: End X coordinate (0 to 199).
        y2: End Y coordinate (0 to 199).
        color: Line color as hex (e.g. "#FFFFFF") or CSS name (e.g. "white").
        width: Stroke thickness in pixels (1 to 30, defaults to 3).

    Returns:
        A status dictionary with {"status": "ok", "action": "..."} on success,
        or {"status": "error", "message": "..."} on invalid input.
    """
    return canvas_manager.draw_line(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        color=color,
        width=width,
    )


DRAWING_TOOLS = [
    fill_background,
    draw_rectangle,
    draw_ellipse,
    draw_polygon,
    draw_line,
]
