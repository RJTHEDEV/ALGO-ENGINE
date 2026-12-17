"""Zero-dependency in-memory dark-mode PNG Equity & Drawdown chart renderer (NumPy + stdlib zlib)."""

from __future__ import annotations

import struct
import zlib

import numpy as np

# Compact 5x7 pixel bitmap font for zero-dependency PNG chart labels
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    ".": (0, 0, 0, 0, 0, 0b00110, 0b00110),
    ",": (0, 0, 0, 0, 0, 0b00110, 0b00100),
    ":": (0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0),
    "-": (0, 0, 0, 0b11111, 0, 0, 0),
    "+": (0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0),
    "/": (0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000),
    "$": (0b00100, 0b01111, 0b10100, 0b01110, 0b00101, 0b11110, 0b00100),
    "%": (0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011),
    "(": (0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010),
    ")": (0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000),
}


def _draw_text(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    *,
    scale: int = 2,
) -> None:
    """Stamp crisp 5x7 bitmap text onto an RGB uint8 NumPy canvas."""
    h, w, _ = canvas.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            if bits == 0:
                continue
            for col_idx in range(5):
                if bits & (1 << (4 - col_idx)):
                    y0 = y + row_idx * scale
                    x0 = cx + col_idx * scale
                    y1 = min(h, y0 + scale)
                    x1 = min(w, x0 + scale)
                    if y0 < h and x0 < w and y1 > 0 and x1 > 0:
                        canvas[max(0, y0) : y1, max(0, x0) : x1] = color
        cx += 6 * scale


def _draw_segment(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
) -> None:
    """Draw a thick line segment onto an RGB uint8 NumPy canvas."""
    h, w, _ = canvas.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, steps + 1).astype(int)
    ys = np.linspace(y0, y1, steps + 1).astype(int)
    r = max(0, thickness // 2)
    for px, py in zip(xs, ys):
        ymin = max(0, py - r)
        ymax = min(h, py + r + 1)
        xmin = max(0, px - r)
        xmax = min(w, px + r + 1)
        if ymin < ymax and xmin < xmax:
            canvas[ymin:ymax, xmin:xmax] = color


def _encode_rgb_png(canvas: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB NumPy array into valid PNG bytes using stdlib ``zlib``."""
    h, w, _ = canvas.shape
    filter_col = np.zeros((h, 1), dtype=np.uint8)
    raw_rows = np.hstack([filter_col, canvas.reshape(h, w * 3)]).tobytes()

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def render_equity_chart_png(equities: list[float], *, title: str = "ALGO-ENGINE 24H EQUITY") -> bytes:
    """Render an institutional dark-mode Equity + Drawdown PNG chart purely in memory."""
    w, h = 680, 360
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (11, 18, 32)

    canvas[0:2, :] = (30, 41, 59)
    canvas[-2:, :] = (30, 41, 59)
    canvas[:, 0:2] = (30, 41, 59)
    canvas[:, -2:] = (30, 41, 59)

    series = [float(x) for x in equities if float(x) > 0]
    if not series:
        _draw_text(canvas, 24, 20, title, (34, 211, 238), scale=2)
        _draw_text(canvas, 180, 170, "WAITING FOR HEARTBEAT DATA...", (148, 163, 184), scale=2)
        return _encode_rgb_png(canvas)

    if len(series) == 1:
        series = [series[0], series[0]]

    arr = np.array(series, dtype=float)
    cur_eq = float(arr[-1])
    start_eq = float(arr[0])
    chg_pct = ((cur_eq - start_eq) / start_eq * 100.0) if start_eq > 0 else 0.0
    peaks = np.maximum.accumulate(arr)
    dd_pct = np.where(peaks > 0, (peaks - arr) / peaks * 100.0, 0.0)
    max_dd = float(np.max(dd_pct))
    peak_eq = float(np.max(arr))

    _draw_text(canvas, 20, 16, title, (34, 211, 238), scale=2)
    chg_color = (34, 197, 94) if chg_pct >= 0 else (239, 68, 68)
    _draw_text(canvas, 20, 40, f"NOW ${cur_eq:.2f} ({chg_pct:+.2f}%)", chg_color, scale=2)
    _draw_text(canvas, 330, 40, f"PEAK ${peak_eq:.2f}  MAXDD -{max_dd:.2f}%", (203, 213, 225), scale=2)

    px0, px1 = 86, 656
    py0, py1 = 70, 236
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = int(py0 + frac * (py1 - py0))
        canvas[gy : gy + 1, px0:px1] = (25, 36, 54)

    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    span = max(vmax - vmin, max(vmax * 0.004, 0.02))
    lo = vmin - span * 0.12
    hi = vmax + span * 0.12

    _draw_text(canvas, 12, py0 - 4, f"${hi:.2f}", (148, 163, 184), scale=1)
    _draw_text(canvas, 12, (py0 + py1) // 2 - 3, f"${(lo + hi) / 2:.2f}", (148, 163, 184), scale=1)
    _draw_text(canvas, 12, py1 - 6, f"${lo:.2f}", (148, 163, 184), scale=1)

    xs = np.linspace(px0, px1 - 1, len(arr)).astype(int)
    ys = np.clip((py1 - (arr - lo) / max(hi - lo, 1e-9) * (py1 - py0)).astype(int), py0, py1)

    for i in range(len(xs) - 1):
        x_a, x_b = xs[i], xs[i + 1]
        if x_b <= x_a:
            continue
        seg_ys = np.linspace(ys[i], ys[i + 1], x_b - x_a + 1).astype(int)
        for col_x, top_y in zip(range(x_a, x_b + 1), seg_ys):
            if top_y < py1:
                canvas[top_y:py1, col_x] = (16, 52, 74)

    line_col = (34, 211, 238) if chg_pct >= 0 else (248, 113, 113)
    for i in range(len(xs) - 1):
        _draw_segment(canvas, int(xs[i]), int(ys[i]), int(xs[i + 1]), int(ys[i + 1]), line_col, thickness=2)

    dy0, dy1 = 262, 326
    canvas[dy0 : dy0 + 1, px0:px1] = (30, 41, 59)
    canvas[dy1 : dy1 + 1, px0:px1] = (30, 41, 59)
    _draw_text(canvas, 12, dy0, "DD 0%", (148, 163, 184), scale=1)
    dd_cap = max(max_dd * 1.15, 1.0)
    _draw_text(canvas, 12, dy1 - 6, f"-{dd_cap:.1f}%", (239, 68, 68), scale=1)

    dys = np.clip((dy0 + (dd_pct / dd_cap) * (dy1 - dy0)).astype(int), dy0, dy1)
    for i in range(len(xs) - 1):
        x_a, x_b = xs[i], xs[i + 1]
        if x_b > x_a:
            seg_dys = np.linspace(dys[i], dys[i + 1], x_b - x_a + 1).astype(int)
            for col_x, bot_y in zip(range(x_a, x_b + 1), seg_dys):
                if bot_y > dy0:
                    canvas[dy0:bot_y, col_x] = (75, 24, 34)
        _draw_segment(canvas, int(xs[i]), int(dys[i]), int(xs[i + 1]), int(dys[i + 1]), (239, 68, 68), thickness=1)

    _draw_text(canvas, px0, 338, "-24H", (100, 116, 139), scale=1)
    _draw_text(canvas, (px0 + px1) // 2 - 12, 338, "-12H", (100, 116, 139), scale=1)
    _draw_text(canvas, px1 - 22, 338, "NOW", (148, 163, 184), scale=1)
    return _encode_rgb_png(canvas)
