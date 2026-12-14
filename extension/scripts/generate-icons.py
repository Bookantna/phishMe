from __future__ import annotations

import argparse
import binascii
import struct
import zlib
from pathlib import Path

SIZES = (16, 32, 48, 128)
COBALT_DEEP = (17, 68, 148)
TEAL_BRIGHT = (15, 157, 118)
HIGHLIGHT = (140, 235, 206)
WHITE = (255, 255, 255, 255)
TRANSPARENT = (0, 0, 0, 0)


def png_chunk(kind: bytes, data: bytes) -> bytes:
    payload = kind + data
    return struct.pack(">I", len(data)) + payload + struct.pack(">I", binascii.crc32(payload) & 0xFFFFFFFF)


def _lerp_rgb(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    clamped = max(0.0, min(1.0, t))
    return (
        round(left[0] + (right[0] - left[0]) * clamped),
        round(left[1] + (right[1] - left[1]) * clamped),
        round(left[2] + (right[2] - left[2]) * clamped),
        255,
    )


def make_icon(size: int) -> bytes:
    pixels = []
    center = (size - 1) / 2.0
    for y in range(size):
        row = bytearray([0])
        ny = y / max(size - 1, 1)
        for x in range(size):
            nx_signed = (x - center) / max(center, 1.0)
            nx = abs(nx_signed)
            in_top_arch = 0.05 <= ny <= 0.66 and nx <= 0.80
            in_bottom_taper = ny > 0.66 and ny <= 0.96 and nx <= 0.80 * (1.0 - (ny - 0.66) / 0.32)
            shield = in_top_arch or in_bottom_taper

            if not shield:
                row.extend(TRANSPARENT)
                continue

            # Diagonal ocean-cobalt to emerald-teal gradient across the shield
            grad_t = 0.55 * (x / max(size - 1, 1)) + 0.45 * ny
            color = _lerp_rgb(COBALT_DEEP, TEAL_BRIGHT, grad_t)

            # Subtle inner top-edge refraction highlight
            if 0.05 <= ny <= 0.11 and nx <= 0.72:
                color = _lerp_rgb((color[0], color[1], color[2]), HIGHLIGHT, 0.35)

            # Crisp geometric white "P" monogram centered on the shield
            fx = x / size
            fy = y / size
            stem = 0.32 <= fx <= 0.44 and 0.22 <= fy <= 0.74
            top = 0.32 <= fx <= 0.66 and 0.22 <= fy <= 0.33
            middle = 0.32 <= fx <= 0.64 and 0.45 <= fy <= 0.56
            right = 0.55 <= fx <= 0.68 and 0.27 <= fy <= 0.51
            if stem or top or middle or right:
                color = WHITE
            row.extend(color)
        pixels.append(bytes(row))

    raw = b"".join(pixels)
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return signature + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(raw, 9)) + png_chunk(b"IEND", b"")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic phishMe PNG icons")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for size in SIZES:
        (args.output / f"icon{size}.png").write_bytes(make_icon(size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
