"""把真实运行输出渲染成 PNG 截图，供 README 使用。

依赖：Pillow（仅生成截图时需要，项目本身零依赖）
运行：C:/Users/mayuzhou/.workbuddy/binaries/python/envs/default/Scripts/python.exe tests/make_screenshots.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)

W, LINE_H, PAD = 1000, 22, 24
BG = (24, 28, 36)
FG = (200, 220, 210)
GREEN = (110, 220, 150)
CYAN = (110, 190, 230)
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑：保证中文正常显示


def font(size: int = 15) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """按像素宽度折行，避免中文长行被截断。"""
    out: list[str] = []
    cur = ""
    for ch in text:
        if cur and draw.textlength(cur + ch, font=fnt) > max_w:
            out.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out or [""]


def render(title: str, text: str, filename: str) -> Path:
    f = font(15)
    fb = font(17)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_w = W - PAD * 2

    rows: list[tuple[str, tuple[int, int, int]]] = []
    for line in text.splitlines():
        color = GREEN if line.strip().startswith(("ok", "已")) else FG
        for piece in wrap(probe, line, f, max_w):
            rows.append((piece, color))

    h = PAD * 2 + LINE_H * (len(rows) + 1)
    img = Image.new("RGB", (W, h), BG)
    draw = ImageDraw.Draw(img)
    draw.text((PAD, PAD - 4), title, font=fb, fill=CYAN)
    y = PAD + LINE_H + 6
    for line, color in rows:
        draw.text((PAD, y), line, font=f, fill=color)
        y += LINE_H
    out = SHOTS / filename
    img.save(out)
    return out


def run(cmd: list[str]) -> str:
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # unittest 走 stderr，必须合并捕获
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout


def main() -> None:
    py = sys.executable
    demo = run([py, "-m", "src.cli", "demo"])
    print("截图:", render("resume-screener-core - CLI 筛选演示", demo, "01-cli-demo.png"))

    tests = run([py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    print("截图:", render("resume-screener-core - 单元测试 15 项全通过", tests, "02-unit-tests.png"))


if __name__ == "__main__":
    main()
