#!/usr/bin/env python3
"""사다리타기 PWA 앱 아이콘 생성 (다크 네이비 + 인디고/시안/바이올렛 그라데이션 사다리)."""
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

S = 2048  # 작업 캔버스 (다운스케일로 안티에일리어싱)

# ---------- 배경: 세로 그라데이션 + 중앙 인디고 글로우 ----------
top = np.array([17, 26, 48], dtype=np.float32)    # #111a30
bot = np.array([7, 11, 22], dtype=np.float32)     # #070b16
lin = np.linspace(0, 1, S, dtype=np.float32)[:, None, None]
bg = top * (1 - lin) + bot * lin
bg = np.repeat(bg, S, axis=1)

yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
cx, cy = S * 0.50, S * 0.44
d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (S * 0.62)
glow = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
bg += glow[..., None] * np.array([34, 40, 96], dtype=np.float32)      # 인디고
# 아래쪽 시안 기운 아주 살짝
d2 = np.sqrt((xx - S * 0.52) ** 2 + (yy - S * 0.86) ** 2) / (S * 0.55)
bg += np.clip(1.0 - d2, 0, 1)[..., None] ** 2.5 * np.array([0, 22, 34], dtype=np.float32)

bg = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

# ---------- 사다리 모양 마스크 ----------
mask = Image.new("L", (S, S), 0)
m = ImageDraw.Draw(mask)

x1, x2 = S * 0.298, S * 0.702          # 두 세로 기둥
yT, yB = S * 0.185, S * 0.815          # 위/아래 끝
rail_w = int(S * 0.062)
rung_w = int(S * 0.054)
rungs = 3

def round_line(dr, p0, p1, width):
    dr.line([p0, p1], fill=255, width=width)
    r = width / 2.0
    for (px_, py_) in (p0, p1):
        dr.ellipse([px_ - r, py_ - r, px_ + r, py_ + r], fill=255)

for x in (x1, x2):
    round_line(m, (x, yT), (x, yB), rail_w)

for i in range(rungs):
    y = yT + (yB - yT) * (i + 1) / (rungs + 1)
    round_line(m, (x1, y), (x2, y), rung_w)

# ---------- 사다리 색: 대각선 시안 → 인디고 → 바이올렛 ----------
c1 = np.array([125, 211, 252], dtype=np.float32)   # #7dd3fc
c2 = np.array([129, 140, 248], dtype=np.float32)   # #818cf8
c3 = np.array([192, 132, 252], dtype=np.float32)   # #c084fc
t = np.clip((xx / S) * 0.35 + (yy / S) * 0.85 - 0.10, 0, 1)[..., None]
low = c1 * (1 - np.clip(t * 2, 0, 1)) + c2 * np.clip(t * 2, 0, 1)
high = c2 * (1 - np.clip((t - 0.5) * 2, 0, 1)) + c3 * np.clip((t - 0.5) * 2, 0, 1)
grad = np.where(t < 0.5, low, high)

# ---------- 글로우를 먼저 깔고 사다리를 얹기 ----------
blur = mask.filter(ImageFilter.GaussianBlur(S * 0.022))
glow_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
glow_layer.putdata([(int(r), int(g), int(b), 170) for r, g, b in grad.reshape(-1, 3)])
glow_layer.putalpha(blur.point(lambda v: int(v * 0.55)))

ladder = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ladder.putdata([(int(r), int(g), int(b), 255) for r, g, b in grad.reshape(-1, 3)])
ladder.putalpha(mask)

out = Image.alpha_composite(bg, glow_layer)
out = Image.alpha_composite(out, ladder)

# ---------- 저장 ----------
for name, size in (("icon-512.png", 512), ("icon-192.png", 192), ("apple-touch-icon.png", 180)):
    out.resize((size, size), Image.LANCZOS).convert("RGB").save(name, "PNG", optimize=True)
    print("saved", name, size)

# maskable 미리보기용(원형 크롭 시 안전 확인)
prev = out.resize((512, 512), Image.LANCZOS).convert("RGB")
prev.save("icon-preview-512.png")
print("done")
