"""
Figure 1 (overview / graphical abstract) as a hand-drawn SVG.

Not data-driven: the numbers in the figure (10 LLMs, 32 cancer types, ...) are written
in here and must be updated by hand when the study changes.

    python scripts/make_fig1_overview.py [out.svg]   # default results/figures/main/fig1_overview.svg
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/figures/main/fig1_overview.svg"
W, H = 1800, 892
LOGOS = Path(__file__).resolve().parent / "fig1_logos"

LLM, LLM_L = "#2E6FB7", "#F2F6FC"
DATA, DATA_L = "#1E8C7E", "#EFF7F5"
INK, MUTED, GREY = "#1F2933", "#5F6B7A", "#9AA3AD"
TISSUE, CELL, CELL_E, NUC = "#FBE6DD", "#F6C4B2", "#E3A189", "#C66F7F"
TUMOR, TUMOR_N = "#E07C7C", "#8E3B5E"
GENE, RNA = "#2E9E4F", "#8B3FA8"
EXP, FS = "#7B3FA0", "#E07B3A"
YES, NO = "#D9534F", "#BFD9D3"
MONO = "font-family:'DejaVu Sans Mono', Menlo, Consolas, monospace"

out = []
add = out.append


def bump(size):
    """Readability: enlarge small text most (applied to every label)."""
    return size + (2.5 if size <= 13 else 2 if size <= 15 else 1 if size < 20 else 0)


def text(x, y, s, size=16, fill=INK, weight="normal", anchor="middle", style=""):
    st = f' style="{style}"' if style else ""
    size = bump(size)
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
        f'text-anchor="{anchor}"{st}>{s}</text>')


def arrow(x1, y1, x2, y2, color=GREY, sw=3):
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" '
        f'stroke-linecap="round" marker-end="url(#ah-{color[1:]})"/>')


def lock(cx, cy, color, s=1.0):
    add(f'<g transform="translate({cx},{cy}) scale({s})">'
        f'<rect x="-8" y="-3" width="16" height="12" rx="2.5" fill="{color}"/>'
        f'<path d="M-5,-3 v-4 a5,5 0 0 1 10,0 v4" fill="none" stroke="{color}" stroke-width="2.4"/></g>')


# ---------------------------------------------------------------- icons
def logo(name, x, y, size):
    """Embed a 24x24 logo SVG from fig1_logos/ (ids prefixed to keep them unique)."""
    import re
    src = (LOGOS / f"{name}.svg").read_text(encoding="utf-8")
    inner = re.sub(r"^\s*<svg[^>]*>|</svg>\s*$", "", src.strip())
    inner = re.sub(r"<title>.*?</title>", "", inner)
    inner = inner.replace('id="', f'id="{name}-').replace("url(#", f"url(#{name}-")
    add(f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="0 0 24 24">{inner}</svg>')


def chip(x, y, label, color, fill):
    w = len(label) * 9.4 + 18
    add(f'<rect x="{x}" y="{y - 16}" width="{w}" height="23" rx="11.5" fill="{fill}" stroke="{color}" stroke-width="1.5"/>')
    text(x + w / 2, y + 1, label, 14, color, "bold")
    return x + w


def bar(x, y, w, h=7, color="#C9D3DF"):
    add(f'<rect x="{x}" y="{y - h + 1}" width="{w}" height="{h}" rx="{h / 2}" fill="{color}"/>')
    return x + w


def clinician(cx, cy, color):
    add(f'<circle cx="{cx}" cy="{cy - 9}" r="7.5" fill="{color}"/>')
    add(f'<path d="M{cx - 15},{cy + 17} Q{cx - 15},{cy + 1} {cx},{cy + 1} Q{cx + 15},{cy + 1} {cx + 15},{cy + 17} Z" fill="{color}"/>')
    add(f'<path d="M{cx - 5},{cy + 2} L{cx},{cy + 11} L{cx + 5},{cy + 2}" fill="none" stroke="#fff" stroke-width="1.8"/>')
    add(f'<path d="M{cx - 8},{cy + 3} q-3,9 4,11" fill="none" stroke="#fff" stroke-width="1.6"/>')
    add(f'<circle cx="{cx - 3.5}" cy="{cy + 14}" r="2.2" fill="#fff"/>')


def data_engine(cx, cy, color):
    """Database cylinder with a lightning bolt: powerful, data-driven selection."""
    w, h = 30, 32
    add(f'<path d="M{cx - w / 2},{cy - h / 2 + 5} v{h - 10} a{w / 2},5 0 0 0 {w},0 v-{h - 10}" fill="{color}"/>')
    add(f'<ellipse cx="{cx}" cy="{cy - h / 2 + 5}" rx="{w / 2}" ry="5" fill="#F3B48C" stroke="{color}" stroke-width="1.5"/>')
    add(f'<path d="M{cx + 2},{cy - 7} l-8,11 h6 l-3,10 l9,-13 h-6 z" fill="#fff"/>')


def patient(cx, cy):
    add(f'<circle cx="{cx}" cy="{cy - 62}" r="27" fill="#8D98A6"/>')
    add(f'<path d="M{cx - 58},{cy + 58} Q{cx - 58},{cy - 28} {cx},{cy - 28} '
        f'Q{cx + 58},{cy - 28} {cx + 58},{cy + 58} Z" fill="#8D98A6"/>')
    add(f'<circle cx="{cx + 16}" cy="{cy + 8}" r="17" fill="{TUMOR}" opacity="0.35"/>')
    add(f'<path d="M{cx + 6},{cy + 4} q4,-12 14,-7 q10,3 6,13 q-3,10 -13,7 q-10,-3 -7,-13 z" fill="{TUMOR}"/>')


def tissue(cx, cy, r):
    add(f'<clipPath id="tclip"><circle cx="{cx}" cy="{cy}" r="{r}"/></clipPath>')
    add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{TISSUE}"/>')
    add('<g clip-path="url(#tclip)">')
    rnd = random.Random(5)
    step = 23
    for j in range(-4, 5):
        for i in range(-4, 5):
            x = cx + i * step + (step / 2 if j % 2 else 0) + rnd.uniform(-2, 2)
            y = cy + j * step * 0.9 + rnd.uniform(-2, 2)
            tumor = (x - cx) + 0.4 * (y - cy) > 6
            rx = (12 if tumor else 10) + rnd.uniform(-1, 1.5)
            ry = (10 if tumor else 8.5) + rnd.uniform(-1, 1.5)
            fill, edge, nuc, nr = ((TUMOR, "#C65F6A", TUMOR_N, 5.2) if tumor else (CELL, CELL_E, NUC, 3.4))
            add(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill}" '
                f'stroke="{edge}" stroke-width="1.2"/>')
            add(f'<circle cx="{x + rnd.uniform(-1.5, 1.5):.1f}" cy="{y:.1f}" r="{nr}" fill="{nuc}"/>')
    add("</g>")
    add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#D99A86" stroke-width="2"/>')


def helix(x0, x1, cy, amp, color, gene=None, rungs=True, sw=3):
    n = 80
    for ph, op in [(0, 1.0), (math.pi, 0.6)]:
        pts = " ".join(f"{x0 + (x1 - x0) * t / n:.1f},{cy + amp * math.sin(2 * math.pi * 2.2 * t / n + ph):.1f}"
                       for t in range(n + 1))
        add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{sw}" opacity="{op}"/>')
    if rungs:
        for t in range(2, n, 4):
            x = x0 + (x1 - x0) * t / n
            a = amp * math.sin(2 * math.pi * 2.2 * t / n)
            c = GENE if gene and gene[0] <= x <= gene[1] else color
            add(f'<line x1="{x:.1f}" y1="{cy + a:.1f}" x2="{x:.1f}" y2="{cy - a:.1f}" stroke="{c}" '
                f'stroke-width="{3 if c == GENE else 1.6}" opacity="0.8"/>')


def rna_strand(x0, y, length, color):
    pts = " ".join(f"{x0 + i * length / 40:.1f},{y + 5 * math.sin(i / 40 * 4 * math.pi):.1f}" for i in range(41))
    add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')


def llm_chip(cx, cy, s):
    if s < 60:   # small version: scale the full-size drawing
        add(f'<g transform="translate({cx},{cy}) scale({s / 96}) translate({-cx},{-cy})">')
        llm_chip(cx, cy, 96)
        add("</g>")
        return
    h = s / 2
    for k in range(4):
        o = -h + s * (k + 1) / 5
        for x1, y1, x2, y2 in [(cx + o, cy - h, cx + o, cy - h - 12), (cx + o, cy + h, cx + o, cy + h + 12),
                               (cx - h, cy + o, cx - h - 12, cy + o), (cx + h, cy + o, cx + h + 12, cy + o)]:
            add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{LLM}" stroke-width="4" stroke-linecap="round"/>')
    add(f'<rect x="{cx - h}" y="{cy - h}" width="{s}" height="{s}" rx="16" fill="#FFFFFF" stroke="{LLM}" stroke-width="4"/>')
    nodes = [(-24, -20), (0, -26), (24, -18), (-26, 8), (2, 2), (26, 10), (-12, 26), (14, 26)]
    edges = [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (3, 6), (4, 6), (4, 7), (5, 7), (0, 4), (2, 4)]
    for a, b in edges:
        add(f'<line x1="{cx + nodes[a][0]}" y1="{cy + nodes[a][1]}" x2="{cx + nodes[b][0]}" '
            f'y2="{cy + nodes[b][1]}" stroke="{LLM}" stroke-width="2" opacity="0.55"/>')
    for x, y in nodes:
        add(f'<circle cx="{cx + x}" cy="{cy + y}" r="5.5" fill="{LLM}"/>')


def outcome_icon(kind, cx, cy):
    if kind == "progression":
        for dx, r in [(-20, 5), (-4, 9), (16, 14)]:
            add(f'<circle cx="{cx + dx}" cy="{cy + 6 - r * 0.3}" r="{r}" fill="{TUMOR}" opacity="{0.45 + r / 30:.2f}"/>')
        add(f'<path d="M{cx - 24},{cy - 16} L{cx + 18},{cy - 22}" stroke="{INK}" stroke-width="2" '
            f'marker-end="url(#ah-{INK[1:]})"/>')
    elif kind == "mutations":
        helix(cx - 26, cx + 26, cy, 10, "#7A8694", rungs=True, sw=2.2)
        for dx in (-14, 3, 16):
            add(f'<circle cx="{cx + dx}" cy="{cy}" r="4.5" fill="{YES}"/>')
    elif kind == "lymph":
        pts = [(-20, 8), (0, -12), (20, 6)]
        add(f'<polyline points="{" ".join(f"{cx + x},{cy + y}" for x, y in [(-30, 18)] + pts + [(30, -6)])}" '
            f'fill="none" stroke="#7A8694" stroke-width="2"/>')
        for i, (x, y) in enumerate(pts):
            add(f'<ellipse cx="{cx + x}" cy="{cy + y}" rx="9" ry="6.5" fill="{TUMOR if i == 1 else "#DCE3EA"}" '
                f'stroke="#7A8694" stroke-width="1.5"/>')
    else:  # metastasis
        add(f'<circle cx="{cx - 8}" cy="{cy + 4}" r="12" fill="{TUMOR}"/>')
        for dx, dy in [(22, -16), (24, 6), (12, 17)]:
            add(f'<line x1="{cx - 8}" y1="{cy + 4}" x2="{cx + dx * 0.75 - 2}" y2="{cy + dy * 0.75 + 1}" '
                f'stroke="{TUMOR}" stroke-width="2" stroke-dasharray="3 3"/>')
            add(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="4.5" fill="{TUMOR}"/>')


# ---------------------------------------------------------------- canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'font-family="Helvetica, Arial, \'DejaVu Sans\', sans-serif">')
add("<defs>")
for c in {GREY, LLM, DATA, INK}:
    add(f'<marker id="ah-{c[1:]}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.5" markerHeight="4.5" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
add('<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%">'
    '<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#1F2933" flood-opacity="0.12"/></filter>')
add("</defs>")
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

text(W / 2, 54, "Purely knowledge-driven feature selection with LLMs in cancer research", 30, INK, "bold")

# ================================================================ row 1: ask the LLM
add(f'<rect x="20" y="88" width="{W - 40}" height="262" rx="20" fill="{LLM_L}"/>')
text(48, 128, "1", 26, LLM, "bold", "start")
text(76, 127, "Ask an LLM", 22, INK, "bold", "start")
lock(232, 120, MUTED, 0.9)
text(250, 127, "it sees only the question, never patient data", 17, MUTED, "normal", "start",
     "font-style:italic")

# prompt bubble: shows the structure of the real prompt, not readable prose
bx, by, bw, bh = 104, 146, 440, 192
add(f'<path d="M{bx + 20},{by} h{bw - 40} a20,20 0 0 1 20,20 v{bh / 2 - 34} l26,14 l-26,14 '
    f'v{bh / 2 - 34} a20,20 0 0 1 -20,20 h-{bw - 40} a20,20 0 0 1 -20,-20 v-{bh - 40} a20,20 0 0 1 20,-20 z" '
    f'fill="#FFFFFF" stroke="{LLM}" stroke-width="2.5" filter="url(#shadow)"/>')
x0 = bx + 24
text(x0, by + 32, "You are a computational biologist …", 15, MUTED, "normal", "start", "font-style:italic")
xx = bar(x0, by + 64, 70)
xx = chip(xx + 8, by + 64, "5 genes (+ buffer)", LLM, "#EAF1FA")
bar(xx + 8, by + 64, bx + bw - 30 - xx - 8)
xx = bar(x0, by + 96, 26)
xx = chip(xx + 8, by + 96, "progression (PFS)", TUMOR_N, "#F8EAF0")
xx = bar(xx + 8, by + 96, 22)
xx = chip(xx + 8, by + 96, "breast cancer", TUMOR_N, "#F8EAF0")
rnd = random.Random(4)
for i in range(7):                         # the seven selection criteria
    cx_ = x0 + (i // 4) * 196
    cy_ = by + 124 + (i % 4) * 13
    add(f'<circle cx="{cx_ + 3}" cy="{cy_ - 2.5}" r="2.6" fill="{GREY}"/>')
    bar(cx_ + 11, cy_, rnd.randint(110, 170), 5, "#D8DEE6")
text(x0 + 2 * 196 - 4, by + 163, "7 criteria", 12, MUTED, "normal", "end")
text(x0, by + 182, "→ ranked HUGO gene symbols + rationale (JSON)", 14, LLM, "bold", "start")

arrow(560, 235, 610, 235, LLM)
llm_chip(690, 228, 96)
text(690, 322, "LLM", 19, LLM, "bold")
arrow(770, 235, 825, 235, LLM)

# answer: gene list
gx, gy, gw, gh = 838, 150, 170, 172
add(f'<path d="M{gx},{gy} h{gw - 26} l26,26 v{gh - 26} h-{gw} z" fill="#FFFFFF" stroke="{LLM}" '
    f'stroke-width="2.5" filter="url(#shadow)"/>')
add(f'<path d="M{gx + gw - 26},{gy} v26 h26" fill="none" stroke="{LLM}" stroke-width="2"/>')
for i, g in enumerate(["MKI67", "ESR1", "ERBB2", "TOP2A", "PGR"]):
    y = gy + 38 + i * 28
    text(gx + 22, y, f"{i + 1}", 15, GREY, "bold", "start")
    text(gx + 44, y, g, 20, INK, "bold", "start", MONO)

# scale of the study
text(1180, 214, "10", 50, LLM, "bold", "start")
text(1248, 209, "LLMs", 21, MUTED, "normal", "start")
for i, name in enumerate(["gemma-color", "qwen-color", "zai", "minimax-color", "deepseek-color", "gemini-color"]):
    lx_ = 1334 + i * 50
    add(f'<circle cx="{lx_ + 18}" cy="{196}" r="22" fill="#FFFFFF" stroke="#DCE3EC"/>')
    logo(name, lx_ + 4, 182, 28)
text(1334, 240, "open-weight (5–748 B parameters) and proprietary", 13, MUTED, "normal", "start")
for sx, num, lab in [(1180, "32", "cancer types"), (1388, "4", "outcomes"), (1540, "15,300", "answers")]:
    text(sx, 312, num, 40, LLM, "bold", "start")
    text(sx + {1: 25, 2: 49, 6: 124}[len(num)] + 12, 308, lab, 18, MUTED, "normal", "start")

# ================================================================ row 2: test on patients
add(f'<rect x="20" y="372" width="{W - 40}" height="500" rx="20" fill="{DATA_L}"/>')
text(48, 412, "2", 26, DATA, "bold", "start")
text(76, 411, "Test the genes on real patients", 22, INK, "bold", "start")
text(430, 411, "The Cancer Genome Atlas (TCGA)", 17, MUTED, "normal", "start", "font-style:italic")

ICY, LY = 565, 680        # icon centre line, label line
patient(120, ICY)
text(120, LY, "Patient", 18, INK, "bold")
arrow(196, ICY, 236, ICY)
tissue(320, ICY, 72)
text(320, LY, "Tumour sample", 18, INK, "bold")
arrow(404, ICY, 444, ICY)

# gene activity: DNA -> RNA
helix(462, 610, ICY - 38, 16, "#7A8694", gene=(510, 556))
text(533, ICY - 66, "gene", 14, GENE, "bold")
add(f'<path d="M533,{ICY - 16} q-6,22 0,40" fill="none" stroke="{INK}" stroke-width="2" '
    f'marker-end="url(#ah-{INK[1:]})"/>')
for k in range(3):
    rna_strand(498 + k * 8, ICY + 38 + k * 13, 64, RNA)
text(536, LY, "Gene activity", 18, INK, "bold")
text(536, LY + 22, "(RNA sequencing)", 14, MUTED)
arrow(626, ICY, 668, ICY)

# expression table: patients x genes, with the LLM genes highlighted
tx, ty, cw, ch, nc, nr = 690, 470, 11, 12, 30, 14
rnd = random.Random(8)
hl = [3, 9, 15, 21, 26]
for r in range(nr):
    for c in range(nc):
        v = rnd.random()
        add(f'<rect x="{tx + c * cw}" y="{ty + r * ch}" width="{cw - 1.5}" height="{ch - 1.5}" '
            f'fill="{DATA}" opacity="{0.12 + 0.7 * v ** 1.5:.2f}"/>')
    yes = rnd.random() < 0.4
    add(f'<rect x="{tx + nc * cw + 10}" y="{ty + r * ch}" width="{ch - 1.5}" height="{ch - 1.5}" rx="2" '
        f'fill="{YES if yes else NO}"/>')
for c in hl:
    add(f'<rect x="{tx + c * cw - 1.5}" y="{ty - 3}" width="{cw + 1.5}" height="{nr * ch + 4.5}" rx="2" '
        f'fill="none" stroke="{LLM}" stroke-width="2.6"/>')
tw = nc * cw
text(tx + nc * cw + 15, ty - 10, "outcome", 13, MUTED, "normal", "middle")
add(f'<text x="{tx - 12}" y="{ty + nr * ch / 2}" font-size="{bump(15)}" fill="{MUTED}" text-anchor="middle" '
    f'transform="rotate(-90 {tx - 12} {ty + nr * ch / 2})">patients</text>')
text(tx + tw / 2, LY, "~16,000 genes per patient", 18, INK, "bold")
# LLM genes drop into the table
add(f'<line x1="{gx + gw / 2}" y1="{gy + gh}" x2="{gx + gw / 2}" y2="{ty - 12}" stroke="{LLM}" '
    f'stroke-width="3" marker-end="url(#ah-{LLM[1:]})"/>')
text(gx + gw / 2 - 12, ty - 30, "use only these 5 genes", 15, LLM, "bold", "end")

# prediction
arrow(tx + tw + 40, ICY, tx + tw + 84, ICY)
px, py, ps = 1130, ICY - 85, 170
add(f'<rect x="{px}" y="{py}" width="{ps}" height="{ps}" rx="14" fill="#FFFFFF" stroke="{DATA}" stroke-width="2" '
    f'filter="url(#shadow)"/>')
rnd = random.Random(2)
for _ in range(22):
    for cls, (mx, my), col in [(0, (0.33, 0.66), NO), (1, (0.67, 0.34), YES)]:
        x = px + ps * min(0.92, max(0.08, rnd.gauss(mx, 0.13)))
        y = py + ps * min(0.92, max(0.08, rnd.gauss(my, 0.13)))
        add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{col}" stroke="{"#7FB3A8" if cls == 0 else "#B23B37"}" '
            f'stroke-width="1"/>')
add(f'<line x1="{px + 18}" y1="{py + 18}" x2="{px + ps - 18}" y2="{py + ps - 18}" stroke="{INK}" '
    f'stroke-width="2.4" stroke-dasharray="7 5"/>')
text(px + ps / 2, LY, "Predict the outcome", 18, INK, "bold")
text(px + ps / 2, LY + 22, "yes / no, one of four:", 14, MUTED)
oc = [("progression", "Progression"), ("mutations", "Mutation load"), ("lymph", "Lymph nodes"),
      ("metastasis", "Metastasis")]
for i, (k, lab) in enumerate(oc):
    cx = px + ps / 2 + (-66 if i % 2 == 0 else 66)
    cy = 744 + (i // 2) * 66
    outcome_icon(k, cx, cy)
    text(cx, cy + 32, lab, 14.5, INK, "bold")

# comparison with random genes
arrow(px + ps + 24, ICY, px + ps + 68, ICY)
ax0, ay0, aw, ah = 1398, ICY + 56, 340, 118
mu, sd = 0.22, 0.08
pts = [f"{ax0 + aw * i / 80:.1f},{ay0 - ah * math.exp(-((i / 80 - mu) ** 2) / (2 * sd * sd)):.1f}"
       for i in range(81)]
add(f'<polygon points="{ax0},{ay0} {" ".join(pts)} {ax0 + aw},{ay0}" fill="#DCE1E6" stroke="{GREY}" stroke-width="1.5"/>')
add(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0 + aw + 6}" y2="{ay0}" stroke="{INK}" stroke-width="1.8" '
    f'marker-end="url(#ah-{INK[1:]})"/>')
text(ax0 + aw * mu, ay0 + 22, "random genes", 15, MUTED, "bold")
for t, col, lab, kind in [(0.42, LLM, "LLM", "llm"), (0.64, EXP, "Expert", "expert"),
                          (0.89, FS, "Data-driven", "fs")]:
    lx = ax0 + aw * t
    add(f'<line x1="{lx}" y1="{ay0}" x2="{lx}" y2="{ay0 - 96}" stroke="{col}" stroke-width="5" stroke-linecap="round"/>')
    iy = ay0 - 122
    if kind == "llm":
        llm_chip(lx, iy, 30)
    elif kind == "expert":
        clinician(lx, iy - 2, col)
    else:
        data_engine(lx, iy, col)
    text(lx, iy - 30, lab, 14.5, col, "bold")
text(ax0 + aw, ay0 + 22, "prediction accuracy", 13, MUTED, "normal", "end")
text(ax0 + aw / 2, LY, "Better than random genes?", 18, INK, "bold")
text(ax0 + aw / 2, LY + 22, "compared with expert-curated and data-driven genes", 14, MUTED)

add("</svg>")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out), encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT) if OUT.is_relative_to(ROOT) else OUT}")
