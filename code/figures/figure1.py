"""
Figure 1 (study design).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Polygon

apply_figure_style(frame="none", sizes=(8, 7.5, 7))
plt.rcParams["font.family"] = "DejaVu Sans"
INK, GREY, LINE = "#2C2C2A", "#5F5E5A", "#B4B2A9"
BASE, CHANGE, PALE = "#E8A33D", "#4E9A6B", "#F4F3EF"
W = 7.2; YU = 124.5; H = YU * W / 100
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, YU); ax.axis("off")


def band(x, y, w, h, num, title, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=LINE, lw=0.8))
    ax.add_patch(Circle((x + 2.0, y + h - 2.2), 1.25, fc=INK, ec="none"))
    ax.text(x + 2.0, y + h - 2.2, str(num), ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax.text(x + 4.0, y + h - 2.2, title, ha="left", va="center", fontsize=8.5, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w - 1.2, y + h - 2.2, sub, ha="right", va="center", fontsize=7, color=GREY)


def card(x, y, w, h, head, lines):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec="#D6D3CA", lw=0.7))
    ax.text(x + 1.2, y + h - 1.5, head, ha="left", va="top", fontsize=7.5, fontweight="bold", color=INK)
    for i, l in enumerate(lines):
        ax.text(x + 1.2, y + h - 4.6 - 2.4 * i, l, ha="left", va="top", fontsize=7, color=GREY)


def down(x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=GREY))


def node(x, y, w, h, txt, fc="white", ec="#D6D3CA"):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y, txt, ha="center", va="center", fontsize=7, color=INK, linespacing=1.25)


def diamond(xc, y, w, h, txt, ec):
    ax.add_patch(Polygon([(xc - w / 2, y), (xc, y + h / 2), (xc + w / 2, y), (xc, y - h / 2)], closed=True, fc="white", ec=ec, lw=1.0))
    ax.text(xc, y, txt, ha="center", va="center", fontsize=7, color=INK, linespacing=1.2)


def arr(p0, p1, txt=None, tdx=0, tdy=0.9):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=GREY, shrinkA=0, shrinkB=0))
    if txt:
        ax.text((p0[0] + p1[0]) / 2 + tdx, (p0[1] + p1[1]) / 2 + tdy, txt, ha="center", va="bottom", fontsize=7, color=GREY)


# 1-2 corpora and systems
top = YU - 1.0; b1h = 21.0
band(1, top - b1h, 47, b1h, 1, "Corpora")
card(2.5, top - b1h + 1.2, 21.5, 14.6, "E3C", ["English and French", "test: 48 EN + 45 FR", "pool: 36 per language", "one entity type"])
card(25.3, top - b1h + 1.2, 21.5, 14.6, "MedMentions ST21pv", ["English abstracts", "test: 50 documents", "pool: 36 documents", "21 types; hosted only"])
band(50, top - b1h, 49, b1h, 2, "Systems")
sysd = [("Qwen2.5-7B-Instruct, served locally", "4-bit NF4, batch size 1, one T4 GPU, one stack"),
        ("GPT-4o-mini, hosted API", "greedy requests with seed 0; serving not observable"),
        ("XLM-RoBERTa-base, fine-tuned encoder", "5 training seeds; fixed once trained")]
for i, (h_, d_) in enumerate(sysd):
    yy = top - 5.0 - 5.2 * (i + 1) + 0.6
    ax.add_patch(FancyBboxPatch((51.5, yy), 46, 4.6, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec="#D6D3CA", lw=0.7))
    ax.text(52.7, yy + 3.3, h_, ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.text(52.7, yy + 1.2, d_, ha="left", va="center", fontsize=7, color=GREY)
down(24.5, top - b1h - 0.2, top - b1h - 2.6); down(74.5, top - b1h - 0.2, top - b1h - 2.6)

# 3 configurations
t3 = top - b1h - 3.0; b3h = 34.5
band(1, t3 - b3h, 98, b3h, 3, "Configurations", "each run differs from a shared greedy baseline in at most one factor")
rows = [("Temperature", ["0.0", "0.3", "0.7"]), ("Instruction", ["P1", "P2", "P3"]), ("Demonstrations", ["seed 0", "seed 1", "seed 2"])]
runs = [(0, 0, 0, True, None), (0, 0, 0, True, None), (2, 0, 0, False, 0), (2, 0, 0, False, 0),
        (0, 1, 0, False, 1), (0, 2, 0, False, 1), (0, 0, 1, False, 2), (0, 0, 2, False, 2)]
x0, dx = 31.0, 5.6; ry0 = t3 - 10.0; rdy = 2.1; gap = 7.6
for gi, (gname, levels) in enumerate(rows):
    yg = ry0 - gi * gap
    ax.add_patch(FancyBboxPatch((19.0, yg - 2 * rdy - 1.1), x0 + 7 * dx + 2.6 - 19.0, 2 * rdy + 2.2, boxstyle="round,pad=0,rounding_size=0.4", fc=PALE, ec="none"))
    ax.text(2.5, yg - rdy, gname, ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK)
    for li, lv in enumerate(levels):
        ax.text(27.6, yg - li * rdy, lv, ha="right", va="center", fontsize=7, color=GREY)
for ci, (T, P, S, isb, ch) in enumerate(runs):
    x = x0 + ci * dx
    ax.plot([x, x], [ry0 + 1.0, ry0 - 2 * gap - 2 * rdy - 0.6], color="#D6D3CA", lw=0.6, zorder=1)
    for gi, lvl in enumerate((T, P, S)):
        yy = ry0 - gi * gap - lvl * rdy
        if isb:
            ax.add_patch(Circle((x, yy), 0.75, fc="white", ec=BASE, lw=1.3, zorder=3))
        elif ch == gi:
            ax.add_patch(Circle((x, yy), 0.9, fc=CHANGE, ec=CHANGE, lw=1.0, zorder=3))
        else:
            ax.add_patch(Circle((x, yy), 0.35, fc="#9A988F", ec="none", zorder=3))
for k, nm in enumerate(["control", "T = 0.7", "prompt", "demos"]):
    xa = x0 + 2 * k * dx; xb = xa + dx
    ax.plot([xa - 1.0, xb + 1.0], [ry0 + 2.3, ry0 + 2.3], color=LINE, lw=0.8)
    ax.text((xa + xb) / 2, ry0 + 3.5, nm, ha="center", va="center", fontsize=7, color=GREY)
lx = 74.5
ax.add_patch(Circle((lx + 0.8, ry0 + 0.2), 0.75, fc="white", ec=BASE, lw=1.3)); ax.text(lx + 2.4, ry0 + 0.2, "baseline, run twice", va="center", fontsize=7, color=INK)
ax.add_patch(Circle((lx + 0.8, ry0 - 2.7), 0.9, fc=CHANGE, ec=CHANGE)); ax.text(lx + 2.4, ry0 - 2.7, "the factor that differs", va="center", fontsize=7, color=INK)
notes = [("8 runs per document,", True), ("shared by both prompted models", False),
         ("Local model on E3C: 16 runs", True), ("(adds T = 0.3, more at T = 0.7)", False),
         ("Added later:", True), ("hosted 8 + 8 levels, local 6 + 6", False),
         ("Encoder: 5 seeds × 2 runs", True)]
yy = ry0 - 6.2
for i, (l, b) in enumerate(notes):
    if b and i:
        yy -= 0.7
    ax.text(lx, yy, l, ha="left", va="center", fontsize=7, color=INK if b else GREY, fontweight="bold" if b else "normal"); yy -= 2.1
ax.text(19.0, t3 - b3h + 1.7, "T = 0.7: reference for sampling variation, not a configuration change", ha="left", va="center", fontsize=7, color=GREY, style="italic")
down(50, t3 - b3h - 0.2, t3 - b3h - 2.6)

# 4 comparison
t4 = t3 - b3h - 3.0; b4h = 27.0
band(1, t4 - b4h, 98, b4h, 4, "Comparing two runs of one document", "within an arm; agreement only, no reference")
cy = t4 - 10.5
node(2.5, cy, 13.0, 5.2, "two runs of\none document")
diamond(25.5, cy, 15.0, 7.0, "raw outputs\nidentical?", "#8C8A82")
arr((15.5, cy), (18.0, cy))
node(18.0, cy - 9.5, 15.0, 5.2, "repeatability\n(control arm)", fc="#EEF0F6", ec="#8E9AC1")
arr((25.5, cy - 3.5), (25.5, cy - 6.9))
diamond(50.0, cy, 14.0, 7.0, "both\nparsed?", "#C0603C")
arr((33.0, cy), (43.0, cy), "then parse")
node(64.0, cy, 22.0, 5.2, "extraction instability\n1 − mean pairwise F1", fc="#E7F1EA", ec=CHANGE)
arr((57.0, cy), (64.0, cy), "yes")
node(42.5, cy - 9.5, 15.0, 5.2, "schema compliance\nper response", fc="#FBEDE7", ec="#C0603C")
arr((50.0, cy - 3.5), (50.0, cy - 6.9), "no", tdx=1.8, tdy=-0.9)
node(63.0, cy - 9.5, 24.0, 5.2, "kinds of disagreement:\nmissing, boundary, type, count", fc="white")
arr((75.0, cy - 2.6), (75.0, cy - 6.9))
ax.text(88.0, cy, "also reported:\nuncorrected,\nover all pairs", ha="left", va="center", fontsize=7, color=GREY, linespacing=1.2)
ax.text(2.5, t4 - b4h + 1.8, "Separately, for the scope intervention and the system comparison only: accuracy against the reference annotation.",
        ha="left", va="center", fontsize=7, color=GREY, style="italic")
down(50, t4 - b4h - 0.2, t4 - b4h - 2.6)

# 5 records
t5 = t4 - b4h - 3.0; b5h = 16.0
band(1, t5 - b5h, 98, b5h, 5, "Records analysed")
ax.text(2.5, t5 - 5.4, "main study: 4,120 records", ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold")
segs = [("local main grid", 1488, "#8E9AC1"), ("hosted main grid", 1144, "#E07B4F"), ("scope", 558, "#F2C58F"), ("encoder passes", 930, "#B5B3AA")]
tot = sum(s[1] for s in segs); xs = 2.5; L = 58.0; yb = t5 - 9.6
for nm, n, c in segs:
    w = L * n / tot
    ax.add_patch(plt.Rectangle((xs, yb), w, 2.4, fc=c, ec="white", lw=0.8))
    ax.text(xs + w / 2, yb - 0.6, f"{nm}\n{n:,}", ha="center", va="top", fontsize=7, color=INK, linespacing=1.15); xs += w
for i, l in enumerate(["later experiments:", "294 local baseline reruns", "408 batch-composition runs", "715 fingerprinted hosted requests", "1,430 hosted + 598 local extension runs"]):
    ax.text(64.0, t5 - 5.4 - 2.0 * i, l, ha="left", va="center", fontsize=7.5 if i == 0 else 7, color=INK if i == 0 else GREY, fontweight="bold" if i == 0 else "normal")
down(50, t5 - b5h - 0.2, t5 - b5h - 2.6)

# 6 questions
t6 = t5 - b5h - 3.0; b6h = 12.0
band(1, t6 - b6h, 98, b6h, 6, "Four questions")
qs = [("Repeatable?", "identical requests;\nlocal versus hosted"), ("How sensitive?", "wording, demonstrations,\ntemperature as reference"),
      ("What varies?", "schema failure or\ndisagreement, of what kind"), ("Accuracy and stability?", "does a better instruction\nalso repeat better?")]
for i, (h_, b_) in enumerate(qs):
    x = 2.5 + i * 24.2
    ax.add_patch(FancyBboxPatch((x, t6 - b6h + 1.2), 22.8, 6.6, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec="#D6D3CA", lw=0.7))
    ax.text(x + 1.0, t6 - b6h + 6.3, h_, ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.text(x + 1.0, t6 - b6h + 3.5, b_, ha="left", va="center", fontsize=7, color=GREY, linespacing=1.2)
