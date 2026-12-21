"""
Figure 2.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,          # embed TrueType, not Type3 — required by most publishers
    "ps.fonttype": 42,
})

QWEN = "#2a78d6"   # categorical slot 1
GPT  = "#eb6834"   # categorical slot 2
INK  = "#0b0b0b"
MUTED = "#52514e"
GRID = "#d8d7d2"

ARMS = ["Control\n(identical settings)", "Prompt\nphrasing", "Demonstration\nselection", "Temperature 0.7"]

# mean, lo, hi  — Table 2 footnote, extraction instability, matched subgrid
DATA = {
    "en": {
        "Qwen2.5-7B (local, batch size 1)": [(.000, .000, .000), (.205, .160, .251),
                                             (.325, .269, .386), (.413, .358, .469)],
        "GPT-4o-mini (hosted API)":         [(.043, .024, .062), (.112, .092, .134),
                                             (.191, .158, .225), (.215, .179, .253)],
        "encoder_seed": .201,
    },
    "fr": {
        "Qwen2.5-7B (local, batch size 1)": [(.000, .000, .000), (.163, .122, .203),
                                             (.258, .209, .305), (.401, .349, .454)],
        "GPT-4o-mini (hosted API)":         [(.039, .025, .056), (.114, .089, .141),
                                             (.178, .149, .206), (.192, .154, .229)],
        "encoder_seed": .224,
    },
}
TITLES = {"en": "English (48 documents)", "fr": "French (45 documents)"}

fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), sharex=True, sharey=True)

H = 0.34          # bar thickness
GAP = 0.02        # 2px-equivalent surface gap between adjacent bars

for ax, lang in zip(axes, ["en", "fr"]):
    d = DATA[lang]
    ys = range(len(ARMS))

    # reference lines — encoder, drawn under the bars
    ax.axvline(0.0, color=MUTED, lw=1.0, zorder=1)
    ax.axvline(d["encoder_seed"], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)

    for i, (label, colour) in enumerate([
        ("Qwen2.5-7B (local, batch size 1)", QWEN),
        ("GPT-4o-mini (hosted API)", GPT),
    ]):
        offset = (H / 2 + GAP / 2) * (1 if i == 0 else -1)
        for y, (m, lo, hi) in zip(ys, d[label]):
            yy = y + offset
            ax.barh(yy, m, height=H, color=colour, zorder=3,
                    edgecolor="white", linewidth=0.8)
            if hi > lo:
                ax.plot([lo, hi], [yy, yy], color="white", lw=2.6, zorder=4,
                        solid_capstyle="butt")
                ax.plot([lo, hi], [yy, yy], color=INK, lw=0.9, zorder=5,
                        solid_capstyle="butt")
                for x in (lo, hi):
                    ax.plot([x, x], [yy - H * .22, yy + H * .22], color=INK,
                            lw=0.9, zorder=5)
            # direct value label — identity never rests on colour alone
            ax.text(max(m, 0.0) + 0.012 if m > 0.06 else m + 0.012, yy,
                    f"{m:.3f}", va="center", ha="left", fontsize=7.6,
                    color=INK if m > 0 else MUTED, zorder=6)

    ax.set_yticks(list(ys))
    ax.set_yticklabels(ARMS, fontsize=8.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.004, 0.58)
    ax.set_xticks([0, .1, .2, .3, .4, .5])
    ax.set_title(TITLES[lang], fontsize=9.5, color=INK, pad=7, loc="left")
    ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", pad=4)

    ax.annotate("fine-tuned encoder,\ntraining-seed variance",
                xy=(d["encoder_seed"], 3.48), xytext=(d["encoder_seed"] + 0.015, 3.52),
                fontsize=7, color=MUTED, va="top", ha="left", annotation_clip=False)

axes[0].annotate("encoder, repeated\ninference (exactly 0)",
                 xy=(0.0, 3.48), xytext=(0.004, 3.52),
                 fontsize=7, color=MUTED, va="top", ha="left", annotation_clip=False)

fig.supxlabel("Extraction instability  (1 $-$ mean pairwise F1 agreement between runs of the same document)",
              fontsize=8.6, color=MUTED, y=0.015)

handles = [
    Line2D([], [], marker="s", ls="none", ms=8, mfc=QWEN, mec="none",
           label="Qwen2.5-7B-Instruct — local, 4-bit, batch size 1"),
    Line2D([], [], marker="s", ls="none", ms=8, mfc=GPT, mec="none",
           label="GPT-4o-mini — hosted API, fixed seed"),
    Line2D([], [], color=MUTED, lw=1.0, label="XLM-RoBERTa encoder, repeated inference"),
    Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 3)),
           label="XLM-RoBERTa encoder, training-seed variance"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005),
           ncol=2, frameon=False, fontsize=8.1, labelcolor=INK,
           handletextpad=0.6, columnspacing=2.4)

fig.tight_layout(rect=[0, 0.035, 1, 0.885])
fig.savefig("Fig2.pdf")
fig.savefig("Fig2_preview.png", dpi=170)
print("Fig2.pdf written")
