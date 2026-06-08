"""Merge all subfigures for hardsilicone_priority_baseline1s into one PDF."""
from pathlib import Path
from pypdf import PdfWriter, PdfReader
import matplotlib.pyplot as plt
import io

BASE = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s")
RECOLOR = BASE.parent / "hardsilicone_priority_baseline1s_recolor"
OUT_PDF = BASE.parent / "hardsilicone_priority_baseline1s_ALL.pdf"

# Collect: main subfigs first, then recolor variants
main_pdfs = sorted(BASE.glob("*.pdf"))
recolor_pdfs = sorted(RECOLOR.glob("*.pdf"))
all_pdfs = main_pdfs + recolor_pdfs

print(f"Merging {len(all_pdfs)} PDFs...")
writer = PdfWriter()

def add_label(writer, text, color="#1a1a2e"):
    fig, ax = plt.subplots(figsize=(11, 0.5), facecolor=color)
    ax.text(0.01, 0.5, text, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="center",
            color="white" if color != "white" else "#222")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", facecolor=color)
    plt.close(fig)
    buf.seek(0)
    writer.append(PdfReader(buf))

# Section header
add_label(writer, "hardsilicone_priority_baseline1s  |  pre=-1s  post=2s  |  main outputs", "#1a1a2e")
for p in main_pdfs:
    add_label(writer, p.stem, "#2c3e50")
    writer.append(PdfReader(str(p)))

# Recolor section
add_label(writer, "hardsilicone_priority_baseline1s_recolor  |  curvegrid & heatmap variants", "#1a3a1a")
for p in recolor_pdfs:
    add_label(writer, p.stem, "#1e3a1e")
    writer.append(PdfReader(str(p)))

with open(OUT_PDF, "wb") as f:
    writer.write(f)

print(f"Saved: {OUT_PDF}")
for p in all_pdfs:
    print(f"  {p.parent.name}/{p.name}")
