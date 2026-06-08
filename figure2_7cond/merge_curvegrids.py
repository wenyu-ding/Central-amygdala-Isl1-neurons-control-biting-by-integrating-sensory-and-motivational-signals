"""Merge all curvegrid PDFs into one comparison PDF, labeled by source."""
from pathlib import Path
from pypdf import PdfWriter, PdfReader
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as mpdf
import io

OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs")
OUT_PDF = OUT_DIR / "curvegrid_ALL_comparison.pdf"

# Collect all curvegrid PDFs, sorted by directory then name
pdfs = sorted(OUT_DIR.rglob("curvegrid*.pdf"),
              key=lambda p: (p.parent.name, p.name))

print(f"Found {len(pdfs)} curvegrid PDFs:")
for p in pdfs:
    print(f"  {p.relative_to(OUT_DIR)}")

writer = PdfWriter()

for pdf_path in pdfs:
    # Insert a label page before each curvegrid
    label = f"{pdf_path.parent.name} / {pdf_path.stem}"
    fig, ax = plt.subplots(figsize=(11, 0.6), facecolor="#f5f5f5")
    ax.text(0.01, 0.5, label, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="center", color="#222")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", facecolor="#f5f5f5")
    plt.close(fig)
    buf.seek(0)
    writer.append(PdfReader(buf))

    # Append the actual curvegrid PDF pages
    writer.append(PdfReader(str(pdf_path)))

with open(OUT_PDF, "wb") as f:
    writer.write(f)

print(f"\nSaved: {OUT_PDF}")
