"""
P1/W2/(a)-prep: Extract raw text from BC3/COLO/PROSTATE protocol PDFs.
Output saved as .txt for selective reading + downstream LLM-ready summary.
"""
import os, sys
from pathlib import Path

OUT_DIR = Path(r"data_unification/protocol_text")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PDFS = {
    "BC3": r"data/pds_raw/BC3/AllProvidedFiles_118/sanofi_xrp6976_tax_gma_301_study_protocol.pdf",
    "COLO": r"data/pds_raw/COLO/AllProvidedFiles_131/Sanofi_AVE0005_EFC10262_protocol.pdf",
    "PROSTATE": r"data/pds_raw/PROSTATE/Sanofi Study Protocol Tropic.pdf",
}

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader  # fallback


def extract(label: str, pdf_path: str):
    print(f"\n=== {label}: {pdf_path} ===")
    if not os.path.exists(pdf_path):
        print(f"  MISSING: {pdf_path}")
        return
    reader = PdfReader(pdf_path)
    n_pages = len(reader.pages)
    print(f"  pages: {n_pages}")
    out_file = OUT_DIR / f"{label}_protocol_text.txt"
    with open(out_file, "w", encoding="utf-8") as fout:
        fout.write(f"# {label} protocol text dump\n")
        fout.write(f"# source: {pdf_path}\n")
        fout.write(f"# total pages: {n_pages}\n\n")
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as e:
                text = f"[EXTRACTION ERROR: {e}]"
            fout.write(f"\n========== PAGE {i+1} ==========\n")
            fout.write(text)
            fout.write("\n")
    size_kb = out_file.stat().st_size // 1024
    print(f"  written: {out_file} ({size_kb} KB)")


def main():
    for label, path in PDFS.items():
        extract(label, path)
    print("\nAll done.")


if __name__ == "__main__":
    main()
