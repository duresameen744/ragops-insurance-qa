import glob
import os

import fitz  # pymupdf

for path in sorted(glob.glob("/pdfs/*.pdf")):
    doc = fitz.open(path)
    pages = len(doc)
    chars = [len(p.get_text().strip()) for p in doc]
    empty = sum(1 for c in chars if c < 50)
    print("=" * 70)
    print(os.path.basename(path))
    print(f"  pages={pages}  total_chars={sum(chars)}  avg/page={sum(chars)//max(pages,1)}  near-empty pages={empty}")
    print("  encrypted:", doc.is_encrypted)
    first = doc[0].get_text().strip().replace("\n", " ")[:300]
    print("  page 1 starts:", first)