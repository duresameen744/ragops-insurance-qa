import sys
import pymupdf

path, page = sys.argv[1], int(sys.argv[2])
doc = pymupdf.open(path)
print(doc[page - 1].get_text()[:2500])