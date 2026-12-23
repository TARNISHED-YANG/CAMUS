import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(parent):
    from docx.oxml.ns import qn

    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn('w:p'):
            yield Paragraph(child, parent)
        elif child.tag == qn('w:tbl'):
            yield Table(child, parent)


doc = Document(sys.argv[1])
out = []
for block in iter_block_items(doc):
    if isinstance(block, Paragraph):
        t = block.text.strip()
        if t:
            out.append(f"[{block.style.name}] {t}")
    else:
        out.append("[TABLE]")
        for row in block.rows:
            cells = []
            for c in row.cells:
                cells.append(" ".join(p.text.strip() for p in c.paragraphs if p.text.strip()))
            out.append(" | ".join(cells))
        out.append("[/TABLE]")
print("\n".join(out))
