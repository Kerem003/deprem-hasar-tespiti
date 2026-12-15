"""python-docx ile rapor yazmak için küçük yardımcılar (başlık, paragraf, tablo, şekil, alan kodları)."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Calibri"
TEXT = RGBColor(0x19, 0x19, 0x19)
ACCENT = RGBColor(0x1B, 0x4F, 0x8C)


class Rapor:
    def __init__(self):
        self.doc = Document()
        self.n_fig = 0
        self.n_tab = 0
        s = self.doc.sections[0]
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        s.top_margin = s.bottom_margin = Cm(2.5)
        s.left_margin = s.right_margin = Cm(2.5)
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name = FONT
        normal.font.size = Pt(11)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = normal.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15
        for name, size, before, after in (("Heading 1", 16, 18, 8), ("Heading 2", 13, 12, 6), ("Heading 3", 11.5, 10, 4)):
            h = st[name]
            h.font.name = FONT
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = ACCENT
            h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
            rf = h.element.rPr.rFonts
            for k in ("w:ascii", "w:hAnsi", "w:cs"):
                rf.set(qn(k), FONT)
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(after)
            h.paragraph_format.keep_with_next = True
        cap = st["Caption"]
        cap.font.name = FONT
        cap.font.size = Pt(9.5)
        cap.font.italic = True
        cap.font.bold = False
        cap.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
        self._footer_page_number()

    # ---------------------------------------------------------------- temel
    def h1(self, t):
        return self.doc.add_heading(t, level=1)

    def h2(self, t):
        return self.doc.add_heading(t, level=2)

    def h3(self, t):
        return self.doc.add_heading(t, level=3)

    def p(self, *parts, align=None, size=None, after=None, italic=False):
        """parts: düz metin ya da ("metin", "b"/"i"/"bi") demetleri."""
        para = self.doc.add_paragraph()
        for part in parts:
            text, fmt = (part, "") if isinstance(part, str) else part
            r = para.add_run(text)
            r.bold = "b" in fmt
            r.italic = ("i" in fmt) or italic
            if size:
                r.font.size = Pt(size)
        if align == "center":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "justify" or align is None:
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if after is not None:
            para.paragraph_format.space_after = Pt(after)
        return para

    def _restart_num(self, style):
        """Stilin numaralandırmasını 1'den yeniden başlatan yeni bir w:num oluşturur ve numId'sini döndürür."""
        numbering = self.doc.part.numbering_part.element
        num_id = self.doc.styles[style].element.pPr.numPr.numId.val
        abs_id = numbering.num_having_numId(num_id).abstractNumId.val
        new = numbering.add_num(abs_id)
        new.add_lvlOverride(ilvl=0).add_startOverride(1)
        return new.numId

    def bullets(self, items, style="List Bullet"):
        num_id = self._restart_num(style) if style == "List Number" else None
        for it in items:
            para = self.doc.add_paragraph(style=style)
            if num_id is not None:
                numPr = para._p.get_or_add_pPr().get_or_add_numPr()
                numPr.get_or_add_ilvl().val = 0
                numPr.get_or_add_numId().val = num_id
            parts = it if isinstance(it, (list, tuple)) else [it]
            for part in parts:
                text, fmt = (part, "") if isinstance(part, str) else part
                r = para.add_run(text)
                r.bold = "b" in fmt
                r.italic = "i" in fmt
            para.paragraph_format.space_after = Pt(3)
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def numbered(self, items):
        self.bullets(items, style="List Number")

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------------------------------------------------------- şekil / tablo
    def figure(self, path, caption, width_cm=16):
        self.n_fig += 1
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(path, width=Cm(width_cm))
        c = self.doc.add_paragraph(style="Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(f"Şekil {self.n_fig}. ")
        r.bold = True
        c.add_run(caption)
        c.paragraph_format.space_after = Pt(10)
        return self.n_fig

    def table(self, header, rows, caption, widths_cm=None, font_size=9.5, bold_rows=(), align_right_from=1):
        self.n_tab += 1
        c = self.doc.add_paragraph(style="Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.keep_with_next = True
        r = c.add_run(f"Tablo {self.n_tab}. ")
        r.bold = True
        c.add_run(caption)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header] + list(rows)):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                para = cell.paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1.0
                run = para.add_run(str(val))
                run.font.size = Pt(font_size)
                run.bold = (i == 0) or (i - 1 in bold_rows)
                if j >= align_right_from and i > 0:
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if i == 0:
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    self._shade(cell, "DCE6F2")
                if widths_cm:
                    cell.width = Cm(widths_cm[j])
        # başlık satırı her sayfada tekrar etsin
        trPr = t.rows[0]._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        trPr.append(el)
        after = self.doc.add_paragraph()
        after.paragraph_format.space_after = Pt(4)
        return self.n_tab

    @staticmethod
    def _shade(cell, hex_fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_fill)
        tcPr.append(shd)

    # ---------------------------------------------------------------- alan kodları
    def _field(self, paragraph, instr):
        r = paragraph.add_run()
        b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
        i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr
        s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
        t = OxmlElement("w:t"); t.text = "1"
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
        for x in (b, i, s, t, e):
            r._r.append(x)

    def _footer_page_number(self):
        f = self.doc.sections[0].footer.paragraphs[0]
        f.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(f, "PAGE")

    def toc(self):
        para = self.doc.add_paragraph()
        self._field(para, 'TOC \\o "1-2" \\h \\z \\u')

    def save(self, path):
        self.doc.save(path)
