"""Build the research paper as a Word file in the journal's template (Paper_Format.pdf):
single column, Times New Roman, title 24 pt, subtitle 14 pt italic, numbered small-caps headings,
bold abstract, rule under the index terms, references in 10 pt with hanging indent, no page numbers.

    python paper/build_radius_docx.py

Writes paper/Perceptrons_ResearchPaper_Journal.docx. The text and numbers are those of the final
paper (build_short_paper.py); only the layout follows the template.
"""
import html as htmlmod
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_full_paper as F  # noqa: E402
import build_short_paper as S  # noqa: E402
import layout  # noqa: E402
from ref_links import REF_URLS  # noqa: E402

OUT = HERE / "Perceptrons_ResearchPaper_Journal.docx"
FONT = "Times New Roman"
BODY = 10
BLUE = RGBColor(0x0B, 0x50, 0xC4)

TITLE = "An Explainable System for Screening Images, Videos and Documents"
SUBTITLE = "Requirements, Design and Cross-Generator Detection"
AUTHORS = ["Dr. Gayatri Bhandari", "Pawan Singh Bhandari", "Rahul H. Bramhankar", "Bhoomi Kushwah"]
DESIGNATIONS = [("1", "Project Guide and Head of Department"), ("2,3,4", "B.E. Students")]
DEPARTMENT = "Department of Computer Engineering"
ORGANISATION = "JSPM’s Bhivarabai Sawant Institute of Technology and Research, Wagholi, Pune, India"
EMAILS = ["email of author 1", "email of author 2", "email of author 3", "email of author 4"]   # to be filled in
ACK = ("The authors thank the Department of Computer Engineering of JSPM’s Bhivarabai Sawant Institute of Technology and Research, "
       "Wagholi, Pune, and the Principal, Dr. N. N. Ghuge, for their support and for the facilities provided for this project.")

# Template: give all authors' names unless there are six or more (only these two references had fewer than six).
REF_FIX = {
    "rombach": "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, &ldquo;High-resolution image synthesis with latent diffusion models,&rdquo; in <i>Proc. CVPR</i>, 2022, pp. 10684&ndash;10695.",
    "wang": "S.-Y. Wang, O. Wang, R. Zhang, A. Owens, and A. A. Efros, &ldquo;CNN-generated images are surprisingly easy to spot... for now,&rdquo; in <i>Proc. CVPR</i>, 2020, pp. 8695&ndash;8704.",
}


# ------------------------------------------------------------------ small helpers
def set_font(run, size=BODY, bold=None, italic=None, small_caps=False, name=FONT):
    run.font.name = name
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if small_caps:
        run.font.small_caps = True
    return run


def fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, first=None, left=None, hanging=None, keep_next=False):
    pf = p.paragraph_format
    p.alignment = align
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = 1.0
    if first is not None:
        pf.first_line_indent = Cm(first)
    if left is not None:
        pf.left_indent = Cm(left)
    if hanging is not None:
        pf.left_indent = Cm(hanging)
        pf.first_line_indent = Cm(-hanging)
    pf.keep_with_next = keep_next
    return p


def add_runs(p, runs, size=BODY, base_bold=False, base_italic=False, color=None):
    for text, b, i, sup, sub in runs:
        if not text:
            continue
        r = set_font(p.add_run(text), size, bold=base_bold or b, italic=base_italic ^ i if base_italic else i)
        if sup:
            r.font.superscript = True
        if sub:
            r.font.subscript = True
        if color is not None:
            r.font.color.rgb = color


def bottom_rule(p):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "4"), ("w:color", "000000")):
        b.set(qn(k), v)
    bdr.append(b)
    pPr.append(bdr)


def cell_borders(cell, top=True, bottom=True, left=True, right=True, sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side, on in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single" if on else "nil")
        if on:
            e.set(qn("w:sz"), sz)
            e.set(qn("w:color"), "000000")
        borders.append(e)
    tcPr.append(borders)


def add_hyperlink(p, text, url, size, italic=False):
    part = p.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(k), FONT)
    rpr.append(fonts)
    col = OxmlElement("w:color")
    col.set(qn("w:val"), "0B50C4")
    rpr.append(col)
    if italic:
        rpr.append(OxmlElement("w:i"))
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    r.append(t)
    h.append(r)
    p._p.append(h)


# ------------------------------------------------------------------ HTML of the paper -> blocks of runs
class Blocks(HTMLParser):
    """Turns the paper's simple HTML into [(kind, runs)], kind = h2, h3, p or marker; runs = (text, b, i, sup, sub)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.cur, self.kind = [], None, None
        self.b = self.i = self.sup = self.sub = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("h2", "h3", "p"):
            self.kind, self.cur = tag, []
        elif tag == "b":
            self.b += 1
        elif tag == "i":
            self.i += 1
        elif tag == "sup":
            self.sup += 1
        elif tag == "sub":
            self.sub += 1
        elif tag == "br" and self.cur is not None:
            self.cur.append(("\n", 0, 0, 0, 0))

    def handle_endtag(self, tag):
        if tag in ("h2", "h3", "p") and self.cur is not None:
            self.out.append((self.kind, self.cur))
            self.cur = None
        elif tag == "b":
            self.b -= 1
        elif tag == "i":
            self.i -= 1
        elif tag == "sup":
            self.sup -= 1
        elif tag == "sub":
            self.sub -= 1

    def handle_data(self, data):
        if self.cur is None:
            for m in re.findall(r"@@(\w+)@@", data):
                self.out.append(("marker", m))
            return
        data = re.sub(r"\s+", " ", data)
        self.cur.append((data, self.b > 0, self.i > 0, self.sup > 0, self.sub > 0))


def parse(html_text):
    p = Blocks()
    p.feed(html_text)
    out = []
    for kind, runs in p.out:                    # trim spaces at the ends of each paragraph
        if kind != "marker" and runs:
            runs = list(runs)
            runs[0] = (runs[0][0].lstrip(),) + runs[0][1:]
            runs[-1] = (runs[-1][0].rstrip(),) + runs[-1][1:]
        out.append((kind, runs))
    return out


def plain(html_text):
    return htmlmod.unescape(re.sub(r"<[^>]+>", "", html_text))


# ------------------------------------------------------------------ document parts
def caption(doc, label, text, above):
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=4 if above else 3, after=3 if above else 8, keep_next=above)
    set_font(p.add_run(label + " "), 9, bold=False)
    set_font(p.add_run(text), 9)
    return p


def figure(doc, image, width_cm, label, text):
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=6, after=0, keep_next=True)
    p.add_run().add_picture(str(HERE / "figures" / image), width=Cm(width_cm))
    caption(doc, label, text, above=False)


def boxed(doc, heading, lines, rules_only=False):
    """One-cell table: a box around the requirement list, or rules above and below for the algorithm."""
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    cell_borders(c, left=not rules_only, right=not rules_only)
    first = True
    if heading:
        p = c.paragraphs[0]
        fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=2, after=3)
        set_font(p.add_run(heading), 9.5, bold=True)
        if rules_only:
            bottom_rule(p)
        first = False
    for runs in lines:
        p = c.paragraphs[0] if first else c.add_paragraph()
        first = False
        fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=2, hanging=1.0)
        add_runs(p, runs, 9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def results_table(doc):
    rows = [("Test images", "AUC", "Caught")] + [tuple(plain(x) for x in r) for r in S._rows]
    t = doc.add_table(rows=len(rows), cols=3)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.rows[i].cells[j]
            c.width = Cm([7.5, 2.4, 2.4][j])
            cell_borders(c)
            p = c.paragraphs[0]
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER, before=1, after=1)
            set_font(p.add_run(val), 9.5, bold=(i == 0))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def req_lines():
    out = []
    for m in re.finditer(r'<p><span class="id">(\w+)</span>(.*?)</p>', S.T_REQ, re.S):
        out.append([(m.group(1) + " ", True, False, False, False)] + parse("<p>" + m.group(2).strip() + "</p>")[0][1])
    return out


def alg_lines():
    out = []
    for m in re.finditer(r'<p><span class="n">(\d)</span>(.*?)</p>', S.T_ALG, re.S):
        out.append([(m.group(1) + " ", True, False, False, False)] + parse("<p>" + m.group(2).replace("&nbsp;", " ").strip() + "</p>")[0][1])
    return out


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.0)
    sec.left_margin = sec.right_margin = Cm(1.6)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(BODY)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.line_spacing = 1.0

    # ---- title block
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=8, after=16)
    set_font(p.add_run(TITLE), 24)
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=8, after=16)
    set_font(p.add_run(SUBTITLE), 14, italic=True)

    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=3)
    for k, name in enumerate(AUTHORS, start=1):
        set_font(p.add_run(str(k)), 12).font.superscript = True
        set_font(p.add_run(name + (", " if k < len(AUTHORS) else "")), 12)
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=1)
    for k, (sup, d) in enumerate(DESIGNATIONS):
        set_font(p.add_run(sup), 10).font.superscript = True
        set_font(p.add_run(d + (", " if k < len(DESIGNATIONS) - 1 else "")), 10)
    for line in (DEPARTMENT + ",", ORGANISATION):
        p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=1)
        set_font(p.add_run("1,2,3,4"), 10).font.superscript = True
        set_font(p.add_run(line), 10)
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=12)
    for k, e in enumerate(EMAILS, start=1):
        set_font(p.add_run(str(k)), 10, name="Courier New").font.superscript = True
        r = set_font(p.add_run(e), 10, name="Courier New")
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if k < len(EMAILS):
            set_font(p.add_run(", "), 10, name="Courier New")

    # ---- abstract and index terms (no symbols in the abstract: % written as "percent")
    abstract = plain(S.ABSTRACT).replace("%", " percent")
    p = fmt(doc.add_paragraph(), after=8)
    set_font(p.add_run("Abstract—"), BODY, bold=True, italic=True)
    set_font(p.add_run(abstract), BODY, bold=True)
    p = fmt(doc.add_paragraph(), after=10)
    set_font(p.add_run("Index Terms—"), BODY, bold=True, italic=True)
    kw = S.KEYWORDS[0].upper() + S.KEYWORDS[1:] + "."
    set_font(p.add_run(kw), BODY, bold=True)
    bottom_rule(p)

    # ---- body
    html_text, order = layout.number_citations(S.body(True), F.REFS)
    html_text = html_text.replace("Table I", "Table 1")
    blocks = parse(html_text)
    section = None
    for kind, runs in blocks:
        if kind == "h2":
            text = "".join(r[0] for r in runs)
            num, title = text.split(". ", 1)
            section = num
            p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, before=10, after=4, keep_next=True)
            set_font(p.add_run(num + ". "), BODY, bold=True)
            set_font(p.add_run(title), BODY, bold=True, small_caps=True)
        elif kind == "h3":
            text = "".join(r[0] for r in runs)
            text = re.sub(r"^[A-D]\. ", "", text)          # template: no letters before second-level heads
            p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, before=6, after=2, keep_next=True)
            set_font(p.add_run(text), BODY, bold=True, italic=True)
            if text.startswith("Document analyser"):
                section = "V.C"
        elif kind == "p":
            p = fmt(doc.add_paragraph(), first=0.5, after=2)
            add_runs(p, runs)
            if section == "IV" and "Fig. 1 shows" in runs[0][0]:
                figure(doc, "fig_arch_bw.png", 15.5, "Fig. 1.", "Layered architecture. Solid boxes are implemented; dashed boxes are designed.")
            if section == "V.C":
                figure(doc, "fig_vd_plain.png", 16.5, "Fig. 2.", "Designed pipelines: (a) video, (b) document (ELA = error-level analysis, SRM = noise residual, DCT = frequency features).")
                section = "V.C done"
        elif kind == "marker":
            if runs == "TREQ":
                caption(doc, "", "Requirements (summarised from the SRS)", above=True)
                boxed(doc, None, req_lines())
            elif runs == "TALG":
                boxed(doc, "Algorithm 1 Screening procedure", alg_lines(), rules_only=True)
            elif runs == "FCM":
                cm = S.CM
                figure(doc, "fig_cm_roc.png", 15.0, "Fig. 3.",
                       f"Image analyser on the held-out test split (clean files, threshold 0.5): confusion matrix and ROC curve for "
                       f"{cm['n_real']:,} real and {cm['n_fake']:,} AI images from unseen generators.")
            elif runs == "TRES":
                cap = plain(S.BLOCKS["TRES"].split("</p>")[0]).replace("TABLE I. ", "")
                caption(doc, "Table 1", cap, above=True)
                results_table(doc)

    # ---- acknowledgment and references
    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, before=10, after=4, keep_next=True)
    set_font(p.add_run("XI. "), BODY, bold=True)
    set_font(p.add_run("Acknowledgment"), BODY, bold=True, small_caps=True)
    p = fmt(doc.add_paragraph(), first=0.5, after=2)
    set_font(p.add_run(ACK), BODY)

    p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, before=10, after=4, keep_next=True)
    set_font(p.add_run("References"), BODY, bold=True, small_caps=True)
    for n, key in enumerate(order, start=1):
        ref_html = REF_FIX.get(key, F.REFS[key])
        p = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, after=2, hanging=0.8)
        set_font(p.add_run(f"[{n}]\t"), BODY)
        for text, b, i, sup, sub in parse("<p>" + ref_html + "</p>")[0][1]:
            add_hyperlink(p, text, REF_URLS[key], BODY, italic=i)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))

    props = doc.core_properties
    props.title, props.author, props.comments, props.keywords = TITLE, "The Perceptrons", "", ""
    doc.save(str(OUT))
    words = len(re.sub(r"<[^>]+>", " ", html_text).split()) + len(abstract.split())
    print("saved", OUT, "| references:", len(order), "| about", words, "words in abstract and body")


if __name__ == "__main__":
    build()
