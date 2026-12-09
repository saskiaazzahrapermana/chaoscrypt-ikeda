"""
laporan_pdf.py - Menyusun isi tab web menjadi satu berkas PDF (ReportLab).

Isi laporan berupa daftar blok:
    ("judul", teks) | ("teks", teks) | ("tabel", DataFrame) | ("gambar", bytes PNG) | ("halaman", None)
Font DejaVu bawaan matplotlib dipakai agar simbol (λ, →, ₁) tampil benar.
"""
import io
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape

from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

FOOTER = "UAS Fisika Komputasi - Saskia"

pdfmetrics.registerFont(TTFont("DV", font_manager.findfont("DejaVu Sans")))
pdfmetrics.registerFont(TTFont("DVB", font_manager.findfont("DejaVu Sans:bold")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")

TITLE = ParagraphStyle("title", fontName="DVB", fontSize=15, leading=20, spaceAfter=4)
HEAD = ParagraphStyle("head", fontName="DVB", fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=6)
BODY = ParagraphStyle("body", fontName="DV", fontSize=8.5, leading=12, spaceAfter=6)
CELL = ParagraphStyle("cell", fontName="DV", fontSize=7, leading=9)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DVB")


def _table(df, width):
    rows = [[str(c) for c in df.columns]] + [[str(v) for v in r] for r in df.itertuples(index=False)]
    # lebar minimum = kata terpanjang tiap kolom (angka tidak terpotong), sisanya dibagi rata sesuai isi
    n = len(rows[0])
    minim = [max(pdfmetrics.stringWidth(w, "DVB" if k == 0 else "DV", 7)
                 for k, r in enumerate(rows) for w in (r[i].split() or [""])) + 7 for i in range(n)]
    penuh = [min(max(pdfmetrics.stringWidth(r[i], "DVB", 7) for r in rows) + 7, 160) for i in range(n)]
    sisa = width - sum(minim)
    if sisa >= 0:
        butuh = [max(p - m, 1) for p, m in zip(penuh, minim)]
        widths = [m + sisa * b / sum(butuh) for m, b in zip(minim, butuh)]
    else:
        widths = [width * m / sum(minim) for m in minim]
    data = [[Paragraph(escape(v), CELLB if i == 0 else CELL) for v in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd4ea")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9ebf6")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _picture(png, width, max_height=200 * mm):
    w, h = ImageReader(io.BytesIO(png)).getSize()
    scale = min(width / w, max_height / h)
    return Image(io.BytesIO(png), width=w * scale, height=h * scale)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7)
    canvas.setFillColor(colors.grey)
    canvas.drawString(doc.leftMargin, 8 * mm, FOOTER)
    canvas.drawRightString(A4[0] - doc.rightMargin, 8 * mm, f"Halaman {doc.page}")
    canvas.restoreState()


def buat_pdf(judul, info, blok):
    """Kembalikan bytes PDF. info = daftar baris keterangan di bawah judul."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=judul, author="Saskia Azzahra Permana",
                            leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=15 * mm)
    now = datetime.now(timezone(timedelta(hours=7))).strftime("%d-%m-%Y %H:%M WIB")
    story = [Paragraph(escape(judul), TITLE),
             Paragraph("Saskia Azzahra Permana (1247030012)", BODY)]
    story += [Paragraph(escape(s), BODY) for s in info + [f"Dibuat: {now}"]]
    for jenis, isi in blok:
        if jenis == "judul":
            story += [CondPageBreak(45 * mm), Paragraph(escape(isi), HEAD)]
        elif jenis == "teks":
            story.append(Paragraph(escape(isi), BODY))
        elif jenis == "tabel":
            story += [_table(isi, doc.width), Spacer(1, 6)]
        elif jenis == "gambar":
            story += [_picture(isi, doc.width), Spacer(1, 6)]
        elif jenis == "halaman":
            story.append(PageBreak())
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
