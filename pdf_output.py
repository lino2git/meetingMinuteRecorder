"""
PDF 輸出模組：把逐字稿或會議記錄排版成 A4 PDF。

概念：
  - 呼叫端只提供標題與（小標, 內文）區段清單，不需了解排版細節
  - 使用 reportlab 內建繁中字型 MSung-Light；以 # 開頭的行視為小標
"""
from pathlib import Path
from xml.sax.saxutils import escape
from ui import print

# 依標題與區段清單產生 PDF
def make_pdf(path: Path, title: str, sections) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    pdfmetrics.registerFont(UnicodeCIDFont("MSung-Light"))  # 內建繁中字型
    h1 = ParagraphStyle("h1", fontName="MSung-Light", fontSize=18, leading=26, spaceAfter=10)
    h2 = ParagraphStyle("h2", fontName="MSung-Light", fontSize=13, leading=20, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("body", fontName="MSung-Light", fontSize=10.5, leading=17)

    story = [Paragraph(escape(title), h1)]
    for heading, text in sections:
        if heading:
            story.append(Paragraph(escape(heading), h2))
        for line in text.split("\n"):
            if line.lstrip().startswith("#"):
                story.append(Paragraph(escape(line.lstrip("# ").strip()) or "&nbsp;", h2))
            else:
                story.append(Paragraph(escape(line) or "&nbsp;", body))
        story.append(Spacer(1, 6))
    SimpleDocTemplate(str(path), pagesize=A4, title=title).build(story)
    print(f"📄 PDF：{path}")

