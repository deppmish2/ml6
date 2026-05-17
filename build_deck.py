"""Build ml6_challenge_presentation.pptx.

This version is optimized for the ML6 interview brief:
- show AI/ML thinking across both use cases
- demonstrate software/cloud and product judgment
- keep the narrative client-facing and easy to present in 25 minutes
"""

from pathlib import Path
from shutil import move
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "deck_assets"
OUT_PATH = BASE_DIR / "ml6_challenge_presentation.pptx"

DARK = RGBColor(0x10, 0x1B, 0x3D)
ACCENT = RGBColor(0xFF, 0x7A, 0x00)
TEAL = RGBColor(0x1E, 0x9B, 0xB0)
LIGHT_BG = RGBColor(0xF6, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0x55, 0x5B, 0x70)
MUTED = RGBColor(0x7B, 0x84, 0x9B)
BORDER = RGBColor(0xD7, 0xDE, 0xEC)
SOFT_BLUE = RGBColor(0xEA, 0xF1, 0xFB)
SOFT_ORANGE = RGBColor(0xFF, 0xEF, 0xE1)
SOFT_GREEN = RGBColor(0xE8, 0xF5, 0xEC)
SOFT_TEAL = RGBColor(0xE7, 0xF7, 0xF9)
SOFT_RED = RGBColor(0xFB, 0xE8, 0xE9)
SOFT_YELLOW = RGBColor(0xFE, 0xF6, 0xD9)
CODE_BG = RGBColor(0x18, 0x21, 0x35)
CODE_FG = RGBColor(0xE8, 0xEE, 0xF7)

PML_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"

ET.register_namespace("a", "http://schemas.openxmlformats.org/drawingml/2006/main")
ET.register_namespace("p", PML_NS)
ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


def asset_path(name: str) -> str:
    return str(ASSET_DIR / name)


def fix_keynote_slide_size_metadata(pptx_path: Path) -> None:
    """Make a python-pptx output importable in Keynote on macOS.

    Two fixes:
    1. Align `<p:sldSz type=...>` with the actual cx/cy. python-pptx leaves the
       type at `screen4x3` even when width/height encode 16:9. PowerPoint
       tolerates the mismatch; Keynote rejects the file as invalid.
    2. Strip the printerSettings part. python-pptx's default template ships a
       binary `ppt/printerSettings/printerSettings1.bin` and a `Default
       Extension="bin"` content-type entry. Keynote rejects files referencing
       this opaque binary part it doesn't understand.
    """
    import re

    relationships_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    notes_master_rel_type = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster"
    )

    with ZipFile(pptx_path, "r") as source_zip:
        rels_text = source_zip.read("ppt/_rels/presentation.xml.rels").decode("utf-8")
        rels_root = ET.fromstring(rels_text)
        notes_master_rid = None
        for rel in rels_root.findall(f"{{{relationships_ns}}}Relationship"):
            if rel.attrib.get("Type") == notes_master_rel_type:
                notes_master_rid = rel.attrib.get("Id")
                break

        root = ET.fromstring(source_zip.read("ppt/presentation.xml"))
        slide_size = root.find(f"{{{PML_NS}}}sldSz")

        if slide_size is not None:
            width = int(slide_size.attrib["cx"])
            height = int(slide_size.attrib["cy"])
            ratio = width / height
            if abs(ratio - (16 / 9)) < 0.02:
                slide_size.attrib["type"] = "screen16x9"
            elif abs(ratio - (16 / 10)) < 0.02:
                slide_size.attrib["type"] = "screen16x10"
            elif abs(ratio - (4 / 3)) < 0.02:
                slide_size.attrib["type"] = "screen4x3"
            else:
                slide_size.attrib["type"] = "custom"

        if (
            notes_master_rid is not None
            and root.find(f"{{{PML_NS}}}notesMasterIdLst") is None
        ):
            notes_id_lst = ET.Element(f"{{{PML_NS}}}notesMasterIdLst")
            notes_id = ET.SubElement(notes_id_lst, f"{{{PML_NS}}}notesMasterId")
            notes_id.attrib[f"{{{r_ns}}}id"] = notes_master_rid
            sld_id_lst = root.find(f"{{{PML_NS}}}sldIdLst")
            if sld_id_lst is not None:
                insert_at = list(root).index(sld_id_lst)
                root.insert(insert_at, notes_id_lst)
            else:
                root.append(notes_id_lst)

        updated_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)

        with NamedTemporaryFile(suffix=".pptx", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)

        with ZipFile(tmp_path, "w", compression=ZIP_DEFLATED) as target_zip:
            for zip_info in source_zip.infolist():
                name = zip_info.filename
                if name.startswith("ppt/printerSettings/"):
                    continue
                if name == "ppt/presentation.xml":
                    payload = updated_xml
                elif name == "[Content_Types].xml":
                    text = source_zip.read(name).decode("utf-8")
                    text = re.sub(r'<Default Extension="bin"[^>]*/>', "", text)
                    payload = text.encode("utf-8")
                elif name == "ppt/_rels/presentation.xml.rels":
                    text = source_zip.read(name).decode("utf-8")
                    text = re.sub(
                        r'<Relationship[^>]*printerSettings[^>]*/>',
                        "",
                        text,
                    )
                    payload = text.encode("utf-8")
                else:
                    payload = source_zip.read(name)
                target_zip.writestr(zip_info, payload)

    move(tmp_path, pptx_path)


def add_footer(slide, page_num: int, total: int, prs):
    left = Inches(0.3)
    top = prs.slide_height - Inches(0.38)
    width = prs.slide_width - Inches(0.6)
    height = Inches(0.22)
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = f"ML6 Senior ML Engineer Challenge | {page_num}/{total}"
    run.font.size = Pt(9)
    run.font.color.rgb = GREY


def fill_background(slide, color, prs):
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)
    return bg


def add_title(slide, text, prs, color=DARK, size=30, top=Inches(0.35)):
    box = slide.shapes.add_textbox(
        Inches(0.5), top, prs.slide_width - Inches(1.0), Inches(0.7)
    )
    tf = box.text_frame
    tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = color
    return box


def add_accent_bar(slide, prs):
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.02), Inches(0.58), Inches(0.07)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    return bar


def add_text(
    slide,
    text,
    left,
    top,
    width,
    height,
    size=14,
    color=DARK,
    bold=False,
    align=None,
):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    return box


def add_bullets(
    slide,
    items,
    prs,
    left=Inches(0.55),
    top=Inches(1.3),
    width=None,
    height=None,
    size=16,
    color=DARK,
    line_spacing=1.15,
):
    if width is None:
        width = prs.slide_width - Inches(1.1)
    if height is None:
        height = prs.slide_height - top - Inches(0.6)
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            level, text = item
        else:
            level, text = 0, item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.line_spacing = line_spacing
        prefix = "- " if level == 0 else "  * "
        run = p.add_run()
        run.text = prefix + text
        run.font.size = Pt(size - level * 1.5)
        run.font.color.rgb = color if level == 0 else GREY
    return box


def add_code(slide, code, left, top, width, height, size=11):
    bg = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = CODE_BG
    bg.line.fill.background()
    box = slide.shapes.add_textbox(
        left + Inches(0.15), top + Inches(0.1), width - Inches(0.3), height - Inches(0.2)
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    for i, ln in enumerate(code.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.0
        run = p.add_run()
        run.text = ln if ln else " "
        run.font.name = "Menlo"
        run.font.size = Pt(size)
        run.font.color.rgb = CODE_FG
    return bg


def add_callout(slide, text, left, top, width, height, color=TEAL):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = color
    rect.line.fill.background()
    tf = rect.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.15)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.08)
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.color.rgb = WHITE
    return rect


def add_image(slide, path, left, top, width=None, height=None):
    if width is not None and height is not None:
        slide.shapes.add_picture(path, left, top, width=width, height=height)
    elif width is not None:
        slide.shapes.add_picture(path, left, top, width=width)
    else:
        slide.shapes.add_picture(path, left, top)


def add_card(
    slide,
    left,
    top,
    width,
    height,
    title,
    lines,
    accent=TEAL,
    fill=LIGHT_BG,
    title_color=None,
    body_color=DARK,
    title_size=16,
    body_size=12,
):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill
    rect.line.color.rgb = accent
    rect.line.width = Pt(1.4)
    if title_color is None:
        title_color = accent
    add_text(
        slide,
        title,
        left + Inches(0.2),
        top + Inches(0.14),
        width - Inches(0.4),
        Inches(0.35),
        size=title_size,
        color=title_color,
        bold=True,
    )
    if not lines:
        return rect

    box = slide.shapes.add_textbox(
        left + Inches(0.2),
        top + Inches(0.58),
        width - Inches(0.4),
        height - Inches(0.72),
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    for i, item in enumerate(lines):
        if isinstance(item, tuple):
            level, text = item
        else:
            level, text = 0, item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.line_spacing = 1.08
        prefix = "- " if level == 0 else "  * "
        run = p.add_run()
        run.text = prefix + text
        run.font.size = Pt(body_size - level)
        run.font.color.rgb = body_color if level == 0 else GREY
    return rect


def add_metric_card(slide, left, top, width, height, value, label, accent=ACCENT, fill=WHITE):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill
    rect.line.color.rgb = accent
    rect.line.width = Pt(1.4)
    add_text(
        slide,
        value,
        left + Inches(0.08),
        top + Inches(0.14),
        width - Inches(0.16),
        Inches(0.45),
        size=24,
        color=accent,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_text(
        slide,
        label,
        left + Inches(0.12),
        top + Inches(0.72),
        width - Inches(0.24),
        Inches(0.32),
        size=11,
        color=GREY,
        align=PP_ALIGN.CENTER,
    )
    return rect


def blank_slide(prs, bg=WHITE):
    layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(layout)
    fill_background(slide, bg, prs)
    return slide


def add_divider_slide(prs, kicker, headline, subline=""):
    slide = blank_slide(prs, bg=DARK)
    add_text(slide, kicker, Inches(0.7), Inches(2.45), Inches(12), Inches(0.5), size=22, color=ACCENT, bold=True)
    add_text(slide, headline, Inches(0.7), Inches(3.0), Inches(12), Inches(1.0), size=42, color=WHITE, bold=True)
    if subline:
        add_text(slide, subline, Inches(0.7), Inches(4.25), Inches(12), Inches(0.45), size=17, color=WHITE)
    return slide


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

slides_meta = []

# Slide 1
slide = blank_slide(prs, bg=DARK)
add_text(slide, "ML6 Senior ML Engineer", Inches(0.7), Inches(1.5), Inches(12), Inches(0.7), size=44, color=ACCENT, bold=True)
add_text(slide, "Challenge PoC + ML6 delivery framing", Inches(0.7), Inches(2.25), Inches(12), Inches(0.8), size=40, color=WHITE, bold=True)
add_text(
    slide,
    "Chosen implementation: soccer video analytics. Structured to demonstrate ML depth, software judgment, and customer context.",
    Inches(0.7),
    Inches(3.5),
    Inches(11.6),
    Inches(0.8),
    size=18,
    color=WHITE,
)
bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(4.45), Inches(1.2), Inches(0.09))
bar.fill.solid()
bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background()
add_text(slide, "Deepak | Senior ML Engineer candidate", Inches(0.7), Inches(4.68), Inches(12), Inches(0.35), size=16, color=WHITE)
add_text(slide, "May 17, 2026", Inches(0.7), Inches(5.1), Inches(12), Inches(0.3), size=13, color=MUTED)
slides_meta.append("Title")

# Slide 2
slide = blank_slide(prs)
add_title(slide, "Executive summary", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "One-slide conclusion.",
    Inches(0.55),
    Inches(1.28),
    Inches(12.1),
    Inches(0.3),
    size=13,
    color=GREY,
)
add_card(
    slide,
    Inches(0.5),
    Inches(1.68),
    Inches(12.3),
    Inches(0.92),
    "Recommendation",
    [
        "Implement Use case 2 for the demo. Position Use case 1 as the next higher-value project once data and expert time are available."
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    title_color=ACCENT,
    title_size=15,
    body_size=13,
)
add_metric_card(slide, Inches(0.55), Inches(2.9), Inches(2.45), Inches(1.0), "Use case 2", "Chosen PoC", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(3.2), Inches(2.9), Inches(2.45), Inches(1.0), "Batch first", "Deployment shape", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(5.85), Inches(2.9), Inches(2.45), Inches(1.0), "Use case 1", "Project next", accent=DARK, fill=SOFT_BLUE)
add_card(
    slide,
    Inches(0.5),
    Inches(4.15),
    Inches(4.0),
    Inches(1.85),
    "What is proven today",
    [
        "A visible end-to-end PoC with annotated video, CSV, and summary artifacts.",
        "Engineering judgment improved the output on real failure cases.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(4.67),
    Inches(4.15),
    Inches(4.0),
    Inches(1.85),
    "What still needs pilot validation",
    [
        "Tracking, scene-cut handling, and stronger generalization across clips.",
        "Proof that the metric is useful in a real customer workflow.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(8.83),
    Inches(4.15),
    Inches(4.0),
    Inches(1.85),
    "Next alignment points",
    [
        "Representative clips, one success metric, and agreement to validate value in batch before live inference.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
add_callout(
    slide,
    "A strong ML6 PoC reduces technical risk and clarifies whether a real customer project should move forward.",
    Inches(0.5),
    Inches(6.18),
    Inches(12.3),
    Inches(0.55),
    color=TEAL,
)
slides_meta.append("Executive summary")

# Slide 3
slide = blank_slide(prs)
add_title(slide, "How ML6 reads any client problem: four lenses", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.45),
    Inches(6.05),
    Inches(2.15),
    "AI / ML lens",
    [
        "Choose formulations that match the supervision available, not the algorithm that sounds smartest.",
        "Prefer measurable baselines and explicit failure modes over model novelty.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(6.78),
    Inches(1.45),
    Inches(6.05),
    Inches(2.15),
    "Software / cloud lens",
    [
        "Ship reproducible artifacts, not notebook screenshots.",
        "Make the serving shape, cost surface, and monitoring story legible early.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
)
add_card(
    slide,
    Inches(0.5),
    Inches(3.95),
    Inches(6.05),
    Inches(2.15),
    "Business lens",
    [
        "Tie each model to a stakeholder, an operational workflow, and a value hypothesis.",
        "Separate a cool demo from something a customer team would actually use.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_card(
    slide,
    Inches(6.78),
    Inches(3.95),
    Inches(6.05),
    Inches(2.15),
    "Communication lens",
    [
        "Keep the story easy to present in 25 minutes.",
        "Show why this PoC, why now, what is proven, and what still needs a pilot.",
    ],
    accent=RGBColor(0x2F, 0x7A, 0x3E),
    fill=SOFT_GREEN,
    title_color=RGBColor(0x2F, 0x7A, 0x3E),
)
add_text(
    slide,
    "The deck is organized to answer these four lenses explicitly.",
    Inches(0.55),
    Inches(6.45),
    Inches(12.2),
    Inches(0.25),
    size=12,
    color=GREY,
)
slides_meta.append("ML6 framing")

# Slide 4
slide = blank_slide(prs)
add_title(slide, "Which use case should be implemented for the challenge?", prs)
add_accent_bar(slide, prs)
add_metric_card(slide, Inches(0.55), Inches(1.42), Inches(2.45), Inches(1.1), "Live demo", "Use case 2", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(3.2), Inches(1.42), Inches(2.45), Inches(1.1), "Discovery", "Use case 1", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(5.85), Inches(1.42), Inches(2.45), Inches(1.1), "Batch first", "Delivery shape", accent=DARK, fill=SOFT_BLUE)
add_card(
    slide,
    Inches(0.55),
    Inches(2.85),
    Inches(5.95),
    Inches(2.75),
    "Use case 1 - Sensors",
    [
        "High upside when the customer needs interpretable failure reasons, not just anomaly alerts.",
        "Weak labels mean the real challenge is the expert review loop and failure taxonomy.",
        "Best handled as a semi-supervised learning problem with human-in-the-loop validation.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(6.88),
    Inches(2.85),
    Inches(5.95),
    Inches(2.75),
    "Use case 2 - Soccer video",
    [
        "Immediate visual proof: people can see in seconds whether the output is useful.",
        "Shows end-to-end ML6 skills: CV, feature design, evaluation, artifacts, and production shape.",
        "Best choice for the challenge because it produces a concrete, testable PoC.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_callout(
    slide,
    "Decision: implement Use case 2 for the interview, then discuss Use case 1 as the next project where domain experts matter most.",
    Inches(0.55),
    Inches(6.1),
    Inches(12.28),
    Inches(0.55),
    color=TEAL,
)
slides_meta.append("Prioritization")

# Slide 5 - Solution overview (MECE)
slide = blank_slide(prs)
add_title(slide, "What an ML6 engagement delivers, end to end", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "Five layers, each addressed explicitly in the deep dives that follow. Nothing important falls outside one of these buckets.",
    Inches(0.55),
    Inches(1.28),
    Inches(12.1),
    Inches(0.3),
    size=13,
    color=GREY,
)
solution_layers = [
    ("Model", ["Detection, jersey embedding, team clustering, smoothing."], TEAL, SOFT_TEAL),
    ("Evaluation", ["Holdout clips, regression suite, weekly analyst review."], ACCENT, SOFT_ORANGE),
    ("Serving", ["Batch first, near real-time next, premium live last."], DARK, SOFT_BLUE),
    ("Ops", ["Registry, versioned runs, drift alerts, on-call runbook."], RGBColor(0x2F, 0x7A, 0x3E), SOFT_GREEN),
    ("Governance", ["Data rights, PII handling, responsible AI, audit trail."], RGBColor(0x9B, 0x2B, 0x2B), SOFT_RED),
]
for i, (layer_title, lines, accent, fill) in enumerate(solution_layers):
    add_card(
        slide,
        Inches(0.5 + i * 2.49),
        Inches(1.78),
        Inches(2.4),
        Inches(3.55),
        layer_title + " layer",
        lines,
        accent=accent,
        fill=fill,
        title_color=accent,
        body_size=11,
        title_size=14,
    )
add_card(
    slide,
    Inches(0.5),
    Inches(5.55),
    Inches(12.3),
    Inches(1.15),
    "SCQA in one line",
    [
        "Situation: customers want CV-driven sports insight. Complication: raw clips don't yield decision-useful metrics. Question: lowest-risk way to prove value? Answer: a batch-first, evaluable, governed PoC delivered in 12 weeks."
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=12,
    title_size=14,
)
slides_meta.append("Solution overview")

# Slide 6
slide = blank_slide(prs)
add_title(slide, "Use case 1 - what the customer is really asking", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.45),
    Inches(4.0),
    Inches(4.85),
    "Customer problem",
    [
        "Only 40 of 1,600 breakdowns have expert labels.",
        "The customer wants named failure modes for the other 1,560 events.",
        "Trust matters: a cluster is only useful if maintenance teams accept the label it gets.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(4.67),
    Inches(1.45),
    Inches(4.0),
    Inches(4.85),
    "ML approach",
    [
        "Engineer breakdown-window features across the 20 sensors.",
        "Use seeded clustering / label spreading so the 40 labels act as anchors, not afterthoughts.",
        "Run active learning on low-confidence events to improve the taxonomy quickly.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
)
add_card(
    slide,
    Inches(8.83),
    Inches(1.45),
    Inches(4.0),
    Inches(4.85),
    "Business output",
    [
        "A ranked root-cause shortlist for each breakdown.",
        "Reason-mix dashboards over time and drift detection on new events.",
        "A path to downtime reduction and faster expert triage.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_text(
    slide,
    "This is a strong ML6 project when the customer needs interpretable maintenance insight, not just a black-box prediction score.",
    Inches(0.55),
    Inches(6.45),
    Inches(12.2),
    Inches(0.3),
    size=12,
    color=GREY,
)
slides_meta.append("UC1 overview")

# Slide 6
slide = blank_slide(prs)
add_title(slide, "Use case 1 - delivery path and success metrics", prs)
add_accent_bar(slide, prs)
add_image(slide, asset_path("usecase1_sketch.png"), Inches(0.52), Inches(1.55), width=Inches(7.15))
add_card(
    slide,
    Inches(7.95),
    Inches(1.55),
    Inches(4.85),
    Inches(1.35),
    "1. Data prep",
    [
        "Window the pre-failure period and create statistical, spectral, and shape features per sensor."
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(7.95),
    Inches(3.1),
    Inches(4.85),
    Inches(1.35),
    "2. Learning loop",
    [
        "Seed clusters with expert labels, propagate labels on the graph, then send ambiguous cases back to experts."
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(7.95),
    Inches(4.65),
    Inches(4.85),
    Inches(1.55),
    "3. Success metrics",
    [
        "Macro-F1 on known labels, confidence coverage on unlabeled events, expert accept rate, and downtime-value hypothesis."
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
add_callout(
    slide,
    "Week 1 should align on failure taxonomy and evaluation policy before anyone argues about algorithms.",
    Inches(0.55),
    Inches(6.22),
    Inches(12.25),
    Inches(0.55),
    color=TEAL,
)
slides_meta.append("UC1 delivery path")

# Slide 7
slide = add_divider_slide(
    prs,
    "Chosen implementation",
    "Soccer video analytics",
    "From a raw clip to decision-ready artifacts.",
)
slides_meta.append("UC2 divider")

# Slide 8
slide = blank_slide(prs)
add_title(slide, "Use case 2 - PoC goal, outputs, and success criteria", prs)
add_accent_bar(slide, prs)
cards = [
    ("Business question", ["Count how many players per team are on screen at each moment."], TEAL, SOFT_TEAL),
    ("PoC outputs", ["Annotated video, per-frame CSV, and a summary that an analyst can use immediately."], ACCENT, SOFT_ORANGE),
    ("Why it matters to a customer", ["Pressure, shape, and density proxies that can support broadcasts, scouting, or fan products."], DARK, SOFT_BLUE),
    ("Technical success", ["Stable team counts, fewer spectator false positives, and explicit failure modes."], TEAL, SOFT_TEAL),
    ("Engineering success", ["Reproducible run, durable outputs, and automated checks around key logic."], ACCENT, SOFT_ORANGE),
    ("Commercial success", ["Enough signal to justify a tracked pilot rather than a one-off demo."], DARK, SOFT_BLUE),
]
positions = [
    (Inches(0.5), Inches(1.45)),
    (Inches(4.67), Inches(1.45)),
    (Inches(8.83), Inches(1.45)),
    (Inches(0.5), Inches(4.0)),
    (Inches(4.67), Inches(4.0)),
    (Inches(8.83), Inches(4.0)),
]
for (title, lines, accent, fill), (left, top) in zip(cards, positions):
    add_card(slide, left, top, Inches(4.0), Inches(2.1), title, lines, accent=accent, fill=fill, title_color=accent if accent != DARK else DARK, body_size=11)
slides_meta.append("UC2 criteria")

# Slide 9
slide = blank_slide(prs)
add_title(slide, "Use case 2 - a two-pass batch architecture, by design", prs)
add_accent_bar(slide, prs)
add_image(slide, asset_path("architecture.png"), Inches(0.42), Inches(1.35), width=Inches(12.45))
add_card(
    slide,
    Inches(0.5),
    Inches(5.7),
    Inches(4.0),
    Inches(0.95),
    "Design choice 1",
    ["Batch-first, two-pass pipeline: detect/featurize first, render/report second."],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(4.67),
    Inches(5.7),
    Inches(4.0),
    Inches(0.95),
    "Design choice 2",
    ["Classify teams globally across the clip to reduce per-frame label flipping."],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(8.83),
    Inches(5.7),
    Inches(4.0),
    Inches(0.95),
    "Design choice 3",
    ["Produce analyst-friendly artifacts, not just a notebook figure."],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
slides_meta.append("UC2 architecture")

# Slide - Data flow
slide = blank_slide(prs)
add_title(slide, "Use case 2 - data flow from clip to artifact", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "Where each piece is materialized, how it is retained, and what an auditor would find.",
    Inches(0.55),
    Inches(1.28),
    Inches(12.1),
    Inches(0.3),
    size=13,
    color=GREY,
)
data_flow_steps = [
    ("1. Source clip", "MP4 ingested, frames sampled @ 10 fps. Clip kept full-resolution for audit.", TEAL, SOFT_TEAL),
    ("2. Detection", "YOLOv8s, person class, conf > 0.4. Bounding boxes written with frame index.", ACCENT, SOFT_ORANGE),
    ("3. Pitch mask + filter", "HSV green mask; require detection foot-line on pitch. Removes spectators and bench.", DARK, SOFT_BLUE),
    ("4. Jersey embedding", "Central torso strip, grass pixels masked, HSV histogram per detection.", RGBColor(0x2F, 0x7A, 0x3E), SOFT_GREEN),
    ("5. Team clustering", "KMeans (k=3) fit globally across the full clip. Stable identity, no per-frame flipping.", ACCENT, SOFT_ORANGE),
    ("6. Counts + smoothing", "Per-frame team counts, centered rolling window for temporal stability.", TEAL, SOFT_TEAL),
]
for i, (step_title, body, accent, fill) in enumerate(data_flow_steps):
    row, col = divmod(i, 3)
    add_card(
        slide,
        Inches(0.5 + col * 4.17),
        Inches(1.7 + row * 1.95),
        Inches(4.0),
        Inches(1.75),
        step_title,
        [body],
        accent=accent,
        fill=fill,
        title_color=accent if accent != DARK else DARK,
        body_size=11,
        title_size=13,
    )
add_card(
    slide,
    Inches(0.5),
    Inches(5.7),
    Inches(8.3),
    Inches(1.4),
    "7. Artifacts (durable outputs)",
    [
        "annotated_video.mp4 - visual QA.   frame_stats.csv - downstream analytics.   summary.txt - fast readout.",
        "Every artifact carries the run-id and is reproducible from inputs alone.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
    title_size=13,
)
add_card(
    slide,
    Inches(8.95),
    Inches(5.7),
    Inches(3.85),
    Inches(1.4),
    "Retention",
    [
        "Clip: kept for audit.",
        "Embeddings / intermediate features: TTL 7d.",
        "Artifacts: versioned by run-id.",
    ],
    accent=RGBColor(0x9B, 0x2B, 0x2B),
    fill=SOFT_RED,
    title_color=RGBColor(0x9B, 0x2B, 0x2B),
    body_size=10,
    title_size=13,
)
slides_meta.append("UC2 data flow")

# Slide - UC2 key decisions
slide = blank_slide(prs)
add_title(slide, "Use case 2 - three engineering decisions that changed the result", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.45),
    Inches(4.0),
    Inches(4.95),
    "1. Spectator removal",
    [
        "Failure: people behind the boards were counted as players.",
        "Fix: require the detection foot-line to sit on the pitch mask.",
        "Effect: average total count dropped from 7.0 to 5.7 players per frame.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=12,
)
add_card(
    slide,
    Inches(4.67),
    Inches(1.45),
    Inches(4.0),
    Inches(4.95),
    "2. Better jersey signal",
    [
        "Failure: the original crop mixed jersey color with crowd, grass, and sky.",
        "Fix: use a central torso strip and mask grass pixels before building the histogram.",
        "Effect: same-team red jerseys stopped splitting across clusters.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=12,
)
add_card(
    slide,
    Inches(8.83),
    Inches(1.45),
    Inches(4.0),
    Inches(4.95),
    "3. Temporal stability",
    [
        "Failure: single-frame misses created visible flicker in the counts.",
        "Fix: smooth the output counts with a centered rolling window.",
        "Effect: cleaner overlays for demo use and cleaner CSV for downstream analytics.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=12,
)
slides_meta.append("UC2 key decisions")

# Slide 11
slide = blank_slide(prs)
add_title(slide, "Use case 2 - proof the PoC works", prs)
add_accent_bar(slide, prs)
add_image(slide, asset_path("sample_frame.png"), Inches(0.5), Inches(1.45), width=Inches(8.1))
add_metric_card(slide, Inches(8.95), Inches(1.55), Inches(1.8), Inches(1.0), "600", "frames", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(10.9), Inches(1.55), Inches(1.8), Inches(1.0), "60s", "clip length", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(8.95), Inches(2.75), Inches(1.8), Inches(1.0), "2.9", "avg Team A", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(10.9), Inches(2.75), Inches(1.8), Inches(1.0), "2.8", "avg Team B", accent=TEAL, fill=SOFT_TEAL)
add_card(
    slide,
    Inches(8.95),
    Inches(4.05),
    Inches(3.75),
    Inches(2.2),
    "Deliverables from one run",
    [
        "Annotated video for visual QA.",
        "frame_stats.csv for analysis and dashboarding.",
        "summary.txt for a fast readout.",
        "21 automated tests pass after fixing local weights resolution.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
slides_meta.append("UC2 proof")

# Slide - Evaluation strategy
slide = blank_slide(prs)
add_title(slide, "Use case 2 - how we know the model is good enough", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "We measure what the customer acts on, not just what is easy to log.",
    Inches(0.55),
    Inches(1.28),
    Inches(12.1),
    Inches(0.3),
    size=13,
    color=GREY,
)
add_card(
    slide,
    Inches(0.5),
    Inches(1.65),
    Inches(4.0),
    Inches(2.05),
    "Per-frame metric",
    [
        "MAE on team counts vs hand-labeled frames.",
        "Target: < 0.7 players MAE.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(4.67),
    Inches(1.65),
    Inches(4.0),
    Inches(2.05),
    "Per-clip metric",
    [
        "Mean counts, variance / second.",
        "Zero team-identity flips per clip.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(8.83),
    Inches(1.65),
    Inches(4.0),
    Inches(2.05),
    "Holdout protocol",
    [
        "3 clips from different broadcast styles.",
        "Never used in tuning. Opened only at gate reviews.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
add_card(
    slide,
    Inches(0.5),
    Inches(3.85),
    Inches(4.0),
    Inches(2.05),
    "Regression suite",
    [
        "~50 anchor frames with known ground truth.",
        "Runs on every PR. Catches silent regressions.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(4.67),
    Inches(3.85),
    Inches(4.0),
    Inches(2.05),
    "Human review loop",
    [
        "Weekly analyst spot-check.",
        "Disagreements feed back as labels.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(8.83),
    Inches(3.85),
    Inches(4.0),
    Inches(2.05),
    "Alternative considered",
    [
        "Detection box precision / recall.",
        "Rejected: doesn't capture downstream metric usefulness.",
    ],
    accent=RGBColor(0x9B, 0x2B, 0x2B),
    fill=SOFT_RED,
    title_color=RGBColor(0x9B, 0x2B, 0x2B),
    body_size=11,
)
add_callout(
    slide,
    "Quality gate to promote a model: MAE < 0.7, zero clip-level identity flips, pitch-mask precision > 90%.",
    Inches(0.5),
    Inches(6.1),
    Inches(12.3),
    Inches(0.6),
    color=TEAL,
)
slides_meta.append("UC2 evaluation")

# Slide - UC2 limits
slide = blank_slide(prs)
add_title(slide, "Use case 2 - what is good enough today, and what is not", prs)
add_accent_bar(slide, prs)
add_image(slide, asset_path("team_counts.png"), Inches(0.45), Inches(1.45), width=Inches(8.15))
add_card(
    slide,
    Inches(8.9),
    Inches(1.55),
    Inches(3.85),
    Inches(2.1),
    "Good enough for the challenge demo",
    [
        "Counts are visually plausible and close to balanced across the two teams.",
        "The spectator filter removes the most obvious false positives.",
        "Artifacts are usable by someone who did not build the model.",
    ],
    accent=RGBColor(0x2F, 0x7A, 0x3E),
    fill=SOFT_GREEN,
    title_color=RGBColor(0x2F, 0x7A, 0x3E),
    body_size=11,
)
add_card(
    slide,
    Inches(8.9),
    Inches(4.0),
    Inches(3.85),
    Inches(2.3),
    "Not yet production-grade",
    [
        "No persistent tracking across occlusions.",
        "Scene cuts can break clip-global team identity.",
        "Three visual populations is still a simplifying assumption.",
        "Pitch-color assumptions will not hold everywhere.",
    ],
    accent=RGBColor(0x9B, 0x2B, 0x2B),
    fill=SOFT_RED,
    title_color=RGBColor(0x9B, 0x2B, 0x2B),
    body_size=11,
)
slides_meta.append("UC2 limits")

# Slide 13
slide = blank_slide(prs)
add_title(slide, "From PoC to production - start with the lowest-risk deployment shape", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.6),
    Inches(4.0),
    Inches(3.45),
    "Stage 1 - Batch pilot",
    [
        "Containerized job after the match.",
        "Cheapest path to validate whether the metric changes a decision.",
        "Best first deployment context for broadcasters or clubs.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=12,
)
add_card(
    slide,
    Inches(4.67),
    Inches(1.6),
    Inches(4.0),
    Inches(3.45),
    "Stage 2 - Near real time",
    [
        "Stream detections, update counts every few seconds.",
        "Useful for live ops desks and lightweight dashboards.",
        "Needs tighter GPU and monitoring discipline.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=12,
)
add_card(
    slide,
    Inches(8.83),
    Inches(1.6),
    Inches(4.0),
    Inches(3.45),
    "Stage 3 - Premium live product",
    [
        "Low-latency overlays for broadcast graphics.",
        "Commercially attractive, operationally much stricter.",
        "Only worth it after Stage 1 proves the metric is decision-useful.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=12,
)
add_callout(
    slide,
    "MLOps surface from day 1: versioned clips, a held-out eval set, artifact logging, and drift checks on count distributions.",
    Inches(0.5),
    Inches(5.55),
    Inches(12.3),
    Inches(0.6),
    color=TEAL,
)
slides_meta.append("Production path")

# Slide - MLOps & observability
slide = blank_slide(prs)
add_title(slide, "Production-grade ops from day one, not bolted on at handover", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "Nothing exotic - the discipline of treating the PoC as the first version of a real product.",
    Inches(0.55),
    Inches(1.28),
    Inches(12.1),
    Inches(0.3),
    size=13,
    color=GREY,
)
mlops_cards = [
    ("Versioning", ["Clip ID, weights hash, config hash, code SHA per run.", "Manifest written for every output."], TEAL, SOFT_TEAL),
    ("Model registry", ["MLflow / Vertex Registry.", "Only models passing the eval gate get promoted."], ACCENT, SOFT_ORANGE),
    ("Drift detection", ["KS test on per-clip count distributions vs rolling baseline.", "Auto-flags broadcast-style shifts."], DARK, SOFT_BLUE),
    ("Latency budget", ["Batch < 0.3x real-time.", "Near real-time end-to-end < 2s."], RGBColor(0x2F, 0x7A, 0x3E), SOFT_GREEN),
    ("Alerting", ["Detection rate collapse, pitch-mask precision drop, distribution shift.", "On-call paged via PagerDuty."], ACCENT, SOFT_ORANGE),
    ("Retraining trigger", ["Fired by drift OR new broadcast style category.", "Human approval required to promote."], TEAL, SOFT_TEAL),
]
positions = [
    (Inches(0.5), Inches(1.65)),
    (Inches(4.67), Inches(1.65)),
    (Inches(8.83), Inches(1.65)),
    (Inches(0.5), Inches(4.0)),
    (Inches(4.67), Inches(4.0)),
    (Inches(8.83), Inches(4.0)),
]
for (title_text, lines, accent, fill), (left, top) in zip(mlops_cards, positions):
    add_card(
        slide,
        left,
        top,
        Inches(4.0),
        Inches(2.15),
        title_text,
        lines,
        accent=accent,
        fill=fill,
        title_color=accent if accent != DARK else DARK,
        body_size=11,
    )
add_callout(
    slide,
    "Cost note: GPU only inside the inference window. Embeddings and intermediate features stay on cached CPU storage.",
    Inches(0.5),
    Inches(6.35),
    Inches(12.3),
    Inches(0.55),
    color=TEAL,
)
slides_meta.append("MLOps & observability")

# Slide - Security & governance
slide = blank_slide(prs)
add_title(slide, "Governance, security, and responsible AI", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "Governance is part of the MVP, not phase three. Procurement, legal, and compliance review will happen.",
    Inches(0.55),
    Inches(1.28),
    Inches(12.1),
    Inches(0.3),
    size=13,
    color=GREY,
)
gov_cards = [
    ("Data rights", ["Clip licensing tracked per source.", "Written agreement before any pilot."], DARK, SOFT_BLUE),
    ("PII handling", ["Crowd faces are detected.", "Blur in any external artifact; never persisted unblurred."], RGBColor(0x9B, 0x2B, 0x2B), SOFT_RED),
    ("Responsible AI", ["System informs, does not decide.", "Confidence shown; failure modes published in model card."], TEAL, SOFT_TEAL),
    ("Audit trail", ["Every artifact carries run-id.", "Run-id resolves to model + config + input clip."], ACCENT, SOFT_ORANGE),
    ("Access control", ["Customer-scoped buckets.", "IAM roles, no shared service-account keys."], RGBColor(0x2F, 0x7A, 0x3E), SOFT_GREEN),
    ("Model card", ["Tracked failures: kit similarity, scene cuts, non-green surfaces.", "Published with each release."], DARK, SOFT_BLUE),
]
for (title_text, lines, accent, fill), (left, top) in zip(gov_cards, positions):
    add_card(
        slide,
        left,
        top,
        Inches(4.0),
        Inches(2.15),
        title_text,
        lines,
        accent=accent,
        fill=fill,
        title_color=accent if accent != DARK else DARK,
        body_size=11,
    )
add_callout(
    slide,
    "This is what makes a PoC defensible when it is reviewed by procurement, legal, or compliance.",
    Inches(0.5),
    Inches(6.35),
    Inches(12.3),
    Inches(0.55),
    color=TEAL,
)
slides_meta.append("Security & governance")

# Slide - Commercial path
slide = blank_slide(prs)
add_title(slide, "Where this creates value, and where to start", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.45),
    Inches(6.05),
    Inches(2.1),
    "Broadcasters and media",
    [
        "Live density overlays, replay tagging, and a path to automated graphics.",
        "Best first deployment context when fast visual proof matters.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_card(
    slide,
    Inches(6.78),
    Inches(1.45),
    Inches(6.05),
    Inches(2.1),
    "Clubs and scouting teams",
    [
        "Formation density and pressure proxies for analysts and opposition prep.",
        "Needs stronger evaluation and tracking before it becomes core workflow.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(0.5),
    Inches(4.0),
    Inches(6.05),
    Inches(2.1),
    "Fan products",
    [
        "Second-screen or recap experiences once the metric becomes easy to trust.",
        "More of a follow-on product path than the first starting point.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
)
add_card(
    slide,
    Inches(6.78),
    Inches(4.0),
    Inches(6.05),
    Inches(2.1),
    "Adjacent industries",
    [
        "Retail occupancy, PPE / zone counts, and stadium ops use the same primitives.",
        "Sports is still the cleanest story for this challenge and this PoC.",
    ],
    accent=RGBColor(0x2F, 0x7A, 0x3E),
    fill=SOFT_GREEN,
    title_color=RGBColor(0x2F, 0x7A, 0x3E),
)
add_text(
    slide,
    "Recommended starting point: batch analytics first, then decide whether live inference is worth the extra complexity.",
    Inches(0.55),
    Inches(6.45),
    Inches(12.2),
    Inches(0.25),
    size=12,
    color=GREY,
)
slides_meta.append("Commercial path")

# Slide 15
slide = add_divider_slide(
    prs,
    "Delivery plan",
    "12 weeks, 3 people, measurable artifacts",
    "Every phase ends with something the team and the customer can inspect.",
)
slides_meta.append("Delivery divider")

# Slide 16
slide = blank_slide(prs)
add_title(slide, "12 weeks to pilot-ready, with one decision gate per phase", prs)
add_accent_bar(slide, prs)
add_text(
    slide,
    "One decision gate per phase. Weekly demos throughout. Every phase ends with an artifact the team and customer can inspect.",
    Inches(0.55),
    Inches(1.32),
    Inches(12.1),
    Inches(0.35),
    size=13,
    color=GREY,
)
phase_cards = [
    (
        Inches(0.5),
        "Phase 0 | Weeks 0-1",
        [
            "Lock the success metric, data access, and evaluation owner.",
            "Stand up CI and the first reproducible baseline.",
            "Exit: agreed eval harness and kickoff readout.",
        ],
        RGBColor(0x7A, 0x95, 0xD1),
        SOFT_BLUE,
    ),
    (
        Inches(3.63),
        "Phase 1 | Weeks 2-4",
        [
            "Ship the MVP pipeline behind a usable interface.",
            "Run weekly customer demos against real clips.",
            "Exit: reproducible MVP with feedback loop.",
        ],
        RGBColor(0x6F, 0x9E, 0x72),
        SOFT_GREEN,
    ),
    (
        Inches(6.76),
        "Phase 2 | Weeks 5-8",
        [
            "Add tracking and stronger team identity.",
            "Handle cuts, referees, and the key robustness gaps.",
            "Exit: accuracy materially better than MVP.",
        ],
        RGBColor(0xD2, 0x91, 0x3C),
        SOFT_YELLOW,
    ),
    (
        Inches(9.89),
        "Phase 3 | Weeks 9-12",
        [
            "Add serving, monitoring, and a pilot-facing view.",
            "Write the runbook, handover, and scale assumptions.",
            "Exit: pilot-ready deployment option.",
        ],
        RGBColor(0xC2, 0x73, 0x78),
        SOFT_RED,
    ),
]
for left, title, lines, accent, fill in phase_cards:
    add_card(
        slide,
        left,
        Inches(1.8),
        Inches(2.92),
        Inches(3.75),
        title,
        lines,
        accent=accent,
        fill=fill,
        title_color=accent,
        body_size=11,
    )
add_callout(
    slide,
    "Cadence: weekly demo | Junior owns one customer-visible slice early | PM owns the risk register and decision gates.",
    Inches(0.5),
    Inches(5.95),
    Inches(12.3),
    Inches(0.58),
    color=TEAL,
)
slides_meta.append("Roadmap")

# Slide 17
slide = blank_slide(prs)
add_title(slide, "Week 1: how a senior engineer accelerates a 3-person team", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.55),
    Inches(4.0),
    Inches(4.1),
    "Senior ML",
    [
        "Own the architecture, evaluation policy, and the highest-risk model decisions.",
        "Pair on the first new feature and review PRs the same day.",
        "Keep the repo and the story presentation-ready every week.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_card(
    slide,
    Inches(4.67),
    Inches(1.55),
    Inches(4.0),
    Inches(4.1),
    "Junior ML",
    [
        "Own one customer-visible slice early: reporting, instrumentation, or dashboard output.",
        "Learn by extending a working repo, not by bootstrapping from zero.",
        "Take ownership of at least one production-facing feature by mid-project.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(8.83),
    Inches(1.55),
    Inches(4.0),
    Inches(4.1),
    "Project manager",
    [
        "Secure data access, stakeholder time, and decision owners.",
        "Own demo cadence, risk register, and scope discipline.",
        "Make sure the team is optimizing for customer value, not just for model quality.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
)
add_callout(
    slide,
    "Week 1 rituals: alignment workshop, success-metric owner, CI ready, first paired feature selected, and one demo date already on the calendar.",
    Inches(0.5),
    Inches(6.0),
    Inches(12.3),
    Inches(0.7),
    color=TEAL,
)
slides_meta.append("Team model")

# Slide 18
slide = blank_slide(prs)
add_title(slide, "Top delivery risks and mitigations", prs)
add_accent_bar(slide, prs)
risk_color = RGBColor(0x9B, 0x2B, 0x2B)
add_card(
    slide,
    Inches(0.5),
    Inches(1.55),
    Inches(6.05),
    Inches(2.25),
    "Data rights and labels",
    [
        "Risk: no permission to use representative footage, or no eval set.",
        "Mitigation: lock data access and a small labeled holdout in Phase 0.",
    ],
    accent=risk_color,
    fill=SOFT_RED,
    title_color=risk_color,
)
add_card(
    slide,
    Inches(6.78),
    Inches(1.55),
    Inches(6.05),
    Inches(2.25),
    "Model robustness",
    [
        "Risk: scene cuts, kit similarity, or non-green surfaces break assumptions.",
        "Mitigation: add scene-cut handling, tracking, and confidence-based fallbacks before scale-up.",
    ],
    accent=risk_color,
    fill=SOFT_RED,
    title_color=risk_color,
)
add_card(
    slide,
    Inches(0.5),
    Inches(4.1),
    Inches(6.05),
    Inches(2.25),
    "Cost and latency creep",
    [
        "Risk: the team jumps too quickly to live inference.",
        "Mitigation: keep batch as the default offer and make low-latency service a later upsell.",
    ],
    accent=risk_color,
    fill=SOFT_RED,
    title_color=risk_color,
)
add_card(
    slide,
    Inches(6.78),
    Inches(4.1),
    Inches(6.05),
    Inches(2.25),
    "Scope creep and dependency risk",
    [
        "Risk: tracking, OCR, tactical analytics, and dashboards all land before the MVP settles.",
        "Mitigation: keep one decision gate per phase and write ownership down early.",
    ],
    accent=risk_color,
    fill=SOFT_RED,
    title_color=risk_color,
)
slides_meta.append("Risks")

# Slide 19
slide = blank_slide(prs)
add_title(slide, "Recommendation and next steps", prs)
add_accent_bar(slide, prs)
add_card(
    slide,
    Inches(0.5),
    Inches(1.4),
    Inches(12.3),
    Inches(0.95),
    "Bottom line",
    [
        "Demo the soccer PoC live, then position the sensor case as the next high-value ML project."
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    title_size=15,
    body_size=14,
)
add_card(
    slide,
    Inches(0.5),
    Inches(2.7),
    Inches(4.0),
    Inches(3.0),
    "1. Show today",
    [
        "Annotated frame and video.",
        "How the output changed after targeted engineering fixes.",
        "Why batch-first is the right first product shape.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_card(
    slide,
    Inches(4.67),
    Inches(2.7),
    Inches(4.0),
    Inches(3.0),
    "2. Ask next",
    [
        "Representative customer clips and data rights.",
        "One named success-metric owner.",
        "A two-week sprint to build the eval set and pilot definition.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(8.83),
    Inches(2.7),
    Inches(4.0),
    Inches(3.0),
    "3. Build next",
    [
        "Tracking for persistent identities.",
        "More robust team embeddings and scene-cut handling.",
        "A monitored pilot surface for real users.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
)
add_callout(
    slide,
    "That shows ML depth, software judgment, business context, and a credible path from PoC to pilot.",
    Inches(0.5),
    Inches(6.08),
    Inches(12.3),
    Inches(0.58),
    color=TEAL,
)
slides_meta.append("Recommendation")

# Slide 20
slide = blank_slide(prs, bg=DARK)
add_text(slide, "Thank you", Inches(0.7), Inches(2.4), Inches(12), Inches(0.9), size=54, color=WHITE, bold=True)
add_text(slide, "Questions?", Inches(0.7), Inches(3.7), Inches(12), Inches(0.6), size=28, color=ACCENT, bold=True)
add_text(slide, "Demo artifact: sports_analytics/output/annotated_video.mp4", Inches(0.7), Inches(4.75), Inches(12), Inches(0.4), size=16, color=WHITE)
slides_meta.append("Q&A")

total = len(prs.slides)
divider_indices = {i for i, name in enumerate(slides_meta, start=1) if "divider" in name.lower() or name == "Title" or name == "Q&A"}
skip_footer = {1, total} | divider_indices
for i, slide in enumerate(prs.slides, start=1):
    if i in skip_footer:
        continue
    add_footer(slide, i, total, prs)

SPEAKER_NOTES = [
    # 1. Title
    "Thank you for the time. Quick framing: this is the senior ML engineer challenge, and I'll spend roughly 25 minutes walking through how I'd approach it as an ML6 consultant, not as a research talk. I implemented use case 2, the soccer video analytics, and I'll show that working end to end. I'll also cover use case 1 conceptually because the methodology choices there matter. Throughout I'll be explicit about why each technique was picked, what was considered as an alternative, what tradeoffs were accepted, and how each decision plays out at scale, cost, and operations. We'll close on a 12-week delivery plan with one decision gate per phase.",
    # 2. Executive summary
    "One slide that sets up everything. The recommendation is to implement use case 2 for the PoC and position use case 1 as the next higher-value project once the customer can free up domain experts. What is proven today: a visible end-to-end pipeline producing an annotated video, a per-frame CSV, and a summary file, plus targeted engineering judgment that materially improved the output. What still needs a pilot: persistent tracking, scene cuts, and proof that the metric actually shifts a decision. The alignment asks for a kickoff: representative clips, one named success-metric owner, and agreement that batch-first is the right first deployment shape. If we agree on those three, we have a 12-week path to a pilot-ready system.",
    # 3. Challenge framing
    "Before either use case, the way ML6 reads any client problem: four lenses. AI/ML - pick the formulation that matches the supervision available, not the algorithm that sounds smartest. Software/cloud - ship reproducible artifacts, make the serving shape and cost surface legible early. Business - every model lands on a stakeholder, a workflow, and a value hypothesis, or it is just a demo. Communication - keep the story easy to present in 25 minutes; show what is proven and what still needs validation. The rest of the deck answers each lens explicitly, to keep technical novelty subordinate to customer value.",
    # 4. Prioritization
    "Why use case 2 for the implementation, not use case 1? Three reasons. First, visual proof - when output is overlaid on video, the audience can judge usefulness in seconds. With sensor clustering, you need a domain expert to evaluate the result, which isn't available in a 25-minute interview. Second, use case 2 exercises a broader ML6 skill set in one PoC: CV, feature design, evaluation, artifacts, deployment shape. Third, use case 1 is genuinely a strong commercial project - interpretable failure-mode taxonomy with human-in-the-loop expert review - but the real work there is the people loop, not the algorithm choice. So: demo use case 2 now, propose use case 1 as the next project.",
    # 5. Solution overview (MECE)
    "Engagement at a glance. Five layers any ML6 PoC should answer explicitly. Model layer: detection, jersey embedding, team clustering, smoothing. Evaluation layer: holdout clips, regression suite, human review. Serving layer: batch first, near real-time later, premium live last. Ops layer: model registry, versioned runs, drift alerts, runbook. Governance layer: data rights, PII, responsible AI, audit. The point is MECE: nothing important falls outside one of these buckets, and each of the next slides deep-dives one of them. Every technical decision I'll discuss has alternatives, tradeoffs, and cost or operational consequences spelled out.",
    # 6. UC1 overview
    "Use case 1: 40 expert-labeled breakdowns out of 1,600. The temptation is to call this anomaly detection. The real question is different - the customer wants named failure reasons, not anomaly scores, because maintenance teams need to act on them. So the formulation should be semi-supervised: use the 40 labels as seeds, propagate via graph-based label spreading, run active learning on low-confidence points. The most valuable output is a ranked root-cause shortlist with calibrated confidence, not a 95% cluster-purity number. Trust matters more than accuracy here - a wrong label that an engineer accepts is worse than no label at all.",
    # 7. UC1 delivery path
    "Three engineering blocks for use case 1. Block one - features on breakdown windows: pre-failure statistical features, spectral features for rotating-equipment signatures, shape features per sensor. Block two - the learning loop: KMeans or HDBSCAN seeded with the 40 labels, label spreading on the similarity graph, low-confidence points sent back to experts. Block three - success metrics: macro-F1 via cross-validation on the 40, confidence coverage on the unlabeled 1,560, expert accept rate in the loop, and a value hypothesis tied to downtime reduction. Critically: week one locks the failure taxonomy and evaluation policy before anyone argues which algorithm to use.",
    # 8. UC2 divider
    "Pivoting now to the chosen implementation: soccer video analytics. The next slides walk through PoC goals, the architecture, the data flow, the engineering decisions that materially moved the output, the evaluation strategy, and the operational layer.",
    # 9. UC2 criteria
    "Six lenses on what success means for the PoC. Business question: count players per team on screen. PoC outputs: annotated video, per-frame CSV, summary text. Customer value: pressure, shape, and density proxies broadcasters or clubs can act on. Technical success: stable counts, no obvious spectator false positives, explicit known failure modes. Engineering success: reproducible run, durable artifacts, automated tests around key logic. Commercial success: enough signal to justify a tracked pilot rather than another demo. Not all 'must hit' - these are the lenses we use to judge readiness for next steps.",
    # 10. UC2 architecture
    "The architecture, by design, is a two-pass batch pipeline. Pass one detects and featurizes - runs YOLO detection, builds a jersey embedding per detection, fits team clusters globally across the clip. Pass two renders and reports - applies team identities, smooths counts, writes artifacts. Three design choices matter. Batch first - much cheaper to validate the metric without GPU streaming pressure. Classify teams globally rather than per frame - this kills the per-frame flipping problem. Analyst-friendly artifacts, not just a notebook figure. Alternative considered: end-to-end live streaming pipeline - rejected because we haven't proven the metric is decision-useful yet.",
    # 11. Data flow
    "Where the data actually lives. Source clip in MP4, sampled at 10 fps. Each frame goes through YOLOv8s with person class and confidence threshold 0.4. In parallel, an HSV pitch mask is computed; a spectator filter requires the detection's foot-line to sit on the mask. Surviving detections get a jersey embedding from a central torso strip with grass pixels masked before the histogram is built. Embeddings cluster globally - KMeans, k=3 - into Team A, Team B, and 'other' for referees. Counts per frame are then smoothed with a centered rolling window. Three durable artifacts come out. Intermediate features TTL is seven days; the input clip is retained for audit.",
    # 12. UC2 key decisions
    "Three engineering decisions with explicit before-and-after. Spectator removal - naive run counted people behind the boards as players; fix: foot-line on the pitch mask; effect: total count dropped from 7.0 to 5.7 per frame, much closer to the visible-pitch expectation. Jersey signal - the original embedding mixed jersey color with grass, crowd, and sky; fix: central torso strip with grass masked from the histogram; effect: red jerseys stopped splitting across two clusters. Temporal smoothing - single-frame misses created visible flicker; centered rolling window cleaned both the overlay and the CSV. Each fix took less than half a day to implement.",
    # 13. UC2 proof
    "What is tangible right now. A 60-second clip, 600 frames at 10 fps. Average counts: 2.9 team A, 2.8 team B - visually plausible and close to balanced as expected. Three deliverables come out of one run: an annotated video for visual QA, frame_stats.csv for any downstream dashboard or analytics, and summary.txt for a fast readout. A test suite of 21 tests passes after a small fix on local weights resolution, covering the pitch mask, team identity stability, and smoothing. The point: this is not a notebook. Someone who didn't build it can run it and inspect the output.",
    # 14. Evaluation strategy
    "How we know the model is good enough to put in front of a customer. Per-frame metric: MAE on team counts against hand-labeled frames; we target under 0.7 players. Per-clip metric: mean counts plus stability - variance per second. Holdout protocol: three clips from different broadcast styles, never used in tuning, opened only at gate reviews. Regression suite: about fifty anchor frames with known ground truth, runs on every pull request - catches silent regressions. Human review loop: weekly analyst spot-check; disagreements feed back as labels. Alternative considered: detection-box precision and recall - rejected because they don't capture downstream metric usefulness. We measure what the customer acts on.",
    # 15. UC2 limits
    "Honest about where this stops. Good enough for the demo: counts are visually plausible, the spectator filter removes obvious false positives, artifacts are usable. Not yet production grade: no persistent tracking across occlusions, so a player who disappears and reappears can be miscounted; scene cuts can break the clip-global team identity and we don't detect them yet; the three-cluster assumption simplifies things - a third kit or unusual colors will break it; the pitch-color mask assumes a green pitch, which doesn't hold for all lighting or surfaces. None of these are deal-breakers - they are known and have engineering answers in the roadmap.",
    # 16. Production path
    "Three deployment stages, each justified separately. Stage one: batch pilot. A containerized job after the match. Cheapest path to validate whether the metric actually changes a decision. Right starting point for almost every commercial context. Stage two: near real-time. Stream detections, update counts every few seconds, expose a small dashboard. Useful for live operations desks. Stage three: premium live product. Sub-second overlays for broadcast graphics - commercially the most attractive, operationally much stricter. The recommendation: don't go past stage one until the metric is proven decision-useful. Cheapest insurance against building real-time infrastructure for output nobody acts on.",
    # 17. MLOps & observability
    "Production-grade ops from day one, not bolted on at handover. Versioning: each run has a manifest of clip ID, weights hash, config hash, code SHA - reproducible by design. Model registry: MLflow or Vertex Registry; only models passing the eval gate get promoted. Drift detection: a Kolmogorov-Smirnov test on per-clip count distributions against a rolling baseline; alerts if the distribution shifts. Latency budget: batch under 0.3x real-time, near real-time under two seconds end to end. Alerting: detection rate collapse, pitch-mask precision drop, or distribution shift pages on-call. Retraining triggered by drift or a new broadcast style. Cost note: GPU only during the inference window.",
    # 18. Security & governance
    "Governance is part of the MVP, not phase three. Data rights: clip licensing tracked per source; written agreement before any pilot starts. PII: crowd faces caught by the person detector; if any artifact leaves the customer environment, faces are blurred and never persisted unblurred. Responsible AI: the system informs, it doesn't decide; counts show confidence; the model card publishes known failures - kit similarity, scene cuts, non-green surfaces. Audit trail: every artifact carries a run-id resolving to model, config, and input - reproducible from inputs alone. Access control: customer-scoped buckets, IAM roles, no shared service-account keys. This is what makes a PoC defensible if procurement, legal, or compliance reviews it - and they will.",
    # 19. Commercial path
    "Where the value is, where to start. Broadcasters and media: live density overlays, replay tagging, automated graphics - fast visual proof matters, so this is the best first deployment context. Clubs and scouting: formation density and pressure proxies - this needs stronger tracking and evaluation before it becomes core workflow. Fan products: second-screen experiences and recaps once the metric is trusted - a follow-on path. Adjacent industries: the same primitives - detection, masking, density - apply to retail occupancy, stadium ops, and PPE compliance. Sports is the cleanest story for this challenge and this PoC. Recommendation across all of these: batch analytics first, then decide whether live inference is worth the operational complexity.",
    # 20. Delivery divider
    "Now we get into the plan: 12 weeks, three people, every phase ending with something the team and the customer can inspect. The structure is one decision gate per phase, weekly demos throughout.",
    # 21. Roadmap
    "The 12-week plan. Phase 0, weeks 0-1: lock the success metric, lock data access, stand up CI, build the first reproducible baseline. Exit gate: agreed eval harness and kickoff readout. Phase 1, weeks 2-4: ship the MVP pipeline with a usable interface, weekly customer demos on real clips. Exit gate: reproducible MVP with a feedback loop. Phase 2, weeks 5-8: add tracking and stronger team identity, handle scene cuts and referees. Exit gate: accuracy materially better than MVP. Phase 3, weeks 9-12: serving, monitoring, pilot-facing view, runbook and handover. Exit gate: pilot-ready deployment option. Weekly demos throughout. PM owns the risk register; the junior owns at least one customer-visible slice early.",
    # 22. Team model
    "How to accelerate a 3-person team in week one. Senior ML engineer - owns the architecture, evaluation policy, and highest-risk model decisions, pairs on the first new feature, reviews PRs same day, keeps the repo and the story presentation-ready every week. Junior ML engineer - owns one customer-visible slice early: reporting, instrumentation, or a dashboard output. Learns by extending a working repo, not bootstrapping from zero, and takes ownership of at least one production-facing feature by mid-project. Project manager - secures data access, stakeholder time, and named decision owners; runs demo cadence and risk register; keeps the team optimizing for customer value, not for model quality in isolation.",
    # 23. Risks
    "Four delivery risks with pre-emptive mitigations. Data rights and labels - risk: no permission for representative footage, or no eval set; mitigation: lock data access and a small labeled holdout in phase zero. Model robustness - risk: scene cuts, kit similarity, non-green surfaces break assumptions; mitigation: scene-cut handling, tracking, and confidence-based fallbacks before any scale-up. Cost and latency creep - risk: jumping too fast to live inference; mitigation: batch as the default offer; near real-time is a later upsell. Scope creep - risk: tracking, OCR, dashboards all landing before the MVP settles; mitigation: one decision gate per phase, written ownership, a PM whose job is saying 'not this sprint.'",
    # 24. Recommendation
    "Bottom line in one sentence: demo the soccer PoC live, then position the sensor case as the next higher-value ML project. Three things to leave with. Show today: the annotated frame and video, the engineering decisions that moved the output, and why batch-first is the right starting deployment shape. Ask next: representative customer clips with data rights, one named success-metric owner, a two-week sprint to build the eval set and the pilot definition. Build next: tracking for persistent identities, robust team embeddings, scene-cut handling, and a monitored pilot surface for real users. Together that's ML depth, software judgment, business context, and a credible PoC-to-pilot path.",
    # 25. Q&A
    "Thanks for the time. Happy to take questions on any of the technical choices, the eval strategy, the governance posture, the team model, or the commercial framing. The demo artifact path is in the footer. Also happy to dig deeper on use case 1 if useful.",
]

assert len(SPEAKER_NOTES) == total, (
    f"SPEAKER_NOTES length {len(SPEAKER_NOTES)} != slide count {total}"
)
for slide, note in zip(prs.slides, SPEAKER_NOTES):
    slide.notes_slide.notes_text_frame.text = note

prs.save(OUT_PATH)
fix_keynote_slide_size_metadata(OUT_PATH)
print(f"\nSaved {OUT_PATH} | {total} slides")
for i, title in enumerate(slides_meta, start=1):
    print(f"  {i:>2}. {title}")
