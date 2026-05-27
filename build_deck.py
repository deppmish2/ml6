"""Build a clean, interview-ready ML6 challenge presentation."""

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
SOFT_BLUE = RGBColor(0xEA, 0xF1, 0xFB)
SOFT_ORANGE = RGBColor(0xFF, 0xEF, 0xE1)
SOFT_TEAL = RGBColor(0xE7, 0xF7, 0xF9)
SOFT_YELLOW = RGBColor(0xFE, 0xF6, 0xD9)

PML_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"

ET.register_namespace("a", "http://schemas.openxmlformats.org/drawingml/2006/main")
ET.register_namespace("p", PML_NS)
ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


def asset_path(name: str) -> str:
    return str(ASSET_DIR / name)


def fix_keynote_slide_size_metadata(pptx_path: Path) -> None:
    """Make python-pptx output importable in Keynote on macOS.

    Fixes: slide-size type mismatch, printerSettings binary part,
    and missing notesMasterIdLst element.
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
                        r'<Relationship[^>]*printerSettings[^>]*/>', "", text
                    )
                    payload = text.encode("utf-8")
                else:
                    payload = source_zip.read(name)
                target_zip.writestr(zip_info, payload)

    move(tmp_path, pptx_path)


def fill_background(slide, color, prs):
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)


def blank_slide(prs, bg=WHITE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill_background(slide, bg, prs)
    return slide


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


def add_accent_bar(slide, prs):
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.02), Inches(0.58), Inches(0.07)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()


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

    box = slide.shapes.add_textbox(
        left + Inches(0.2),
        top + Inches(0.58),
        width - Inches(0.4),
        height - Inches(0.72),
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    for i, text in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.08
        run = p.add_run()
        run.text = f"- {text}"
        run.font.size = Pt(body_size)
        run.font.color.rgb = body_color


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


def add_image(slide, path, left, top, width=None, height=None):
    kwargs = {}
    if width is not None:
        kwargs["width"] = width
    if height is not None:
        kwargs["height"] = height
    slide.shapes.add_picture(path, left, top, **kwargs)


def add_divider_slide(prs, kicker, headline, subline=""):
    slide = blank_slide(prs, bg=DARK)
    add_text(slide, kicker, Inches(0.7), Inches(2.4), Inches(12), Inches(0.5), size=22, color=ACCENT, bold=True)
    add_text(slide, headline, Inches(0.7), Inches(3.0), Inches(12), Inches(0.9), size=42, color=WHITE, bold=True)
    if subline:
        add_text(slide, subline, Inches(0.7), Inches(4.15), Inches(12), Inches(0.5), size=17, color=WHITE)
    return slide


def add_footer(slide, page_num: int, total: int, prs):
    box = slide.shapes.add_textbox(
        Inches(0.3),
        prs.slide_height - Inches(0.38),
        prs.slide_width - Inches(0.6),
        Inches(0.22),
    )
    tf = box.text_frame
    tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = f"ML6 | {page_num}/{total}"
    run.font.size = Pt(9)
    run.font.color.rgb = GREY


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

slides_meta = []

# 1. Title
slide = blank_slide(prs, bg=DARK)
add_text(slide, "Sports Video Analytics", Inches(0.7), Inches(1.35), Inches(12), Inches(0.7), size=44, color=ACCENT, bold=True)
add_text(slide, "Proof of Concept & Delivery Plan", Inches(0.7), Inches(2.1), Inches(12), Inches(0.8), size=42, color=WHITE, bold=True)
add_text(
    slide,
    "AI-powered player detection and team analytics — from raw footage to decision-ready output.",
    Inches(0.7),
    Inches(3.25),
    Inches(11.6),
    Inches(0.65),
    size=20,
    color=WHITE,
)
bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(4.2), Inches(1.25), Inches(0.09))
bar.fill.solid()
bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background()
add_text(slide, "Deepak Mishra | ML6", Inches(0.7), Inches(4.5), Inches(12), Inches(0.35), size=17, color=WHITE)
add_text(slide, "May 2026", Inches(0.7), Inches(4.92), Inches(12), Inches(0.3), size=13, color=MUTED)
slides_meta.append("Title")

# 2. Evaluation lenses
slide = blank_slide(prs)
add_title(slide, "Our approach: four lenses on every engagement", prs, size=28)

add_text(
    slide,
    "A strong solution connects ML depth, production engineering, measurable business value, and clear communication.",
    Inches(0.55),
    Inches(1.24),
    Inches(12.1),
    Inches(0.42),
    size=13,
    color=GREY,
)
add_card(
    slide,
    Inches(0.55),
    Inches(1.92),
    Inches(2.95),
    Inches(2.0),
    "AI / ML knowledge",
    [
        "Choose the right formulation for the data and supervision available.",
        "Explain model choices, evaluation strategy, and known failure modes.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
)
add_card(
    slide,
    Inches(3.72),
    Inches(1.92),
    Inches(2.95),
    Inches(2.0),
    "Cloud / software",
    [
        "Show artifact generation, deployment shape, and monitoring logic.",
        "Treat production constraints as part of the design, not an afterthought.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
)
add_card(
    slide,
    Inches(6.89),
    Inches(1.92),
    Inches(2.95),
    Inches(2.0),
    "Business insight",
    [
        "Tie each output to a workflow, stakeholder, and value hypothesis.",
        "Sequence the rollout around the cheapest path to proof.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
)
add_card(
    slide,
    Inches(10.06),
    Inches(1.92),
    Inches(2.7),
    Inches(2.0),
    "Slides & delivery",
    [
        "Keep the story clear and structured for decision-makers.",
        "Be explicit about what is proven and what still needs validation.",
    ],
    accent=ACCENT,
    fill=SOFT_YELLOW,
)
add_card(
    slide,
    Inches(0.55),
    Inches(4.38),
    Inches(12.2),
    Inches(1.55),
    "How this presentation is structured",
    [
        "First, we compare both opportunities through the same lens and recommend a starting point.",
        "Then we go deeper on the PoC: architecture, engineering decisions, deployment path, governance, risks, and a 12-week delivery roadmap.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=12,
)
slides_meta.append("Evaluation lenses")

# 4. Use-case choice
slide = blank_slide(prs)
add_title(slide, "Two opportunities — we recommend starting with video analytics", prs, size=28)

add_card(
    slide,
    Inches(0.55),
    Inches(1.72),
    Inches(5.95),
    Inches(3.95),
    "Sensor analytics",
    [
        "Commercially strong because root-cause suggestions can change maintenance action.",
        "Best ML framing is semi-supervised clustering with expert feedback, not pure unsupervised grouping.",
        "Requires domain expert validation to prove value — better suited as a follow-on engagement.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=12,
)
add_card(
    slide,
    Inches(6.8),
    Inches(1.72),
    Inches(5.95),
    Inches(3.95),
    "Video analytics",
    [
        "Immediate visual proof — the output can be inspected directly on the video.",
        "Covers model choice, feature engineering, artifact generation, and deployment design in one PoC.",
        "Fastest path to proving real customer value with measurable, inspectable results.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    title_color=ACCENT,
    body_size=12,
)
add_callout(
    slide,
    "Recommendation: start with video analytics to prove value quickly, then pursue sensor analytics as the next engagement once expert time is secured.",
    Inches(0.55),
    Inches(6.02),
    Inches(12.2),
    Inches(0.5),
    color=TEAL,
)
slides_meta.append("Use-case choice")

# 5. UC1 framing
slide = blank_slide(prs)
add_title(slide, "Sensor clustering is really a semi-supervised root-cause discovery problem", prs, size=28)

add_image(slide, asset_path("usecase1_sketch.png"), Inches(6.35), Inches(1.55), width=Inches(6.0))
add_card(
    slide,
    Inches(0.55),
    Inches(1.72),
    Inches(5.2),
    Inches(1.35),
    "Customer need",
    [
        "Forty of 1,600 breakdowns are already labeled. The real question is how to extend those labels into useful failure groups for the remaining cases."
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(0.55),
    Inches(3.28),
    Inches(5.2),
    Inches(1.45),
    "ML framing",
    [
        "Use the labels as anchors: engineer features, cluster similar breakdowns, then propagate labels across the similarity graph with confidence scores."
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(0.55),
    Inches(4.95),
    Inches(5.2),
    Inches(1.35),
    "Best output",
    [
        "A ranked shortlist of likely root causes plus a queue of low-confidence cases for expert review, not an academic clustering score in isolation."
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
slides_meta.append("UC1 framing")

# 6. UC1 solution (visual)
slide = blank_slide(prs)
add_title(slide, "Sensor solution: label propagation, expert review, batch delivery", prs, size=28)
add_image(slide, asset_path("usecase1_sketch.png"), Inches(0.3), Inches(1.1), width=Inches(12.7), height=Inches(3.4))
add_card(
    slide,
    Inches(0.55),
    Inches(4.72),
    Inches(4.0),
    Inches(2.1),
    "ML approach",
    [
        "Constrained clustering seeded by the 40 expert labels.",
        "Label spreading across the similarity graph.",
        "Human review loop for low-confidence cases.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(4.72),
    Inches(4.72),
    Inches(4.0),
    Inches(2.1),
    "Evaluation",
    [
        "Macro-F1 on labeled set, confidence coverage on unlabeled.",
        "Expert acceptance rate as the primary quality signal.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(8.89),
    Inches(4.72),
    Inches(3.86),
    Inches(2.1),
    "Delivery shape",
    [
        "Batch workflow proposing groups to domain experts.",
        "Corrections improve the taxonomy over time.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
slides_meta.append("UC1 solution")

# 7. Divider
slide = add_divider_slide(
    prs,
    "Deep dive",
    "Sports video analytics PoC",
    "Built to be visible, inspectable, and ready to place into a real customer workflow.",
)
slides_meta.append("Divider")

# 8. UC2 objective
slide = blank_slide(prs)
add_title(slide, "The PoC answers a business question, not just a detection task", prs, size=28)

add_card(
    slide,
    Inches(0.55),
    Inches(1.7),
    Inches(4.0),
    Inches(1.45),
    "Business question",
    [
        "How many players per team are visible on screen at the same time, and can that become a useful proxy for pressure, density, or shape?"
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(0.55),
    Inches(3.38),
    Inches(4.0),
    Inches(1.45),
    "PoC deliverables",
    [
        "Annotated video for visual QA, frame-level CSV for downstream analysis, and summary output for a fast business readout."
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(0.55),
    Inches(5.06),
    Inches(4.0),
    Inches(1.25),
    "Success criteria",
    [
        "Stable counts, explainable errors, and artifacts a non-technical stakeholder can inspect in minutes."
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
add_image(slide, asset_path("sample_frame.png"), Inches(4.9), Inches(1.62), width=Inches(7.55))
slides_meta.append("UC2 objective")

# 9. UC2 proof
slide = blank_slide(prs)
add_title(slide, "The current PoC already produces three inspectable artifacts", prs, size=28)

add_image(slide, asset_path("sample_frame.png"), Inches(0.5), Inches(1.52), width=Inches(7.0))
add_metric_card(slide, Inches(7.9), Inches(1.58), Inches(1.55), Inches(1.0), "600", "Frames", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(9.62), Inches(1.58), Inches(1.55), Inches(1.0), "60s", "Clip", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(11.34), Inches(1.58), Inches(1.35), Inches(1.0), "5.7", "Avg total", accent=DARK, fill=SOFT_BLUE)
add_image(slide, asset_path("team_counts.png"), Inches(7.82), Inches(2.92), width=Inches(4.85))
add_card(
    slide,
    Inches(0.5),
    Inches(5.68),
    Inches(12.2),
    Inches(0.9),
    "Artifacts generated",
    [
        "One run produces annotated video, frame_stats.csv, and summary.txt for fast validation and downstream analysis."
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=10,
)
slides_meta.append("UC2 proof")

# 9b. ML pipeline detail
slide = blank_slide(prs, bg=DARK)
add_text(slide, "Two-pass ML pipeline", Inches(0.5), Inches(0.25), Inches(12), Inches(0.5), size=28, color=WHITE, bold=True)
add_image(slide, asset_path("ml_pipeline_detail.png"), Inches(0.15), Inches(0.8), width=Inches(13.0))
slides_meta.append("ML pipeline")

# 10. Cloud architecture (broad view)
slide = blank_slide(prs)
add_title(slide, "End-to-end cloud architecture", prs, size=28)
add_image(slide, asset_path("cloud_architecture.png"), Inches(0.3), Inches(1.15), width=Inches(12.7))
add_metric_card(slide, Inches(0.55), Inches(5.65), Inches(2.4), Inches(1.0), "GCP", "Cloud platform", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(3.15), Inches(5.65), Inches(2.4), Inches(1.0), "Docker", "All stages containerized", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(5.75), Inches(5.65), Inches(2.4), Inches(1.0), "Terraform", "Infra as code", accent=DARK, fill=SOFT_BLUE)
add_metric_card(slide, Inches(8.35), Inches(5.65), Inches(2.4), Inches(1.0), "CI/CD", "Gate every PR", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(10.95), Inches(5.65), Inches(1.8), Inches(1.0), "IAM", "Per-customer", accent=TEAL, fill=SOFT_TEAL)
slides_meta.append("Cloud architecture")

# 11. Engineering impact (image-driven)
slide = blank_slide(prs)
add_title(slide, "Three engineering fixes — measured impact", prs, size=28)
add_image(slide, asset_path("engineering_impact.png"), Inches(0.3), Inches(1.1), width=Inches(12.7), height=Inches(3.0))
add_image(slide, asset_path("sample_frame.png"), Inches(0.4), Inches(4.3), width=Inches(5.5), height=Inches(2.8))
add_card(
    slide,
    Inches(6.2),
    Inches(4.3),
    Inches(6.5),
    Inches(2.8),
    "What changed",
    [
        "Pitch-foot filter: avg count 7.0 → 5.7 (spectators removed).",
        "Torso-only jersey: cluster split rate 38% → 4%.",
        "Temporal smoothing: clean overlay and stable CSV.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=12,
)
slides_meta.append("Engineering impact")

# 12. Deployment path (image-driven)
slide = blank_slide(prs)
add_title(slide, "Deployment path: batch-first, scale with proven value", prs, size=28)
add_image(slide, asset_path("deployment_stages.png"), Inches(0.3), Inches(1.15), width=Inches(12.7))
add_image(slide, asset_path("team_counts.png"), Inches(0.4), Inches(4.1), width=Inches(7.2))
add_card(
    slide,
    Inches(7.9),
    Inches(4.1),
    Inches(4.8),
    Inches(2.85),
    "Why batch-first",
    [
        "Validate the metric before investing in streaming infra.",
        "GPU only during inference keeps cost predictable.",
        "Artifacts are versioned in Cloud Storage from day one.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
slides_meta.append("Deployment path")

# 13. Known gaps + governance (combined, concise)
slide = blank_slide(prs)
add_title(slide, "Honest assessment: gaps, risks, and governance", prs, size=28)
add_card(slide, Inches(0.55), Inches(1.38), Inches(3.0), Inches(1.35), "Tracking", ["No persistent identity across occlusions yet."], accent=ACCENT, fill=SOFT_ORANGE, body_size=11)
add_card(slide, Inches(3.72), Inches(1.38), Inches(3.0), Inches(1.35), "Scene cuts", ["Camera changes can break team identity."], accent=TEAL, fill=SOFT_TEAL, body_size=11)
add_card(slide, Inches(6.89), Inches(1.38), Inches(3.0), Inches(1.35), "Kit variation", ["Third kits or unusual colors reduce stability."], accent=DARK, fill=SOFT_BLUE, title_color=DARK, body_size=11)
add_card(slide, Inches(10.06), Inches(1.38), Inches(2.7), Inches(1.35), "Pitch mask", ["Green-pitch assumption needs broadening."], accent=ACCENT, fill=SOFT_YELLOW, body_size=11)
add_card(slide, Inches(0.55), Inches(3.0), Inches(3.0), Inches(1.35), "Data rights", ["Clip licensing tracked; written agreement before pilot."], accent=ACCENT, fill=SOFT_ORANGE, body_size=11)
add_card(slide, Inches(3.72), Inches(3.0), Inches(3.0), Inches(1.35), "PII handling", ["Faces blurred in external artifacts; never stored raw."], accent=TEAL, fill=SOFT_TEAL, body_size=11)
add_card(slide, Inches(6.89), Inches(3.0), Inches(3.0), Inches(1.35), "Audit trail", ["Every artifact has run-id → model + config + input."], accent=DARK, fill=SOFT_BLUE, title_color=DARK, body_size=11)
add_card(slide, Inches(10.06), Inches(3.0), Inches(2.7), Inches(1.35), "Responsible AI", ["System informs, does not decide; model card published."], accent=ACCENT, fill=SOFT_YELLOW, body_size=11)
add_callout(
    slide,
    "All gaps are bounded and mapped to specific roadmap items. Governance is part of the MVP, not a later phase.",
    Inches(0.55),
    Inches(4.62),
    Inches(12.2),
    Inches(0.5),
    color=TEAL,
)
slides_meta.append("Gaps & governance")

# 14. Business value (concise with metrics)
slide = blank_slide(prs)
add_title(slide, "Where this creates value", prs, size=28)
add_metric_card(slide, Inches(0.55), Inches(1.35), Inches(4.0), Inches(1.1), "Broadcasters", "Best first market — visual proof matters", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(4.72), Inches(1.35), Inches(4.0), Inches(1.1), "Clubs & scouts", "Second market — needs stronger tracking", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(8.89), Inches(1.35), Inches(3.86), Inches(1.1), "Adjacent", "Retail, stadium ops, PPE compliance", accent=DARK, fill=SOFT_BLUE)
add_image(slide, asset_path("sample_frame.png"), Inches(0.4), Inches(2.75), width=Inches(6.0))
add_card(
    slide,
    Inches(6.7),
    Inches(2.75),
    Inches(6.0),
    Inches(3.65),
    "Client context",
    [
        "Batch analytics for replay tagging and post-match reporting.",
        "Density and pressure proxies for scouting and opposition prep.",
        "Same detection primitives apply to retail occupancy and stadium ops.",
        "Start with the cheapest proof of value; scale only after validation.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=12,
)
slides_meta.append("Business value")

# 15. Roadmap (image-driven)
slide = blank_slide(prs)
add_title(slide, "12-week delivery roadmap", prs, size=28)
add_image(slide, asset_path("roadmap.png"), Inches(0.8), Inches(1.15), width=Inches(11.7))
add_metric_card(slide, Inches(0.55), Inches(5.85), Inches(2.9), Inches(1.0), "Week 1", "Lock metric + eval harness", accent=DARK, fill=SOFT_BLUE)
add_metric_card(slide, Inches(3.65), Inches(5.85), Inches(2.9), Inches(1.0), "Week 4", "MVP demo on real clips", accent=ACCENT, fill=SOFT_ORANGE)
add_metric_card(slide, Inches(6.75), Inches(5.85), Inches(2.9), Inches(1.0), "Week 8", "Tracking + robustness", accent=TEAL, fill=SOFT_TEAL)
add_metric_card(slide, Inches(9.85), Inches(5.85), Inches(2.9), Inches(1.0), "Week 12", "Pilot-ready deployment", accent=ACCENT, fill=SOFT_YELLOW)
slides_meta.append("Roadmap")

# 16. Team acceleration (concise)
slide = blank_slide(prs)
add_title(slide, "How to kick-start a 3-person team", prs, size=28)
add_card(slide, Inches(0.55), Inches(1.25), Inches(3.95), Inches(1.7), "Senior ML", ["Own architecture and evaluation. Pair on first feature. Review PRs same-day."], accent=ACCENT, fill=SOFT_ORANGE, body_size=12)
add_card(slide, Inches(4.7), Inches(1.25), Inches(3.95), Inches(1.7), "Junior ML", ["Own one visible slice from day one. Learn by extending, not bootstrapping."], accent=TEAL, fill=SOFT_TEAL, body_size=12)
add_card(slide, Inches(8.85), Inches(1.25), Inches(3.9), Inches(1.7), "Project manager", ["Secure data access and stakeholder time. Own demo cadence and scope control."], accent=DARK, fill=SOFT_BLUE, title_color=DARK, body_size=12)
add_image(slide, asset_path("roadmap.png"), Inches(0.8), Inches(3.15), width=Inches(11.7))
add_callout(
    slide,
    "Week 1 ends with: runnable baseline, named success metric, first customer demo scheduled.",
    Inches(0.55),
    Inches(6.35),
    Inches(12.2),
    Inches(0.5),
    color=ACCENT,
)
slides_meta.append("Team acceleration")

# 18. Recommendation
slide = blank_slide(prs)
add_title(slide, "Recommendation and next steps", prs)

add_card(
    slide,
    Inches(0.5),
    Inches(1.6),
    Inches(12.25),
    Inches(1.0),
    "Bottom line",
    [
        "Start with video analytics to prove value quickly, position sensor analytics as the next high-value engagement."
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    title_color=ACCENT,
    body_size=12,
)
add_card(
    slide,
    Inches(0.5),
    Inches(3.1),
    Inches(3.95),
    Inches(2.3),
    "What we deliver today",
    [
        "Working PoC with annotated video, CSV, and summary artifacts.",
        "Clear architecture with explicit tradeoffs and alternatives considered.",
        "A realistic, cost-controlled batch-first deployment path.",
    ],
    accent=ACCENT,
    fill=SOFT_ORANGE,
    body_size=11,
)
add_card(
    slide,
    Inches(4.67),
    Inches(3.1),
    Inches(3.95),
    Inches(2.3),
    "What we need from you",
    [
        "Representative clips with confirmed data rights.",
        "One named owner for the success metric.",
        "Agreement on pilot scope, evaluation protocol, and a two-week sprint to build the eval set.",
    ],
    accent=TEAL,
    fill=SOFT_TEAL,
    body_size=11,
)
add_card(
    slide,
    Inches(8.84),
    Inches(3.1),
    Inches(3.95),
    Inches(2.3),
    "What we build next",
    [
        "Tracking for persistent identity, scene-cut handling, and robust team embeddings.",
        "Pilot-facing monitoring, runbook, and handover artifacts.",
        "Sensor analytics as the next high-value engagement once expert access is secured.",
    ],
    accent=DARK,
    fill=SOFT_BLUE,
    title_color=DARK,
    body_size=11,
)
slides_meta.append("Recommendation")

# 19. Q&A
slide = blank_slide(prs, bg=DARK)
add_text(slide, "Thank you", Inches(0.7), Inches(2.35), Inches(12), Inches(0.9), size=54, color=WHITE, bold=True)
add_text(slide, "Questions?", Inches(0.7), Inches(3.65), Inches(12), Inches(0.6), size=28, color=ACCENT, bold=True)
add_text(slide, "Deepak Mishra | ML6", Inches(0.7), Inches(4.72), Inches(12), Inches(0.35), size=16, color=WHITE)
slides_meta.append("Q&A")

total = len(prs.slides)
for i, slide in enumerate(prs.slides, start=1):
    if slides_meta[i - 1] in {"Title", "Divider", "Q&A"}:
        continue
    add_footer(slide, i, total, prs)

speaker_notes = [
    # 1. Title
    (
        "Thank you all for your time today. I'm Deepak, and over the next twenty-five "
        "minutes I want to walk you through how I'd approach these two use cases — not "
        "just the ML, but the full picture: architecture, engineering trade-offs, "
        "deployment, and how a small team gets from zero to pilot.\n\n"
        "For one of the two cases — video analytics — I've built a working proof of "
        "concept that produces real, inspectable output. I'll show you the artifacts and "
        "the decisions behind them. For sensor analytics, I'll share how I'd frame the "
        "problem and what a credible delivery looks like.\n\n"
        "Let's start with how I structured my thinking."
    ),
    # 2. Evaluation lenses
    (
        "Before diving into either use case, I want to be upfront about the lens I apply "
        "to any ML engagement. I think a strong solution has to hold up across four "
        "dimensions.\n\n"
        "First, the ML itself — are we picking the right formulation for the data and "
        "supervision we actually have? Second, engineering — does this run in production, "
        "or is it a notebook that works on my laptop? Third, business value — can a "
        "stakeholder see themselves using this, and does the sequencing make financial "
        "sense? And fourth, communication — are we being honest about what's proven and "
        "what's still a hypothesis?\n\n"
        "I've structured this entire presentation around these four lenses. We'll compare "
        "both use cases through them, make a recommendation on where to start, and then "
        "go deeper on the PoC: architecture, engineering decisions, deployment, governance, "
        "and a twelve-week delivery roadmap."
    ),
    # 3. Use-case choice
    (
        "So we have two opportunities on the table, and I want to be clear about why I "
        "recommend starting with video analytics.\n\n"
        "Sensor analytics is commercially strong — if you can tell a maintenance team "
        "why a machine broke down, that changes action. But it's constrained by something "
        "we can't control right now: expert availability. We have forty labels out of "
        "sixteen hundred breakdowns. The ML framing is semi-supervised, not pure "
        "clustering, and proving it works requires domain experts to validate the output. "
        "That makes it a slower path to proof.\n\n"
        "Video analytics is the opposite. The output is visual — you press play and you "
        "see whether it's working. It exercises the full ML engineering stack in a single "
        "PoC: model selection, feature engineering, artifact generation, and deployment "
        "design. And it gives us something to put in front of a customer in week one.\n\n"
        "My recommendation: start here, prove the team and the process work, then pursue "
        "sensor analytics as the next engagement once we've secured expert time."
    ),
    # 4. UC1 framing
    (
        "Before we move on, let me share how I'd actually frame the sensor problem — "
        "because the framing matters more than the algorithm choice.\n\n"
        "The naive read is: cluster sixteen hundred breakdowns and find groups. But we "
        "have forty expert labels, and that changes the problem entirely. This isn't "
        "unsupervised exploration — it's semi-supervised root-cause discovery. Those "
        "forty labels are anchors that should shape the neighbourhood structure of the "
        "clustering.\n\n"
        "The right output isn't a set of abstract clusters with silhouette scores. It's "
        "a ranked shortlist of likely failure modes for the unlabeled cases, with "
        "confidence scores, and a queue of low-confidence cases routed back to the expert "
        "for review. That's what creates value — faster diagnosis and more targeted "
        "maintenance.\n\n"
        "You can see on the right a sketch of the pipeline: feature engineering from the "
        "twenty sensor channels, label propagation using the forty anchors, and a review "
        "loop that improves the taxonomy over time."
    ),
    # 5. UC1 solution
    (
        "Zooming in on what I'd actually build — three pillars.\n\n"
        "On the ML side, the first step is feature engineering on the twenty sensor "
        "channels. Each breakdown is a multivariate time series, so I'd extract fixed-"
        "length windows around each event and compute derived features: rolling trend, "
        "variance, spectral energy via FFT, and pairwise cross-sensor correlation. That "
        "gives us a dense feature vector per breakdown that captures both the shape and "
        "the interaction patterns across sensors.\n\n"
        "For the learning algorithm, the key insight is that we're not doing unsupervised "
        "clustering — we have forty labeled anchors. So I'd use scikit-learn's Label "
        "Propagation or Label Spreading, which builds a k-nearest-neighbour graph over "
        "all sixteen hundred points and propagates the known labels through the graph "
        "based on feature similarity. The forty labels shape the neighbourhood structure. "
        "Each unlabeled point gets a soft probability distribution over failure types, "
        "not just a hard assignment — and that confidence score is what drives the review "
        "queue. Points below a confidence threshold get routed back to the domain expert.\n\n"
        "For evaluation, I'd leave-one-out cross-validate on the labeled forty for "
        "macro-F1, but the real north star is expert acceptance rate. If the domain "
        "expert looks at your proposed groupings and says 'that's wrong,' purity scores "
        "don't matter.\n\n"
        "Now let's go deep on the use case I actually built."
    ),
    # 6. Divider
    (
        "So that's the landscape for both use cases. Now I want to shift gears and show "
        "you what I actually built for the video analytics PoC. This is working code — "
        "not slides about what we could do, but artifacts you can inspect right now."
    ),
    # 7. UC2 objective
    (
        "Let me ground this in the business question first, then explain how the ML "
        "actually solves it.\n\n"
        "Customer B wants to know: how many players per team are visible on screen at "
        "the same time? That sounds simple, but it decomposes into three ML sub-problems: "
        "detect all players, figure out which team each one belongs to, and produce stable "
        "counts that don't flicker frame to frame.\n\n"
        "My solution is a two-pass pipeline. In Pass 1, I run YOLOv8s — a pretrained "
        "object detector from the Ultralytics library — on every frame to find people. "
        "I chose the 's' variant over the lighter 'nano' model because it catches players "
        "at distance that nano misses. Each detection goes through a filtering cascade: "
        "confidence above zero point five five, minimum bounding box height, sane aspect "
        "ratio, and critically — a pitch-mask check that verifies the person's feet are "
        "on the green field. That last filter is what removes spectators, coaches, and "
        "ball-boys without any model fine-tuning.\n\n"
        "For each surviving detection, I extract a colour histogram from the jersey area "
        "and collect all of them across the entire video. Then I run K-means clustering "
        "with k equals three — two teams plus an 'other' bucket for keepers and referees. "
        "The reason I cluster globally, not per-frame, is that it keeps team identity "
        "stable: Team A stays Team A throughout the clip.\n\n"
        "Pass 2 re-reads the video, applies the team labels, smooths the counts with a "
        "rolling average, and writes out three artifacts: annotated video, frame-level "
        "CSV, and a text summary."
    ),
    # 8. UC2 proof
    (
        "Here's what one pipeline run actually produces — and let me walk you through "
        "what you're looking at.\n\n"
        "On the left, a frame from the annotated video. Each bounding box is colour-coded "
        "by team — red for Team A, orange for Team B, yellow for the 'other' bucket which "
        "catches keepers and referees. The label above each box shows the team assignment "
        "and the YOLOv8 confidence score. The overlay at the top shows the smoothed "
        "per-team count in real time.\n\n"
        "On the right, the time-series chart generated from frame_stats.csv. The top plot "
        "shows raw versus smoothed counts — you can see the smoothing removes the spikes "
        "without lagging real changes. The bottom plot is a stacked view showing team "
        "composition over time.\n\n"
        "The numbers: six hundred frames, ten FPS, averaging five point seven total "
        "players per frame. Teams are balanced at roughly two point nine each — that's "
        "expected for broadcast footage that follows play. The K-means clustering "
        "assigned the largest cluster as Team A, second-largest as Team B, and the "
        "smallest group as 'other.' Those assignments hold across the entire clip because "
        "the clustering was done globally, not per frame.\n\n"
        "All three artifacts — video, CSV, and summary — come from a single command. "
        "No manual step. That's what makes this deployable."
    ),
    # 9b. ML pipeline detail
    (
        "This diagram shows the full two-pass ML pipeline I built.\n\n"
        "Pass 1 loops through every frame at ten FPS. For each frame, detect_players "
        "runs YOLOv8s and applies the filtering cascade — confidence, height, aspect "
        "ratio, and the pitch-mask foot check via build_pitch_mask. Surviving detections "
        "get a jersey histogram extracted from the central torso strip with grass pixels "
        "masked out — that's extract_jersey_histogram, producing a 128-dimensional "
        "Hue-Saturation vector per player.\n\n"
        "All histograms across the entire clip are collected, then classify_teams runs "
        "K-means with k equals three globally. Clusters are relabeled by size: largest "
        "becomes Team A, second Team B, smallest is the residual bucket for keepers and "
        "referees. This global fit is what keeps team identity stable across the video.\n\n"
        "Pass 2 re-reads the video, applies the per-detection team labels, smooth_counts "
        "applies a centered five-frame rolling average, annotate_frame draws the coloured "
        "boxes and HUD, and generate_summary detects pressure shifts. Three durable "
        "artifacts come out: the annotated video, frame-level CSV, and a text summary.\n\n"
        "The data flow lines show how the grass mask is reused for both detection filtering "
        "and jersey histogram extraction — one computation, two uses."
    ),
    # 10. Cloud architecture
    (
        "Let me show you how this moves from my laptop to a real deployment.\n\n"
        "The architecture is designed around GCP. Videos land in Cloud Storage, which "
        "triggers a Cloud Run or Vertex AI Pipeline job. The inference runs in two passes "
        "— the first pass detects players and extracts jersey features across every frame, "
        "then we cluster globally for stable team identity, and the second pass annotates "
        "and writes output. Versioned artifacts go back to Storage, results flow into "
        "BigQuery for analysis and a dashboard for stakeholders.\n\n"
        "Underneath, there's an operations layer that matters as much as the ML. A model "
        "registry so we know exactly which weights produced which output. CI/CD that gates "
        "every pull request. Monitoring for drift detection — if team counts suddenly spike "
        "on new footage, we want to know whether the footage changed or the model "
        "degraded.\n\n"
        "Everything is containerised, provisioned with Terraform, and scoped per customer "
        "with IAM. The local pipeline is already structured to slot into this."
    ),
    # 10. Engineering impact
    (
        "Now, here's what I think separates a good ML project from a great one: the "
        "engineering decisions that happen after you pick the model.\n\n"
        "I want to highlight three specific fixes that had more impact than the detector "
        "choice itself.\n\n"
        "First, the pitch-foot filter. I built an HSV-based mask of the green pitch and "
        "check whether each detection's feet are actually on the field. That single filter "
        "dropped the average count from seven down to five point seven — it removed "
        "spectators, coaches, and ball-boys without any model fine-tuning.\n\n"
        "Second, jersey histograms. Instead of using mean RGB to identify teams — which "
        "collapses on striped jerseys and logos — I extract a sixteen-by-eight "
        "hue-saturation histogram from the central torso strip, with grass pixels masked "
        "out. Cluster split rate dropped from thirty-eight percent to four percent. Team "
        "identity stays stable.\n\n"
        "Third, temporal smoothing. A five-frame centred rolling average removes "
        "single-frame flicker without lagging real changes. The result is a clean overlay "
        "and a CSV that's actually usable for analysis.\n\n"
        "All three improvements are measured, not anecdotal."
    ),
    # 11. Deployment path
    (
        "For deployment, I'm recommending a batch-first strategy. Let me explain why.\n\n"
        "It's tempting to jump to real-time streaming, but that's premature. The first "
        "thing we need to prove is whether the metric itself is useful to the customer. "
        "Batch processing lets us validate that. Upload a clip, run the pipeline, get "
        "artifacts back. The customer reviews them, tells us what's working and what's "
        "not, and we iterate.\n\n"
        "From a cost perspective, batch is predictable. GPU only spins up during "
        "inference. Artifacts are versioned in Cloud Storage from day one, so every "
        "result is reproducible and auditable.\n\n"
        "The chart on the left shows the smoothed team counts over time — stable, "
        "balanced, and free of the flicker you'd see in raw frame-by-frame detection.\n\n"
        "The path forward: batch for validation, near-real-time for pilot customers who "
        "prove the metric drives decisions, and full streaming only when the economics "
        "justify the infrastructure investment."
    ),
    # 12. Gaps & governance
    (
        "I want to be straightforward about what this PoC does not do yet, and how I "
        "think about risk and governance.\n\n"
        "On the technical side, four known gaps. We don't have persistent tracking across "
        "occlusions — if a player disappears behind another and reappears, we count them "
        "as new. Camera cuts can reset team identity. Third kits or unusual jersey colours "
        "reduce clustering stability. And the green-pitch assumption needs broadening for "
        "artificial turf or poor lighting.\n\n"
        "Each of these is bounded and has a clear solution path on the roadmap.\n\n"
        "On governance — and I want to emphasise this — it's built into the MVP, not "
        "bolted on later. Data rights are tracked with written agreements before any "
        "pilot. Faces are blurred in externally shared artifacts. Every output carries a "
        "run ID that traces back to the exact model version, configuration, and input. "
        "And the system is informational — it surfaces data for humans to interpret, it "
        "does not make decisions autonomously."
    ),
    # 13. Business value
    (
        "Let me talk about where this creates commercial value.\n\n"
        "Broadcasters are the natural first market. They already have the footage, they "
        "need analytics for replay tagging and post-match reporting, and the visual "
        "output speaks for itself in a sales conversation. You show someone the annotated "
        "video, they immediately understand what the product does.\n\n"
        "Clubs and scouts are the second market. Player density and distribution over "
        "time become proxies for pressing intensity, defensive shape, and transition "
        "quality. But this audience needs stronger tracking — persistent player identity, "
        "not just per-frame counts. That's a Phase 2 capability.\n\n"
        "Beyond sports, the same detection primitives apply to adjacent verticals: retail "
        "occupancy, stadium crowd flow, industrial safety. The core engine is reusable.\n\n"
        "The principle: start with the cheapest proof of value — broadcasters, batch "
        "processing, existing footage. Scale only after the first customer validates that "
        "the output changes how they work."
    ),
    # 14. Roadmap
    (
        "Here's the twelve-week delivery roadmap. I've structured it around decision "
        "gates, not just milestones.\n\n"
        "Weeks one through three are foundation. The single most important thing in week "
        "one is locking the success metric with the customer — not detection accuracy in "
        "a vacuum, but the metric they'll use to judge whether this is worth continuing. "
        "We also build the evaluation harness so every subsequent change is measured.\n\n"
        "Week four is the first real gate: an MVP demo on representative customer "
        "footage. If the numbers don't convince the customer at this point, we know early "
        "and can adjust scope.\n\n"
        "Weeks five through eight add robustness: player tracking for persistent "
        "identity, scene-cut handling, and expanded jersey embeddings. This is where the "
        "junior engineer takes ownership of specific feature slices.\n\n"
        "Weeks nine through twelve are deployment readiness: monitoring, alerting, a "
        "runbook, and handover artifacts.\n\n"
        "Each phase ends with an inspectable artifact and a go/no-go decision. No phase "
        "requires committing to the next before seeing results."
    ),
    # 15. Team acceleration
    (
        "The challenge asked specifically how to kick-start a three-person team, so let "
        "me address that directly.\n\n"
        "The senior ML engineer — in this case, me — owns the architecture and the "
        "evaluation framework. In week one, I pair with the junior on their first feature "
        "to establish patterns and code standards. After that, I shift to review and "
        "de-risking: same-day PR reviews, and I take on the parts with the highest "
        "technical uncertainty.\n\n"
        "The junior ML engineer owns a visible, end-to-end slice from day one. Not "
        "busywork — a real feature like the smoothing module or the summary generator. "
        "They learn by extending a working system, not by bootstrapping from scratch. "
        "That builds confidence and velocity at the same time.\n\n"
        "The project manager's job is to unblock us. They secure the two things that "
        "stall ML projects: data access and stakeholder time. They own the demo cadence "
        "— every two weeks, the customer sees working output — and they control scope so "
        "we deliver what was promised.\n\n"
        "By end of week one, the team has three things: a runnable baseline, a named "
        "success metric, and the first customer demo on the calendar."
    ),
    # 16. Recommendation
    (
        "Let me bring it all together with three concrete takeaways.\n\n"
        "What we deliver today: a working proof of concept with annotated video, "
        "frame-level CSV, and summary artifacts. A clear architecture with explicit "
        "trade-offs. And a realistic, cost-controlled deployment path that starts with "
        "batch and scales with proven value.\n\n"
        "What we need from you to move forward: representative video clips with confirmed "
        "data rights. A named owner for the success metric — someone who will look at the "
        "output and say 'this is useful' or 'this misses the point.' And alignment on "
        "pilot scope.\n\n"
        "What gets built next: persistent player tracking, scene-cut handling, and more "
        "robust team embeddings. On the operations side, monitoring, a runbook, and "
        "handover artifacts. And sensor analytics positioned as the follow-on engagement "
        "once expert access is secured.\n\n"
        "That's the path from PoC to pilot to production."
    ),
    # 17. Q&A
    (
        "Thank you. I'm happy to go deeper on any part of this — the technical choices "
        "behind the detection pipeline, the governance framework, the deployment "
        "architecture, the sensor analytics opportunity, or how I'd structure the first "
        "sprint with the team.\n\n"
        "What questions do you have?"
    ),
]

assert len(speaker_notes) == total
for slide, note in zip(prs.slides, speaker_notes):
    slide.notes_slide.notes_text_frame.text = note

prs.save(OUT_PATH)
fix_keynote_slide_size_metadata(OUT_PATH)
print(f"\nSaved {OUT_PATH} | {total} slides")
for i, title in enumerate(slides_meta, start=1):
    print(f"  {i:>2}. {title}")
