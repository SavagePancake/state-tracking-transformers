"""Build the one-slide project preview in the visual style of the reference deck.

python make_slide.py reference.pptx summary.json script.txt out.pptx

The reference deck is used as the template (its theme, master and the header band of its
"Takeaways" slide), every other slide is dropped, and the content is rebuilt from scratch.
"""
import json, re, sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

REF, SUMMARY, SCRIPT, OUT = sys.argv[1:5]

FONT = "Tinos"
INK, MUTED = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x4D, 0x4D, 0x4D)
CARD, CARD_LINE = RGBColor(0xF4, 0xF7, 0xFD), RGBColor(0xA4, 0xC2, 0xF4)
BLUE, ORANGE, GRAY = RGBColor(0x3C, 0x78, 0xD8), RGBColor(0xE6, 0x91, 0x38), RGBColor(0x9E, 0x9E, 0x9E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation(REF)

# ---- keep only the "Takeaways" slide (header band + title placeholder) --------------
sld_ids = prs.slides._sldIdLst
keep = None
for sld_id, slide in zip(list(sld_ids), list(prs.slides)):
    if keep is None and slide.shapes.title is not None and slide.shapes.title.text.strip() == "Takeaways":
        keep = slide
        continue
    prs.part.drop_rel(sld_id.rId)
    sld_ids.remove(sld_id)
slide = keep
for shp in list(slide.shapes)[2:]:          # [0] = header band, [1] = title placeholder
    shp._element.getparent().remove(shp._element)


# ---- helpers ----------------------------------------------------------------------
def set_run(run, size, color=INK, bold=False, italic=False, baseline=None):
    f = run.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs", "a:sym"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)
    if baseline:
        rpr.set("baseline", str(baseline))


def add_rich(par, text, size, color=INK, bold=False, italic=False):
    """Mini markup: x_{t-1} or x_t -> subscript,  **bold**."""
    tokens = re.split(r"(\*\*.+?\*\*|_\{[^}]*\}|_[A-Za-z0-9])", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**"):
            set_run(par.add_run(), size, color, True, italic); par.runs[-1].text = tok[2:-2]
        elif tok.startswith("_{"):
            r = par.add_run(); r.text = tok[2:-1]; set_run(r, size, color, bold, italic, -25000)
        elif tok.startswith("_"):
            r = par.add_run(); r.text = tok[1:]; set_run(r, size, color, bold, italic, -25000)
        else:
            r = par.add_run(); r.text = tok; set_run(r, size, color, bold, italic)


def textbox(x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None, line_spacing=1.1):
    """paras: list of (text, size, dict(color, bold, italic, align, space_after))"""
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, (text, size, opt) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opt.get("align", PP_ALIGN.LEFT)
        p.line_spacing = line_spacing
        p.space_after = Pt(opt.get("space_after", 0))
        add_rich(p, text, size, opt.get("color", INK), opt.get("bold", False), opt.get("italic", False))
    return tb


def no_theme_style(shp):
    """Drop the theme style reference so the shape gets no theme shadow or outline."""
    st = shp._element.find(qn("p:style"))
    if st is not None:
        shp._element.remove(st)


def card(x, y, w, h, name):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    no_theme_style(shp)
    shp.name = name
    shp.fill.solid(); shp.fill.fore_color.rgb = CARD
    shp.line.color.rgb = CARD_LINE; shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def badge(x, y, text, color, name, w=None):
    w = w or Inches(0.32 + 0.105 * len(text))
    h = Inches(0.3)
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    no_theme_style(shp)
    shp.name = name
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text; set_run(r, 13, WHITE, bold=True)
    return w


# ---- title -------------------------------------------------------------------------
title = slide.shapes.title
title.text_frame.paragraphs[0].runs[0].text = "Adding State Tracking to Transformers"

IN = 914400
M = int(0.45 * IN)                       # side margin
TOP = int(1.45 * IN)
BOTTOM = int(7.5 * IN) - int(0.4 * IN)
GAP = int(0.25 * IN)
LEFT_W = int(6.35 * IN)
RX = M + LEFT_W + GAP
RW = int(13.333 * IN) - M - RX

# ---- left: results card with a native chart -----------------------------------------
summary = json.load(open(SUMMARY))
TASKS = [("parity", "Parity"), ("s3", "S3 permutations"), ("dyck", "Dyck-3 brackets")]
ARCHS = [("base", "Transformer", GRAY), ("state", "State-Tracking", BLUE), ("stack", "Stack + State", ORANGE)]

card(M, TOP, LEFT_W, BOTTOM - TOP, "Results card")
pad = int(0.22 * IN)
textbox(M + pad, TOP + int(0.16 * IN), LEFT_W - 2 * pad, int(0.75 * IN), [
    ("Early results: does it generalize to longer inputs?", 19, {"bold": True}),
    ("Trained on length-32 sequences, tested on length 128", 13, {"color": MUTED, "italic": True}),
], name="Results heading")

cd = CategoryChartData()
cd.categories = [t[1] for t in TASKS]
for arch, label, _ in ARCHS:
    cd.add_series(label, [summary[f"{t}|{arch}|eval"]["mean"][-1] for t, _ in TASKS])
cy0 = TOP + int(1.0 * IN)
ch_h = BOTTOM - cy0 - int(0.85 * IN)
gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(M + int(0.1 * IN)), Emu(cy0),
                            Emu(LEFT_W - int(0.2 * IN)), Emu(ch_h), cd)
gf.name = "Accuracy chart"
chart = gf.chart
chart.font.name, chart.font.size = FONT, Pt(12)
chart.font.color.rgb = MUTED
chart.has_legend = True
chart.legend.position = XL_LEGEND_POSITION.TOP
chart.legend.include_in_layout = False
chart.legend.font.size = Pt(12)
chart.legend.font.color.rgb = INK
plot = chart.plots[0]
plot.gap_width, plot.overlap = 60, -8
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = '0%', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.color.rgb = Pt(11), INK
for s, (_, _, color) in zip(plot.series, ARCHS):
    s.format.fill.solid(); s.format.fill.fore_color.rgb = color
    s.format.line.fill.background()
va = chart.value_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 1.12, 0.25
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = '0%', False
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE3, 0xE3)
va.format.line.fill.background()
va.has_title = True
va.axis_title.text_frame.text = "accuracy at 4× length"
for p in va.axis_title.text_frame.paragraphs:
    for r in p.runs:
        set_run(r, 12, MUTED)
ca = chart.category_axis
ca.format.line.color.rgb = RGBColor(0xB7, 0xB7, 0xB7)
ca.tick_labels.font.size, ca.tick_labels.font.color.rgb = Pt(13), INK

def pct(v):
    return f"{v * 100:.1f}%" if 0.99 <= v < 0.9995 else f"{round(v * 100)}%"


base_id = {t: pct(summary[f"{t}|base|eval"]["mean"][0]) for t, _ in TASKS}
seeds = summary["parity|base|eval"]["n_seeds"]
textbox(M + pad, BOTTOM - int(0.78 * IN), LEFT_W - 2 * pad, int(0.66 * IN), [
    (f"At length 32 both new models score 100%; the standard transformer gets {base_id['parity']} (parity), "
     f"{base_id['s3']} (S3) and {base_id['dyck']} (brackets). Per-token accuracy, 2-layer models (d = 64), "
     f"mean of {seeds} seeds. Chance: 50% parity, 17% S3.",
     11, {"color": MUTED, "italic": True}),
], name="Chart caption")

# ---- right: the three architectures --------------------------------------------------
cards = [
    dict(name="Baseline", badge="Baseline", color=GRAY, title="Standard Transformer",
         eqs=["q_t, k_t, v_t = W_{Q,K,V} x_t"],
         desc="No memory between steps: each token re-reads the whole prefix.",
         h=1.30),
    dict(name="Architecture 1", badge="New 1", color=BLUE, title="State-Tracking Transformer",
         eqs=["s_t = A(x_t) s_{t−1} + b(x_t)",
              "z_t = [x_t ; s_t],   q_t, k_t, v_t = W_{Q,K,V} z_t"],
         desc="A small recurrent state rides along with every token, like an extra word that keeps a running "
              "summary. Linear in s, so it still trains in parallel (prefix scan).",
         h=1.74),
    dict(name="Architecture 2", badge="New 2", color=ORANGE, title="Stack + State Transformer",
         eqs=["a_t = softmax(W_a [x_t ; s_t ; r_{t−1}])   push / pop / no-op",
              "p_t = t  |  P[p_{t−1}]  |  p_{t−1},    r_t = u[p_t]",
              "z_t = [x_t ; s_t ; r_t],   e_{ti} = q_t·k_i / √d_k + λ_t m_{ti}"],
         desc="Adds a pointer stack for nested structure (context-free languages), and attention "
              "leans toward tokens still on the stack.",
         h=2.10),
]
total = sum(c["h"] for c in cards)
gap = ((BOTTOM - TOP) / IN - total) / (len(cards) - 1)
y = TOP
for c in cards:
    h = int(c["h"] * IN)
    card(RX, y, RW, h, f"{c['name']} card")
    bx, by = RX + int(0.18 * IN), y + int(0.15 * IN)
    bw = badge(bx, by, c["badge"], c["color"], f"{c['name']} badge")
    textbox(bx + bw + int(0.14 * IN), by - int(0.03 * IN), RW - bw - int(0.5 * IN), int(0.36 * IN),
            [(c["title"], 17, {"bold": True})], anchor=MSO_ANCHOR.MIDDLE, name=f"{c['name']} title")
    paras = [(e, 14, {"italic": True, "space_after": 1}) for e in c["eqs"]]
    paras[-1][2]["space_after"] = 4
    paras.append((c["desc"], 12.5, {"color": MUTED}))
    textbox(bx, by + int(0.42 * IN), RW - int(0.36 * IN), h - int(0.62 * IN), paras,
            name=f"{c['name']} body", line_spacing=1.05)
    y += h + int(gap * IN)

# ---- speaker notes ----------------------------------------------------------------
notes = slide.notes_slide.notes_text_frame
notes.text = open(SCRIPT).read().strip()

prs.save(OUT)
print("saved", OUT)
