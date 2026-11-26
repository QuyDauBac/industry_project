"""SECOM Industrial AI architecture - SIMPLE slide version: only the 7 steps of the brief, one short line each.
SVG (fonts embedded) + PNG (2x). Run: python build_secom_simple.py [--no-png]"""
import base64, io, sys, unicodedata
from html import escape
from pathlib import Path
from PIL import ImageFont
from fontTools import subset
from fontTools.ttLib import TTFont

OUT = Path(__file__).parent / 'out'; OUT.mkdir(exist_ok=True)
FONTS = {'reg': '/usr/share/fonts/opentype/inter/Inter-Regular.otf',
         'bold': '/usr/share/fonts/opentype/inter/Inter-Bold.otf'}
SANS = "'SecomSans', 'Inter', 'Segoe UI', Arial, sans-serif"
W, H = 1920, 1080
INK, BODY, SOFT, PAPER = '#111827', '#1F2937', '#4B5563', '#FFFFFF'
GROUPS = {'DATA': ('#1D4F91', '#DCE9F8', '#F8FBFE'),
          'AI': ('#1E6B4B', '#D6EEE1', '#F6FBF8'),
          'DECISION': ('#A24A0B', '#FBE4CF', '#FFFAF5')}
NB = ' '

TITLE = 'Kiến trúc giải pháp Industrial AI cho dự đoán lỗi sản xuất bán dẫn (SECOM)'
STEPS = [
    ('Data Source', 'Nguồn dữ liệu', '590 phép đo quá trình của mỗi sản phẩm', 'DATA'),
    ('Data Processing', 'Xử lý dữ liệu', 'Xử lý ô thiếu, chuẩn hoá, chọn 80 đặc trưng', 'DATA'),
    ('AI Model', 'Mô hình AI', 'Random Forest', 'AI'),
    ('Prediction / Detection', 'Dự đoán / phát hiện', 'Risk score Fail; cảnh báo khi risk score ≥ 0,368', 'AI'),
    ('Decision Support', 'Hỗ trợ quyết định', 'Dashboard: trạng thái, risk score, khuyến nghị', 'DECISION'),
    ('Human / System', 'Con người xác nhận', 'Kỹ sư xác nhận Fail hoặc bác bỏ cảnh báo', 'DECISION'),
    ('Industrial Action', 'Hành động công nghiệp', 'Giữ sản phẩm để xử lý hoặc cho qua', 'DECISION'),
]
BIND = ['cảnh báo', 'risk score', 'khuyến nghị', 'sản phẩm', 'Risk score', 'Random Forest', 'xác nhận Fail', 'bác bỏ', 'giữ sản phẩm', 'cho qua', 'chọn 80', 'đặc trưng']
def bind(t):
    for p in BIND: t = t.replace(p, p.replace(' ', NB))
    return t

_pil = {k: ImageFont.truetype(v, 80) for k, v in FONTS.items()}
SAFE = 1.03
def tw(s, size, kind='reg'): return _pil[kind].getlength(s) / 80 * size * SAFE
def wrap(s, width, size, kind='reg'):
    lines, cur = [], ''
    for w in s.split(' '):
        test = (cur + ' ' + w) if cur else w
        if cur and tw(test, size, kind) > width: lines.append(cur); cur = w
        else: cur = test
    if cur: lines.append(cur)
    return lines
def bwrap(s, width, size, kind='reg'):
    k = len(wrap(s, width, size, kind))
    fits = [tw(w, size, kind) for w in s.split(' ') if tw(w, size, kind) <= width]
    lo, hi = max(20, int(max(fits, default=20)) + 1), width
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(wrap(s, mid, size, kind)) <= k: hi = mid
        else: lo = mid
    return wrap(s, hi, size, kind)

L = {'arrows': [], 'boxes': [], 'text': []}
TEXTS = []
def n(v): return f'{v:.1f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v)
def rect(x, y, w, h, fill, stroke='none', sw=1, rx=12):
    L['boxes'].append(f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def text(x, y, lines, size, fill=BODY, bold=False, lh=None, anchor='start', box=None):
    lh = lh or round(size * 1.3)
    for i, ln in enumerate(lines):
        by = y + i * lh + lh / 2 + size * 0.35
        L['text'].append(f'<text x="{n(x)}" y="{n(by)}" font-family="{SANS}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{fill}" text-anchor="{anchor}">{escape(ln)}</text>')
        w = tw(ln, size, 'bold' if bold else 'reg')
        if box:
            x0 = x if anchor == 'start' else (x - w / 2 if anchor == 'middle' else x - w)
            assert box[0] - 1 <= x0 and x0 + w <= box[1] + 1, ('overflow', ln, x0, w, box)
        TEXTS.append(dict(text=ln, size=size))
    return len(lines) * lh
def arrow(x1, y, x2, color=INK):
    L['arrows'].append(f'<path d="M{n(x1)},{n(y)} L{n(x2)},{n(y)}" fill="none" stroke="{color}" stroke-width="4" marker-end="url(#ar)"/>')

# ---- geometry
M, GAP, CW = 40, 40, 236                       # 7*236 + 6*40 = 1892 -> margins 14 ... recomputed below
CW = (W - 2 * M - 6 * GAP) // 7                # 228
COLX = [M + i * (CW + GAP) for i in range(7)]
PADX = 18; IN_W = CW - 2 * PADX
SZ = dict(en=32, vi=23, body=26)
for st in STEPS:
    assert max(tw(w, SZ['en'], 'bold') for w in st[0].split(' ')) <= IN_W - 4, st[0]
EN = [['Prediction /', 'Detection'] if s[0].startswith('Prediction') else bwrap(s[0], IN_W, SZ['en'], 'bold') for s in STEPS]
VI = [bwrap(s[1], IN_W, SZ['vi']) for s in STEPS]
BO = [bwrap(bind(s[2]), IN_W, SZ['body']) for s in STEPS]
EN_LH, VI_LH, BO_LH = 40, 30, 37
HDR = 24 + 46 + 16 + max(len(e) for e in EN) * EN_LH + 6 + max(len(v) for v in VI) * VI_LH + 20   # badge + names
CARD_H = HDR + 24 + max(len(b) for b in BO) * BO_LH + 30
CARD_H = (CARD_H + 3) // 4 * 4
BAR_H = 44
TOTAL = BAR_H + 12 + CARD_H
TOP = 215                                        # below title
Y_BAR = TOP; Y0 = TOP + BAR_H + 12
print('CARD_H', CARD_H, 'HDR', HDR, 'bottom', Y0 + CARD_H)

text(W / 2, 70, [TITLE], 42, INK, True, lh=56, anchor='middle', box=(0, W))

for g, (a, b) in [('DATA', (0, 1)), ('AI', (2, 3)), ('DECISION', (4, 6))]:
    x0, x1 = COLX[a], COLX[b] + CW
    rect(x0, Y_BAR, x1 - x0, BAR_H, GROUPS[g][0], rx=10)
    text((x0 + x1) / 2, Y_BAR + 2, [g], 28, '#FFFFFF', True, lh=BAR_H - 4, anchor='middle')

for i, (en, vi, body, g) in enumerate(STEPS):
    x = COLX[i]; stroke, hfill, bfill = GROUPS[g]
    thick = (i == 5)
    sw = 5 if thick else 2.5
    rect(x, Y0, CW, CARD_H, bfill, stroke, sw, rx=14)
    rect(x + sw / 2, Y0 + sw / 2, CW - sw, HDR - sw / 2, hfill, 'none', 0, rx=12)
    L['boxes'].append(f'<line x1="{n(x + sw / 2)}" y1="{Y0 + HDR}" x2="{n(x + CW - sw / 2)}" y2="{Y0 + HDR}" stroke="{stroke}" stroke-width="1.5"/>')
    cx_, cy_ = x + PADX + 23, Y0 + 24 + 23
    L['boxes'].append(f'<circle cx="{n(cx_)}" cy="{n(cy_)}" r="23" fill="{stroke}"/>')
    text(cx_, cy_ - 18, [str(i + 1)], 28, '#FFFFFF', True, lh=36, anchor='middle')
    ty = Y0 + 24 + 46 + 16
    ty += text(x + PADX, ty, EN[i], SZ['en'], INK, True, lh=EN_LH, box=(x + PADX, x + CW - PADX))
    text(x + PADX, ty + 6, VI[i], SZ['vi'], SOFT, lh=VI_LH, box=(x + PADX, x + CW - PADX))
    text(x + PADX, Y0 + HDR + 24, BO[i], SZ['body'], BODY, lh=BO_LH, box=(x + PADX, x + CW - PADX))

AY = Y0 + 69
for i in range(6):
    arrow(COLX[i] + CW + 6, AY, COLX[i + 1] - 6)

# legend (one line, centered)
LY = Y0 + CARD_H + 80
items = [('arrow', 'luồng xử lý của từng sản phẩm'), ('thick', 'viền dày: bước có con người quyết định')]
total = sum(70 + tw(t, 22) for _, t in items) + 60
x = (W - total) / 2
for kind, t in items:
    if kind == 'arrow': arrow(x, LY + 15, x + 56)
    else: rect(x, LY + 3, 56, 24, '#FFFAF5', GROUPS['DECISION'][0], 5, rx=5)
    text(x + 72, LY, [t], 22, BODY, lh=30)
    x += 72 + tw(t, 22) + 60

# fonts
all_text = ''.join(t['text'] for t in TEXTS) + '0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;()/+-=<>≥→·–%'
def embed(kind, weight):
    o = subset.Options(); o.flavor = 'woff'; o.layout_features = ['kern', 'liga', 'ccmp', 'locl', 'mark', 'mkmk']; o.notdef_outline = True
    f = TTFont(FONTS[kind]); s = subset.Subsetter(o); s.populate(text=all_text); s.subset(f)
    b = io.BytesIO(); f.flavor = 'woff'; f.save(b)
    return f"@font-face{{font-family:'SecomSans';font-weight:{weight};font-style:normal;src:url(data:font/woff;base64,{base64.b64encode(b.getvalue()).decode()}) format('woff');}}"
css = embed('reg', 400) + embed('bold', 700)
defs = (f'<defs><style>{css}</style><marker id="ar" markerWidth="14" markerHeight="12" refX="13" refY="6" orient="auto" markerUnits="userSpaceOnUse">'
        f'<polygon points="0 0, 14 6, 0 12" fill="{INK}"/></marker></defs>')
DESC = 'Sơ đồ kiến trúc Industrial AI gồm bảy bước: Data Source, Data Processing, AI Model, Prediction / Detection, Decision Support, Human / System, Industrial Action.'
svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<title id="t">Kiến trúc giải pháp Industrial AI (SECOM) - bản đơn giản</title><desc id="d">{escape(DESC)}</desc>{defs}'
       f'<rect width="{W}" height="{H}" fill="{PAPER}"/>{"".join(L["arrows"])}{"".join(L["boxes"])}{"".join(L["text"])}</svg>\n')
svg = unicodedata.normalize('NFC', svg)
(OUT / 'secom_system_architecture_simple.svg').write_text(svg, encoding='utf-8')
print('svg KB', len(svg) // 1024)
if '--no-png' not in sys.argv:
    from playwright.sync_api import sync_playwright
    html = f'<html><body style="margin:0;background:#fff">{svg.split("?>", 1)[1]}</body></html>'
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={'width': W, 'height': H}, device_scale_factor=2)
        pg.set_content(html); pg.wait_for_timeout(500); pg.evaluate('document.fonts.ready')
        pg.screenshot(path=str(OUT / 'secom_system_architecture_simple.png'), clip={'x': 0, 'y': 0, 'width': W, 'height': H})
        b.close()
    print('png ok')
