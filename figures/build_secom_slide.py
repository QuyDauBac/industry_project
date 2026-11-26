"""SECOM Industrial AI architecture - SLIDE version (16:9, landscape, built for presenting).
Same content as build_secom_architecture.py, re-laid out: 7 steps in one row, offline block bottom-left,
monitoring block bottom-right. SVG (fonts embedded) + PNG (2x). Run: python build_secom_slide.py [--no-png]"""
import base64, io, json, re, sys, unicodedata
from html import escape
from pathlib import Path
from PIL import ImageFont
from fontTools import subset
from fontTools.ttLib import TTFont

HERE = Path(__file__).parent
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
FONTS = {
    'reg':  '/usr/share/fonts/opentype/inter/Inter-Regular.otf',
    'bold': '/usr/share/fonts/opentype/inter/Inter-Bold.otf',
    'mono': '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
}
SANS = "'SecomSans', 'Inter', 'Segoe UI', Arial, sans-serif"
MONO = "'SecomMono', 'DejaVu Sans Mono', Consolas, monospace"

W, H = 1920, 1080
INK, BODY, SOFT, PAPER = '#111827', '#1F2937', '#374151', '#FFFFFF'
DEPLOY, FB = '#4B5563', '#5B2A9D'
CODE_FILL = '#EEF1F5'
GROUPS = {  # stroke, header fill, body fill
    'DATA':     ('#1D4F91', '#DCE9F8', '#F8FBFE'),
    'AI':       ('#1E6B4B', '#D6EEE1', '#F6FBF8'),
    'DECISION': ('#A24A0B', '#FBE4CF', '#FFFAF5'),
}
NB = ' '

# ------------------------------------------------------------------ content (same wording as the vertical diagram)
STEPS = [
 dict(en='Data Source', vi='Nguồn dữ liệu', grp='DATA',
      body=['590 phép đo quá trình của mỗi sản phẩm (có ô thiếu), kèm thời điểm đo'],
      chip=[('sans', 'Prototype: phát lại 314 sản phẩm tập test theo thời gian'), ('mono', ['data/secom/'])]),
 dict(en='Data Processing', vi='Xử lý dữ liệu', grp='DATA',
      body=['Lọc cột thiếu > 70%', '→ điền trung vị', '→ bỏ cột hằng', '→ chuẩn hoá', '→ giữ 80 đặc trưng'], tight=True,
      chip=[('mono', ['secom_utils.', 'make_preprocessing_', 'steps', 'SelectKBest', '(F-test)'])]),
 dict(en='AI Model', vi='Mô hình AI', grp='AI',
      body=['Random Forest đã huấn luyện, có trọng số lớp cho dữ liệu mất cân bằng'],
      chip=[('mono', ['artifacts/cost_', 'sensitive/models/', 'rf_k80_d5_leaf5', '.joblib'])]),
 dict(en='Prediction / Detection', vi='Dự đoán / phát hiện', grp='AI',
      body=['Risk score Fail (0–1, chưa hiệu chỉnh)', 'Cảnh báo khi risk score ≥ 0,368'],
      chip=[('mono', ['secom_decision.', 'fail_scores,', 'predict_batch'])]),
 dict(en='Decision Support', vi='Hỗ trợ quyết định', grp='DECISION',
      body=['Dashboard:', '· trạng thái', '· risk score', '· cảnh báo', '· khuyến nghị giữ sản phẩm / cho qua'], tight=True,
      chip=[('mono', ['app/dashboard.py', 'secom_decision.', 'recommend_action'])]),
 dict(en='Human / System', vi='Con người xác nhận', grp='DECISION', thick=True,
      body=['Kỹ sư kiểm tra sản phẩm bị cảnh báo:', 'Xác nhận Fail hoặc Bác bỏ cảnh báo'],
      chip=[('sans', 'Nút xác nhận trên dashboard; ghi log'), ('mono', ['dashboard_', 'feedback.csv'])]),
 dict(en='Industrial Action', vi='Hành động công nghiệp', grp='DECISION',
      body=['Mô phỏng:', 'Xác nhận Fail → giữ sản phẩm xử lý.', 'Bác bỏ / không cảnh báo → cho qua'],
      chip=[('note', 'Hệ thống không tự loại sản phẩm; kiểm tra chất lượng hiện có giữ nguyên')]),
]
FLOWS = [['590 giá trị thô'], ['80 đặc trưng', 'đã chuẩn hoá'], ['risk score'], ['cờ cảnh báo', '+ risk score'],
         ['cảnh báo', '+ khuyến nghị'], ['quyết định', 'của kỹ sư']]
TITLE = 'Kiến trúc giải pháp Industrial AI cho dự đoán lỗi sản xuất bán dẫn (SECOM)'
OFFLINE_TITLE = 'HUẤN LUYỆN VÀ ĐÁNH GIÁ (offline)'
OFFLINE = ['Dữ liệu lịch sử có nhãn Pass/Fail', 'Chia train/test, cross-validation', 'So sánh LR và RF',
           f'Chọn mô hình + ngưỡng theo chi phí giả định (FP{NB}={NB}1, FN{NB}={NB}10)', 'Đánh giá 3 mức trên test']
MON_TITLE = 'GIÁM SÁT VÀ CẢI TIẾN'
MON_A = ('Không cần nhãn:', ['Đầu vào đủ 590 cột và tỷ lệ thiếu', 'Trôi dạt (drift) đặc trưng và risk score bằng PSI, KS', 'Tỷ lệ cảnh báo'])
MON_B = ('Cần nhãn:', ['Tỷ lệ cảnh báo được xác nhận', 'Sản phẩm lỗi bị sót'])
L_PIPE = ['pipeline đã lưu cho', 'bước 2–3 và ngưỡng', 'cho bước 4']
L_MON1 = 'đầu vào, risk score, tỷ lệ cảnh báo'
L_MON2 = 'phản hồi của kỹ sư'
L_RET1 = 'mô hình + ngưỡng'
L_RET2 = ['đề xuất huấn luyện', 'lại (người phụ trách', 'quyết định)']
assert ' '.join(L_RET2) == 'đề xuất huấn luyện lại (người phụ trách quyết định)'

BIND = ['thiếu > 70%', 'cảnh báo', 'risk score', 'khuyến nghị', 'sản phẩm', 'Xác nhận Fail', 'Bác bỏ']
def bind(t):
    for p in BIND: t = t.replace(p, p.replace(' ', NB))
    for sym in ('·', '→', '/'): t = t.replace(' ' + sym + ' ', NB + sym + ' ')
    return t

# ------------------------------------------------------------------ text metrics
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

# ------------------------------------------------------------------ scene
LAYERS = {'arrows': [], 'masks': [], 'boxes': [], 'text': []}
TEXTS = []
def n(v): return f'{v:.1f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v)
def rect(layer, x, y, w, h, fill, stroke='none', sw=1, rx=8, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    LAYERS[layer].append(f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
def text(x, y, lines, size, fill=BODY, kind='reg', lh=None, anchor='start', box=None):
    lh = lh or round(size * 1.35)
    fam = MONO if kind == 'mono' else SANS
    wt = 700 if kind == 'bold' else 400
    for i, ln in enumerate(lines):
        by = y + i * lh + lh / 2 + size * 0.35
        LAYERS['text'].append(f'<text x="{n(x)}" y="{n(by)}" font-family="{fam}" font-size="{size}" font-weight="{wt}" fill="{fill}" text-anchor="{anchor}">{escape(ln)}</text>')
        TEXTS.append(dict(text=ln, x=x, y=y + i * lh, w=tw(ln, size, kind), size=size, kind=kind, anchor=anchor, box=box))
    return len(lines) * lh
def path(d, color, sw=3, dash=None, marker=None):
    ds = f' stroke-dasharray="{dash}"' if dash else ''
    m = f' marker-end="url(#{marker})"' if marker else ''
    LAYERS['arrows'].append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"{ds}{m}/>')
def label(x, y, lines, size=20, color=SOFT, anchor='start', pad=5, bold=False):
    lh = round(size * 1.3)
    wmax = max(tw(l, size, 'bold' if bold else 'reg') for l in lines)
    x0 = x if anchor == 'start' else (x - wmax if anchor == 'end' else x - wmax / 2)
    rect('masks', x0 - pad, y - 2, wmax + 2 * pad, len(lines) * lh + 4, PAPER, rx=3)
    text(x, y, lines, size, color, 'bold' if bold else 'reg', lh=lh, anchor=anchor)
    return len(lines) * lh

# ------------------------------------------------------------------ geometry
M, CWD, GAP = 32, 232, 38
PADX = 14
COLX = [M + i * (CWD + GAP) for i in range(7)]
IN_W = CWD - 2 * PADX
SZ = dict(en=24, vi=20, body=21, chip=16, mono=15, note=16, badge=22)
BODY_LH, PARA_GAP = 27, 6
HDR_H = 126

def prep(s):
    # body lines + chip lines for one card
    body = []
    for p in s['body']:
        body.append(wrap(bind(p), IN_W, SZ['body']) if s.get('tight') else bwrap(bind(p), IN_W, SZ['body']))
    s['_body'] = body
    s['_en'] = bwrap(s['en'], CWD - 54 - 8, SZ['en'], 'bold') if tw(s['en'], SZ['en'], 'bold') > CWD - 62 else [s['en']]
    s['_vi'] = bwrap(s['vi'], CWD - 54 - 8, SZ['vi'])
    chip = []
    for kind, val in s['chip']:
        if kind == 'sans': chip.append(('sans', bwrap(val, IN_W - 8, SZ['chip'])))
        elif kind == 'mono':
            for l in val: assert tw(l, SZ['mono'], 'mono') <= IN_W, (l, tw(l, SZ['mono'], 'mono'))
            chip.append(('mono', val))
        else: chip.append(('note', bwrap('Ghi chú: ' + val, IN_W - 16, SZ['note'])))
    s['_chip'] = chip
    bh = sum(len(b) * BODY_LH for b in body) + (0 if s.get('tight') else PARA_GAP) * (len(body) - 1)
    ch = sum(len(v) * (21 if k == 'mono' else 22) for k, v in chip) + 12 + 4 * (len(chip) - 1)
    s['_bh'], s['_ch'] = bh, ch
for s in STEPS: prep(s)
CARD_H = HDR_H + 12 + max(s['_bh'] for s in STEPS) + 14 + max(s['_ch'] for s in STEPS) + 12
CARD_H = (CARD_H + 3) // 4 * 4
BAR_Y, BAR_H = 90, 34
Y0 = BAR_Y + BAR_H + 6
YB = Y0 + CARD_H                                  # card bottoms
PILL_Y = YB + 14; PILL_H = 58
BLK_Y = YB + 168                                   # offline / monitoring top

# ------------------------------------------------------------------ title + group bars
text(W / 2, 18, [TITLE], 36, INK, 'bold', lh=48, anchor='middle', box=(0, W))
for g, (a, b), lab in [('DATA', (0, 1), 'DATA'), ('AI', (2, 3), 'AI'), ('DECISION', (4, 6), 'DECISION')]:
    x0, x1 = COLX[a], COLX[b] + CWD
    rect('boxes', x0, BAR_Y, x1 - x0, BAR_H, GROUPS[g][0], rx=8)
    text((x0 + x1) / 2, BAR_Y + 2, [lab], 24, '#FFFFFF', 'bold', lh=BAR_H - 4, anchor='middle')

# ------------------------------------------------------------------ cards
for i, s in enumerate(STEPS):
    x, g = COLX[i], s['grp']
    stroke, hfill, bfill = GROUPS[g]
    sw = 4 if s.get('thick') else 2
    rect('boxes', x, Y0, CWD, CARD_H, bfill, stroke, sw, rx=10)
    # header band (clipped look: inner rect with same top radius is overkill; draw band inside the border)
    rect('boxes', x + sw / 2, Y0 + sw / 2, CWD - sw, HDR_H - sw / 2, hfill, 'none', 0, rx=8)
    LAYERS['boxes'].append(f'<line x1="{x + sw / 2}" y1="{Y0 + HDR_H}" x2="{x + CWD - sw / 2}" y2="{Y0 + HDR_H}" stroke="{stroke}" stroke-width="1.5"/>')
    # number badge
    cx_, cy_ = x + 30, Y0 + 32
    LAYERS['boxes'].append(f'<circle cx="{cx_}" cy="{cy_}" r="19" fill="{stroke}"/>')
    text(cx_, cy_ - 15, [str(i + 1)], SZ['badge'], '#FFFFFF', 'bold', lh=30, anchor='middle')
    ty = Y0 + 12
    ty += text(x + 56, ty, s['_en'], SZ['en'], INK, 'bold', lh=28, box=(x + 56, x + CWD - 6))
    text(x + 56, ty + 2, s['_vi'], SZ['vi'], SOFT, lh=24, box=(x + 56, x + CWD - 6))
    # body
    by = Y0 + HDR_H + 14
    for k, para in enumerate(s['_body']):
        text(x + PADX, by, para, SZ['body'], BODY, lh=BODY_LH, box=(x + PADX, x + CWD - PADX))
        by += len(para) * BODY_LH + (0 if s.get('tight') else PARA_GAP)
    # chip (code location) anchored to card bottom
    cy0 = Y0 + CARD_H - 12 - s['_ch'] + 12 - 4
    rect('boxes', x + 8, Y0 + CARD_H - 8 - s['_ch'], CWD - 16, s['_ch'] - 2, CODE_FILL, '#C9CED6', 1, rx=6)
    yy = Y0 + CARD_H - 8 - s['_ch'] + 6
    for kind, val in s['_chip']:
        if kind == 'mono':
            yy += text(x + PADX, yy, val, SZ['mono'], '#1F2937', 'mono', lh=21, box=(x + PADX, x + CWD - PADX))
        elif kind == 'sans':
            yy += text(x + PADX, yy, val, SZ['chip'], SOFT, lh=22, box=(x + PADX, x + CWD - PADX)) + 4
        else:
            LAYERS['boxes'].append(f'<rect x="{x + PADX - 2}" y="{yy + 2}" width="4" height="{len(val) * 22 - 4}" fill="{stroke}"/>')
            yy += text(x + PADX + 8, yy, val, SZ['note'], INK, lh=22, box=(x + PADX + 8, x + CWD - PADX))

# ------------------------------------------------------------------ main flow arrows + data pills
AY = YB - 28
for i in range(6):
    xa, xb = COLX[i] + CWD, COLX[i + 1]
    path(f'M{xa + 6},{AY} L{xb - 6},{AY}', INK, 3, marker='secom-arrow')
    gx = (xa + xb) / 2
    lines = FLOWS[i]
    ph = len(lines) * 25 + 14
    pw = max(tw(l, 20) for l in lines) + 28
    path(f'M{gx},{AY + 4} L{gx},{PILL_Y}', '#9CA3AF', 1.5, dash='3 3')
    rect('boxes', gx - pw / 2, PILL_Y, pw, ph, '#FFFFFF', '#9CA3AF', 1.5, rx=ph / 2 if len(lines) == 1 else 14)
    text(gx, PILL_Y + 7, lines, 20, INK, lh=25, anchor='middle', box=(gx - pw / 2, gx + pw / 2))
    assert pw <= 230, (FLOWS[i], pw)

# ------------------------------------------------------------------ side blocks (bottom)
BLK_B = H - 96
OFF_X0, OFF_X1 = M, 800
MON_X0, MON_X1 = 1060, W - M
def block(x0, x1, title):
    rect('boxes', x0, BLK_Y, x1 - x0, BLK_B - BLK_Y, '#F3F4F6', '#6B7280', 2, rx=12)
    text(x0 + 20, BLK_Y + 10, [title], 25, INK, 'bold', lh=34, box=(x0 + 20, x1 - 20))
    LAYERS['boxes'].append(f'<line x1="{x0 + 20}" y1="{BLK_Y + 52}" x2="{x1 - 20}" y2="{BLK_Y + 52}" stroke="#D1D5DB" stroke-width="1.5"/>')
def bullets(items, x, y, width, size=20, lh=26, gap=5):
    for it in items:
        ls = bwrap(bind(it), width - 22, size)
        text(x, y, ['•'], size, SOFT, lh=lh)
        y += text(x + 22, y, ls, size, BODY, lh=lh, box=(x + 22, x + width)) + gap
    return y
def chip(x, y, txt):
    w = tw(txt, 16, 'mono') + 24
    rect('boxes', x, y, w, 30, CODE_FILL, '#C9CED6', 1, rx=6)
    text(x + 12, y + 3, [txt], 16, '#1F2937', 'mono', lh=24, box=(x + 12, x + w))
# offline
block(OFF_X0, OFF_X1, OFFLINE_TITLE)
yy = bullets(OFFLINE, OFF_X0 + 22, BLK_Y + 64, OFF_X1 - OFF_X0 - 44)
chip(OFF_X1 - 22 - (tw('notebook 01 – 05', 16, 'mono') + 24), BLK_Y + 11, 'notebook 01 – 05')
assert yy - 5 <= BLK_B - 12, ('offline overflow', yy, BLK_B)
# monitoring: two columns
block(MON_X0, MON_X1, MON_TITLE)
colw = (MON_X1 - MON_X0 - 60) // 2
for k, (hd, items) in enumerate((MON_A, MON_B)):
    cx0 = MON_X0 + 22 + k * (colw + 16)
    y2 = BLK_Y + 64
    y2 += text(cx0, y2, [hd], 22, INK, 'bold', lh=32)
    y2 = bullets(items, cx0, y2 + 2, colw)
    assert y2 - 5 <= BLK_B - 12, ('monitor overflow', k, y2, BLK_B)
chip(MON_X1 - 22 - (tw('notebook 07', 16, 'mono') + 24), BLK_Y + 11, 'notebook 07')

# ------------------------------------------------------------------ cross arrows
cx = lambda i: COLX[i] + CWD / 2
# offline -> step 3 (deployment of the saved pipeline + threshold)
X3 = cx(2)
path(f'M{X3},{BLK_Y} L{X3},{YB + 4}', DEPLOY, 3, marker='secom-arrow-gray')
label(X3 + 14, YB + 70, L_PIPE, 20, SOFT)
# step 4 -> monitoring (elbow)
X4, RUN = cx(3), YB + 128
MX = MON_X0 + 150
path(f'M{X4},{YB + 4} L{X4},{RUN - 8} Q{X4},{RUN} {X4 + 8},{RUN} L{MX - 8},{RUN} Q{MX},{RUN} {MX},{RUN + 8} L{MX},{BLK_Y - 2}', FB, 3, dash='10 6', marker='secom-arrow-fb')
label(X4 + 18, RUN - 32, [L_MON1], 20, FB)
# step 6 -> monitoring
X6 = cx(5)
path(f'M{X6},{YB + 4} L{X6},{BLK_Y - 2}', FB, 3, dash='10 6', marker='secom-arrow-fb')
label(X6 + 14, YB + 112, [L_MON2], 20, FB)
# monitoring -> offline (two arrows, literal per brief)
gx0, gx1 = OFF_X1, MON_X0
YA1, YA2 = BLK_Y + 100, BLK_Y + 205
path(f'M{gx1 - 2},{YA1} L{gx0 + 4},{YA1}', FB, 3, dash='10 6', marker='secom-arrow-fb')
label((gx0 + gx1) / 2, YA1 - 34, [L_RET1], 20, FB, anchor='middle')
path(f'M{gx1 - 2},{YA2} L{gx0 + 4},{YA2}', FB, 3, dash='10 6', marker='secom-arrow-fb')
label((gx0 + gx1) / 2, YA2 - 12 - len(L_RET2) * 26, L_RET2, 20, FB, anchor='middle')
assert max(tw(l, 20) for l in L_RET2) <= gx1 - gx0 - 20

# ------------------------------------------------------------------ legend (two rows)
LY1, LY2 = H - 76, H - 44
LAYERS['boxes'].append(f'<line x1="{M}" y1="{LY1 - 10}" x2="{W - M}" y2="{LY1 - 10}" stroke="#C4C9D0" stroke-width="1"/>')
text(M, LY1, ['CHÚ GIẢI'], 19, INK, 'bold', lh=26)
def litem(x, ly, sample, txt):
    sample(x, ly + 13)
    text(x + 70, ly, [txt], 19, BODY, lh=26, box=(x + 70, x + 70 + 420))
    return x + 70 + tw(txt, 19) + 56
x = M + 130
x = litem(x, LY1, lambda a, b: path(f'M{a},{b} L{a + 56},{b}', INK, 3, marker='secom-arrow'), 'luồng xử lý trực tuyến (mỗi sản phẩm)')
x = litem(x, LY1, lambda a, b: path(f'M{a},{b} L{a + 56},{b}', FB, 3, dash='10 6', marker='secom-arrow-fb'), 'phản hồi, giám sát, huấn luyện lại')
x = litem(x, LY1, lambda a, b: path(f'M{a},{b} L{a + 56},{b}', DEPLOY, 3, marker='secom-arrow-gray'), 'triển khai mô hình đã lưu')
assert x - 56 <= W - M, ('legend row1 too wide', x)
x = M + 130
x = litem(x, LY2, lambda a, b: rect('boxes', a, b - 10, 56, 20, CODE_FILL, '#9CA3AF', 1, rx=4), 'ô xám: nơi nằm trong mã nguồn')
x = litem(x, LY2, lambda a, b: rect('boxes', a, b - 10, 56, 20, '#FFFAF5', GROUPS['DECISION'][0], 4, rx=4), 'viền dày: bước có con người quyết định')

# ------------------------------------------------------------------ fonts + write
all_text = ''.join(t['text'] for t in TEXTS) + '0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;()[]/+-=<>≥→·–—%_•'
def embed(kind, weight):
    opts = subset.Options(); opts.flavor = 'woff'; opts.layout_features = ['kern', 'liga', 'ccmp', 'locl', 'mark', 'mkmk']; opts.notdef_outline = True
    f = TTFont(FONTS[kind]); s = subset.Subsetter(opts); s.populate(text=all_text); s.subset(f)
    buf = io.BytesIO(); f.flavor = 'woff'; f.save(buf)
    fam = 'SecomMono' if kind == 'mono' else 'SecomSans'
    return f"@font-face{{font-family:'{fam}';font-weight:{weight};font-style:normal;src:url(data:font/woff;base64,{base64.b64encode(buf.getvalue()).decode()}) format('woff');}}"
css = ''.join([embed('reg', 400), embed('bold', 700), embed('mono', 400)])
def marker(i, c): return (f'<marker id="{i}" markerWidth="12" markerHeight="10" refX="11" refY="5" orient="auto" markerUnits="userSpaceOnUse">'
                          f'<polygon points="0 0, 12 5, 0 10" fill="{c}"/></marker>')
defs = f'<defs><style>{css}</style>{marker("secom-arrow", INK)}{marker("secom-arrow-gray", DEPLOY)}{marker("secom-arrow-fb", FB)}</defs>'
DESC = ('Sơ đồ kiến trúc giải pháp Industrial AI (bản trình chiếu): bảy bước từ Data Source đến Industrial Action trên một hàng, '
        'khối huấn luyện và đánh giá offline và khối giám sát và cải tiến ở phía dưới.')
body = ''.join(LAYERS['arrows']) + ''.join(LAYERS['masks']) + ''.join(LAYERS['boxes']) + ''.join(LAYERS['text'])
svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="secom-slide-title secom-slide-desc" '
       f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<title id="secom-slide-title">Kiến trúc giải pháp Industrial AI (SECOM) - bản trình chiếu</title><desc id="secom-slide-desc">{escape(DESC)}</desc>'
       f'{defs}<rect width="{W}" height="{H}" fill="{PAPER}"/>{body}</svg>\n')
svg = unicodedata.normalize('NFC', svg)
svg_path = OUT / 'secom_system_architecture_slide.svg'
svg_path.write_text(svg, encoding='utf-8')
json.dump(dict(W=W, H=H, texts=TEXTS), open(OUT / 'scene_slide.json', 'w'), ensure_ascii=False)
print('CARD_H', CARD_H, 'Y0', Y0, 'YB', YB, 'BLK_Y', BLK_Y, 'BLK_B', BLK_B, 'svg KB', len(svg) // 1024)

if '--no-png' not in sys.argv:
    from playwright.sync_api import sync_playwright
    html = f'<html><body style="margin:0;background:#fff">{svg.split("?>", 1)[1]}</body></html>'
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={'width': W, 'height': H}, device_scale_factor=2)
        pg.set_content(html); pg.wait_for_timeout(500); pg.evaluate('document.fonts.ready')
        pg.screenshot(path=str(OUT / 'secom_system_architecture_slide.png'), clip={'x': 0, 'y': 0, 'width': W, 'height': H})
        b.close()
    print('png ok')
