"""SECOM Industrial AI architecture diagram -> SVG (fonts embedded) + scene JSON.
Layout: 7-step main flow (vertical) + two side blocks. All geometry in SVG user units (viewBox W x H)."""
import base64, io, json, re, unicodedata
from html import escape
from pathlib import Path
from PIL import ImageFont
from fontTools import subset
from fontTools.ttLib import TTFont

OUT = Path(__file__).parent / 'out'
FONTS = {
    'reg':  '/usr/share/fonts/opentype/inter/Inter-Regular.otf',
    'bold': '/usr/share/fonts/opentype/inter/Inter-Bold.otf',
    'mono': '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
}
SANS = "'SecomSans', 'Inter', 'Segoe UI', Arial, sans-serif"
MONO = "'SecomMono', 'DejaVu Sans Mono', Consolas, monospace"

W = 1000
DEPLOY = '#4B5563'
INK, BODY, SOFT, PAPER = '#111827', '#1F2937', '#374151', '#FFFFFF'
FB = '#5B2A9D'          # feedback / monitoring arrows (dashed + purple)
SIDE_FILL, SIDE_STROKE = '#F3F4F6', '#6B7280'
CODE_FILL = '#EEF1F5'
GROUPS = {  # stroke, header fill, body fill, strip fill
    'DATA':     ('#1D4F91', '#DCE9F8', '#F8FBFE'),
    'AI':       ('#1E6B4B', '#D6EEE1', '#F6FBF8'),
    'DECISION': ('#A24A0B', '#FBE4CF', '#FFFAF5'),
}
STEPS = [
 ('Data Source','Nguồn dữ liệu','590 phép đo quá trình của mỗi sản phẩm (có ô thiếu), kèm thời điểm đo','Prototype: phát lại 314 sản phẩm tập test theo thời gian (data/secom/)','DATA'),
 ('Data Processing','Xử lý dữ liệu','Lọc cột thiếu > 70% → điền trung vị → bỏ cột hằng → chuẩn hoá → giữ 80 đặc trưng','secom_utils.make_preprocessing_steps + SelectKBest (F-test)','DATA'),
 ('AI Model','Mô hình AI','Random Forest đã huấn luyện, có trọng số lớp cho dữ liệu mất cân bằng','artifacts/cost_sensitive/models/rf_k80_d5_leaf5.joblib','AI'),
 ('Prediction / Detection','Dự đoán / phát hiện','Risk score Fail (0–1, chưa hiệu chỉnh); cảnh báo khi risk score ≥ 0,368','secom_decision.fail_scores, predict_batch','AI'),
 ('Decision Support','Hỗ trợ quyết định','Dashboard: trạng thái · risk score · cảnh báo · khuyến nghị giữ sản phẩm / cho qua','app/dashboard.py, secom_decision.recommend_action','DECISION'),
 ('Human / System','Con người xác nhận','Kỹ sư kiểm tra sản phẩm bị cảnh báo: Xác nhận Fail hoặc Bác bỏ cảnh báo','Nút xác nhận trên dashboard; ghi log dashboard_feedback.csv','DECISION'),
 ('Industrial Action','Hành động công nghiệp','Mô phỏng: xác nhận Fail → giữ sản phẩm xử lý. Bác bỏ / không cảnh báo → cho qua','Hệ thống không tự loại sản phẩm; kiểm tra chất lượng hiện có giữ nguyên','DECISION'),
]
FLOWS = ['590 giá trị thô','80 đặc trưng đã chuẩn hoá','risk score','cờ cảnh báo + risk score','cảnh báo + khuyến nghị','quyết định của kỹ sư']
TITLE = 'Kiến trúc giải pháp Industrial AI cho dự đoán lỗi sản xuất bán dẫn (SECOM)'
OFFLINE_TITLE = ['HUẤN LUYỆN VÀ', 'ĐÁNH GIÁ (offline)']
OFFLINE = ['Dữ liệu lịch sử có nhãn Pass/Fail','Chia train/test, cross-validation','So sánh LR và RF',
           'Chọn mô hình + ngưỡng theo chi phí giả định (FP\u00a0=\u00a01, FN\u00a0=\u00a010)','Đánh giá 3 mức trên test']
MON_TITLE = ['GIÁM SÁT VÀ CẢI TIẾN']
MON_A = ('Không cần nhãn:', ['Đầu vào đủ 590 cột và tỷ lệ thiếu','Trôi dạt (drift) đặc trưng và risk score bằng PSI, KS','Tỷ lệ cảnh báo'])
MON_B = ('Cần nhãn:', ['Tỷ lệ cảnh báo được xác nhận','Sản phẩm lỗi bị sót'])
L_PIPE = ['pipeline đã lưu', 'cho bước 2–3', 'và ngưỡng', 'cho bước 4']
L_MON1 = ['đầu vào,', 'risk score,', 'tỷ lệ cảnh báo']
L_MON2 = 'phản hồi của kỹ sư'
L_RET1 = 'mô hình + ngưỡng'
L_RET2 = 'đề xuất huấn luyện lại (người phụ trách quyết định)'

BIND = ['cảnh báo', 'risk score', 'khuyến nghị', 'sản phẩm']
def bind(t):
    for p in BIND: t = t.replace(p, p.replace(' ', '\u00a0'))
    for sym in ('·', '→', '/'): t = t.replace(' ' + sym + ' ', '\u00a0' + sym + ' ')
    return t
STEPS = [(a, b, bind(c), d, e) for a, b, c, d, e in STEPS]
DESC_LINES = {'Decision Support': ['Dashboard: trạng thái · risk score ·', 'cảnh báo · khuyến nghị', 'giữ sản phẩm / cho qua']}
# ---------- metrics ----------
_pil = {k: ImageFont.truetype(v, 80) for k, v in FONTS.items()}
SAFE = 1.03  # Chromium applies GPOS kerning/hinting differently from PIL: keep 3% slack
def tw(s, size, kind='reg'):
    return _pil[kind].getlength(s) / 80 * size * SAFE
def wrap(s, width, size, kind='reg'):
    words, lines, cur = s.split(' '), [], ''
    def pieces(word):  # break over-long words after '/'
        if tw(word, size, kind) <= width: return [word]
        parts, out, cur2 = re.findall(r'[^/.]*[/.]|[^/.]+$', word), [], ''
        for p in parts:
            if cur2 and tw(cur2 + p, size, kind) > width: out.append(cur2); cur2 = p
            else: cur2 += p
        return out + [cur2]
    for w in words:
        ps = pieces(w)
        for k, p in enumerate(ps):
            joiner = '' if k else ' '
            test = (cur + joiner + p) if cur else p
            if cur and tw(test, size, kind) > width:
                lines.append(cur); cur = p
            else:
                cur = test
            if k < len(ps) - 1: lines.append(cur); cur = ''
    if cur: lines.append(cur)
    return lines

def bwrap(s, width, size, kind='reg'):
    """greedy wrap, then shrink the width as far as the line count allows (balanced lines, no orphans)"""
    base = wrap(s, width, size, kind); k = len(base)
    fits = [tw(w_, size, kind) for w_ in s.split(' ') if tw(w_, size, kind) <= width]
    lo, hi = max(20, int(max(fits, default=20)) + 1), width
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(wrap(s, mid, size, kind)) <= k: hi = mid
        else: lo = mid
    return wrap(s, hi, size, kind)

# ---------- scene ----------
S = []       # svg fragments in paint order, by layer
LAYERS = {'strip': [], 'arrows': [], 'boxes': [], 'masks': [], 'text': []}
TEXTS = []   # for checks
def n(v): return f'{v:.1f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v)
def rect(layer, x, y, w, h, fill, stroke='none', sw=1, rx=6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    LAYERS[layer].append(f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
def text(x, y, lines, size, fill=BODY, kind='reg', lh=None, anchor='start', italic=False, box=None, tag=''):
    """y = top of the text block. box=(xmin,xmax) the text must stay inside (checked in Chromium)."""
    lh = lh or round(size * 1.38)
    fam = MONO if kind == 'mono' else SANS
    wt = 700 if kind == 'bold' else 400
    for i, ln in enumerate(lines):
        by = y + i * lh + lh / 2 + size * 0.35
        st = ' font-style="italic"' if italic else ''
        LAYERS['text'].append(f'<text x="{n(x)}" y="{n(by)}" font-family="{fam}" font-size="{size}" font-weight="{wt}"{st} fill="{fill}" text-anchor="{anchor}">{escape(ln)}</text>')
        TEXTS.append(dict(text=ln, x=x, y=y + i * lh, w=tw(ln, size, kind), size=size, kind=kind, anchor=anchor, box=box, tag=tag))
    return len(lines) * lh
def line(x1, y1, x2, y2, color=INK, sw=2.5, dash=None, marker=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    m = f' marker-end="url(#{marker})"' if marker else ''
    LAYERS['arrows'].append(f'<path d="M{n(x1)},{n(y1)} L{n(x2)},{n(y2)}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="butt"{d}{m}/>')
def label(x, y, lines, size=18, color=SOFT, anchor='start', pad=4, kind='reg'):
    lh = 24
    wmax = max(tw(l, size, kind) for l in lines)
    x0 = x if anchor == 'start' else x - wmax
    rect('masks', x0 - pad, y - 2, wmax + 2 * pad, len(lines) * lh + 4, PAPER, rx=2)
    text(x, y, lines, size, color, lh=lh, anchor=anchor)
    return len(lines) * lh

# ---------- geometry ----------
STRIP_W, CX, CW, GAP_X = 24, 44, 556, 148
HDR_W = 148
RX = CX + CW                      # card right edge
SX = RX + GAP_X; SW_ = W - SX     # side column
ARR_GAP = 32
PAD = 10
body_x = CX + HDR_W + 14; body_w = CX + CW - 14 - body_x
SZ = dict(en=21, vi=18, desc=18, code=18, side=18, st=19, note=17)

# card heights
cards = []
for en, vi, desc, code, grp in STEPS:
    dl = bwrap(desc, body_w, SZ['desc'])
    if en in DESC_LINES:
        dl = DESC_LINES[en]; assert ''.join(dl).replace(' ', '') == desc.replace('\u00a0', '').replace(' ', ''), dl
        assert max(tw(l, SZ['desc']) for l in dl) <= body_w, dl
    note = code.startswith('Hệ thống')
    if note:
        cl = bwrap('Ghi chú: ' + code, body_w - 24, SZ['note'])
    else:
        cl = bwrap(code, body_w - 16, SZ['code'], 'mono')
    cards.append((dl, cl, note))
LH_D, LH_C = 24, 24
def card_h(dl, cl, note):
    ch = len(cl) * (23 if note else LH_C) + (0 if note else 10)
    return PAD + len(dl) * LH_D + 8 + ch + PAD
HS = [max(124, (card_h(*c) + 3) // 4 * 4) for c in cards]
Y0 = 64
tops = []; _y = Y0
for h_ in HS: tops.append(_y); _y += h_ + ARR_GAP
bottoms = [t + h_ for t, h_ in zip(tops, HS)]

# ---------- side blocks content ----------
tx_w = SW_ - 32 - 16   # text width inside blocks (bullet indent 16)
def bullets(items, x, y, size=SZ['side'], lh=24, gap=6, width=None):
    width = width or tx_w
    for it in items:
        ls = bwrap(it, width, size)
        LAYERS['boxes'].append(f'<circle cx="{n(x+5)}" cy="{n(y+lh/2)}" r="3.2" fill="{SOFT}"/>')
        text(x + 16, y, ls, size, BODY, lh=lh, box=(x + 16, x + 16 + width))
        y += len(ls) * lh + gap
    return y
CHIP_H = 34
OFF_GAP, MON_GAP = 8, 14
TITLE_BLOCK = lambda tl: 14 + 26 * len(tl) + 8 + 12      # y offset of the first content row
def bl_h(items, gap): return sum(len(bwrap(it, tx_w, SZ['side'])) * 24 + gap for it in items)
def block_height(kind):
    if kind == 'off':
        return TITLE_BLOCK(OFFLINE_TITLE) + bl_h(OFFLINE, OFF_GAP) + 8 + CHIP_H + 14
    h = TITLE_BLOCK(MON_TITLE)
    for hd, items in (MON_A, MON_B): h += 26 + bl_h(items, MON_GAP) + 6
    return h + 8 + CHIP_H + 14
PORT3 = tops[2] + 24
PORT4 = bottoms[3] - 14
PORT6 = tops[5] + 72
RET_GAP = 184
MON_Y = bottoms[3] - 44                 # monitoring block: top just above the step-4 port, bottom = bottom of step 7
MON_B_ = bottoms[6]
H_MON = MON_B_ - MON_Y
OFF_Y = Y0; OFF_B = MON_Y - RET_GAP
H_OFF = OFF_B - OFF_Y
H = bottoms[6]
assert H_OFF >= block_height('off'), (H_OFF, block_height('off'))
assert H_MON >= block_height('mon'), (H_MON, block_height('mon'))
assert PORT3 <= OFF_B - 16 and tops[3] + 12 <= PORT4 <= bottoms[3] - 12 and PORT4 >= MON_Y + 24, (PORT3, OFF_B, PORT4, MON_Y)
assert PORT6 <= MON_B_ - 24, (PORT6, MON_B_)

# ---------- draw ----------
# group strips
spans = {'DATA': (0, 1), 'AI': (2, 3), 'DECISION': (4, 6)}
for g, (a, b) in spans.items():
    c = GROUPS[g][0]
    y1, y2 = tops[a], bottoms[b]
    rect('strip', 0, y1, STRIP_W, y2 - y1, c, rx=6)
    cx, cy = STRIP_W / 2, (y1 + y2) / 2
    LAYERS['text'].append(f'<text transform="translate({n(cx+6)},{n(cy)}) rotate(-90)" font-family="{SANS}" font-size="18" font-weight="700" fill="#FFFFFF" text-anchor="middle" letter-spacing="1.5">{g}</text>')
    TEXTS.append(dict(text=g, x=cx, y=cy, w=tw(g, 18, 'bold') + 8, size=18, kind='bold', anchor='middle', box=None, tag='group', rotated=True, span=y2 - y1))

for i, ((en, vi, desc, code, grp), (dl, cl, note)) in enumerate(zip(STEPS, cards)):
    stroke, head, bodyf = GROUPS[grp]
    t = tops[i]; CH = HS[i]
    focal = (i == 5)
    sw = 3.5 if focal else 1.6
    LAYERS['boxes'].append(f'<rect x="{CX}" y="{t}" width="{CW}" height="{CH}" rx="8" fill="{PAPER}"/>')
    rect('boxes', CX, t, CW, CH, bodyf, stroke, sw, rx=8)
    # header band (clipped by drawing as path with left rounded corners)
    r = 7
    hx, hy, hw, hh = CX + (sw / 2), t + (sw / 2), HDR_W, CH - sw
    LAYERS['boxes'].append(f'<path d="M{n(hx+r)},{n(hy)} H{n(hx+hw)} V{n(hy+hh)} H{n(hx+r)} Q{n(hx)},{n(hy+hh)} {n(hx)},{n(hy+hh-r)} V{n(hy+r)} Q{n(hx)},{n(hy)} {n(hx+r)},{n(hy)} Z" fill="{head}"/>')
    LAYERS['boxes'].append(f'<path d="M{CX+HDR_W},{t+sw/2} V{t+CH-sw/2}" stroke="{stroke}" stroke-width="1.2"/>')
    # number badge straddling the left border
    bx, by = CX, t + CH / 2
    LAYERS['boxes'].append(f'<circle cx="{bx}" cy="{n(by)}" r="15" fill="{stroke}" stroke="{PAPER}" stroke-width="3"/>')
    LAYERS['text'].append(f'<text x="{bx}" y="{n(by+6.6)}" font-family="{SANS}" font-size="19" font-weight="700" fill="#FFFFFF" text-anchor="middle">{i+1}</text>')
    # header text
    hw_txt = HDR_W - 30
    en = en.replace(' / ', '\u00a0/ '); vi = vi.replace(' / ', '\u00a0/ ')
    el = bwrap(en, hw_txt, SZ['en'], 'bold'); vl = bwrap(vi, hw_txt, SZ['vi'])
    eh, vh = len(el) * 26, len(vl) * 23
    top = t + (CH - eh - vh - 6) / 2
    text(CX + 22, top, el, SZ['en'], INK, 'bold', lh=26, box=(CX + 22, CX + HDR_W - 4))
    text(CX + 22, top + eh + 6, vl, SZ['vi'], SOFT, lh=23, box=(CX + 22, CX + HDR_W - 4))
    # body
    y = t + PAD
    text(body_x, y, dl, SZ['desc'], BODY, lh=LH_D, box=(body_x, body_x + body_w)); y += len(dl) * LH_D + 8
    if note:
        rect('boxes', body_x, y + 1, 4, len(cl) * 23 - 2, stroke, rx=2)
        lead = 'Ghi chú:'; lw = tw(lead, SZ['note'], 'bold')
        text(body_x + 14, y, [lead], SZ['note'], INK, 'bold', lh=23, box=(body_x, body_x + body_w))
        text(body_x + 14 + lw + 4, y, [cl[0][len(lead):].strip()], SZ['note'], BODY, lh=23, box=(body_x, body_x + body_w))
        if len(cl) > 1: text(body_x + 14, y + 23, cl[1:], SZ['note'], BODY, lh=23, box=(body_x, body_x + body_w))
    else:
        chip_h = len(cl) * LH_C + 10
        rect('boxes', body_x, y, body_w, chip_h, CODE_FILL, rx=4)
        text(body_x + 8, y + 5, cl, SZ['code'], '#111827', 'mono', lh=LH_C, box=(body_x + 8, body_x + body_w - 8))

# main arrows + labels
ACX = CX + HDR_W // 2 + 40 + 0   # arrow x
ACX = CX + CW // 2
for i, lab in enumerate(FLOWS):
    y1, y2 = bottoms[i], tops[i + 1]
    line(ACX, y1, ACX, y2, INK, 2.5, marker='secom-arrow')
    label(ACX + 12, y1 + (ARR_GAP - 24) / 2, [lab], 18)

# side blocks
def side_block(y, h, title_lines):
    rect('boxes', SX, y, SW_, h, SIDE_FILL, SIDE_STROKE, 1.6, rx=8)
    th = text(SX + 16, y + 14, title_lines, SZ['st'], INK, 'bold', lh=26, box=(SX + 16, SX + SW_ - 16))
    ly = y + 14 + th + 8
    LAYERS['boxes'].append(f'<path d="M{SX+16},{n(ly)} H{SX+SW_-16}" stroke="#C4C9D0" stroke-width="1"/>')
    return ly + 12
def chip(y, txt):
    rect('boxes', SX + 16, y, tw(txt, SZ['code'], 'mono') + 16, CHIP_H, CODE_FILL, rx=4)
    text(SX + 24, y + 5, [txt], SZ['code'], INK, 'mono', lh=24)
yy = side_block(OFF_Y, H_OFF, OFFLINE_TITLE)
spare = H_OFF - block_height('off')
gap = OFF_GAP + min(10, spare // len(OFFLINE))
for it in OFFLINE:
    yy = bullets([it], SX + 16, yy, gap=gap)
chip(OFF_B - 14 - CHIP_H, 'notebook 01 – 05')
assert yy <= OFF_B - 14 - CHIP_H - 2, (yy, OFF_B)

yy = side_block(MON_Y, H_MON, MON_TITLE)
spare = H_MON - block_height('mon')
g1 = max(12, spare // 4); g2 = max(0, spare - g1 - 8)
yy += g1
for k, (hd, items) in enumerate((MON_A, MON_B)):
    if k == 1:
        LAYERS['boxes'].append(f'<path d="M{SX+16},{n(yy+g2/2-6)} H{SX+SW_-16}" stroke="#C4C9D0" stroke-width="1" stroke-dasharray="5 4"/>')
        yy += g2
    yy += text(SX + 16, yy, [hd], SZ['side'], INK, 'bold', lh=26, box=(SX + 16, SX + SW_ - 16))
    yy = bullets(items, SX + 16, yy, gap=MON_GAP) + 6
chip(MON_B_ - 14 - CHIP_H, 'notebook 07')
assert yy <= MON_B_ - 14 - CHIP_H - 2, (yy, MON_B_)

# cross arrows
lab_w = GAP_X - 16
# offline -> step 3 (deployment of the saved model: solid dark-grey, not the online per-product flow)
line(SX, PORT3, RX, PORT3, DEPLOY, 2.5, marker='secom-arrow-gray')
ls = L_PIPE
assert max(tw(l, 18) for l in ls) <= lab_w - 4, ls
label(RX + 10, PORT3 + 10, ls, 18)
# step 4 -> monitoring
line(RX, PORT4, SX, PORT4, FB, 2.5, dash='9 6', marker='secom-arrow-fb')
ls = L_MON1
assert max(tw(l, 18) for l in ls) <= lab_w - 4, ls
label(RX + 10, PORT4 - 10 - len(ls) * 24, ls, 18, FB)
# step 6 -> monitoring
line(RX, PORT6, SX, PORT6, FB, 2.5, dash='9 6', marker='secom-arrow-fb')
ls = bwrap(L_MON2, lab_w - 8, 18)
label(RX + 10, PORT6 - 10 - len(ls) * 24, ls, 18, FB)
# monitoring -> offline: two arrows, labels in separate vertical bands, each hugging its own arrow
AX, BX = SX + 28, SX + SW_ - 24
line(AX, MON_Y, AX, OFF_B, FB, 2.5, dash='9 6', marker='secom-arrow-fb')
line(BX, MON_Y, BX, OFF_B, FB, 2.5, dash='9 6', marker='secom-arrow-fb')
label(AX + 12, OFF_B + 16, [L_RET1], 18, FB)
ls = ['đề xuất huấn luyện', 'lại (người phụ trách', 'quyết định)']
assert ' '.join(ls) == L_RET2 and max(tw(l, 18) for l in ls) <= BX - 12 - (AX + 12), ls
label(BX - 12, MON_Y - 16 - len(ls) * 24, ls, 18, FB, anchor='end')

# legend: horizontal strip at the bottom, three rows x two columns
LEG_Y = bottoms[6] + 20
LAYERS['boxes'].append(f'<path d="M{CX},{LEG_Y} H{W-24}" stroke="#C4C9D0" stroke-width="1"/>')
text(CX, LEG_Y + 8, ['CHÚ GIẢI'], 18, INK, 'bold', lh=24)
def legend_item(x, yc, sample, txt):
    sample(x, yc)
    text(x + 64, yc - 12, [txt], 18, BODY, lh=24, box=(x + 64, x + 64 + 400))
c1, c2 = CX + 110, 596
R1, R2, R3 = LEG_Y + 24, LEG_Y + 58, LEG_Y + 92
legend_item(c1, R1, lambda x, y: line(x, y, x + 52, y, INK, 2.5, marker='secom-arrow'), 'luồng xử lý trực tuyến (mỗi sản phẩm)')
legend_item(c2, R1, lambda x, y: line(x, y, x + 52, y, FB, 2.5, dash='9 6', marker='secom-arrow-fb'), 'phản hồi, giám sát, huấn luyện lại')
legend_item(c1, R2, lambda x, y: line(x, y, x + 52, y, DEPLOY, 2.5, marker='secom-arrow-gray'), 'triển khai mô hình đã lưu')
legend_item(c2, R2, lambda x, y: rect('boxes', x, y - 10, 52, 20, CODE_FILL, '#9CA3AF', 1, rx=4), 'ô xám: nơi nằm trong mã nguồn')
legend_item(c1, R3, lambda x, y: rect('boxes', x, y - 10, 52, 20, '#FFFAF5', GROUPS['DECISION'][0], 3.5, rx=4), 'viền dày: bước có con người quyết định')
H = LEG_Y + 114

# title
text(W / 2, 22, [TITLE], 22, INK, 'bold', lh=30, anchor='middle', box=(0, W))

# ---------- fonts ----------
all_text = ''.join(t['text'] for t in TEXTS) + ''.join(range(32, 127).__iter__().__class__ and '' for _ in [0]) + '0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;()[]/+-=<>≥→·–—%_'
def embed(kind, weight):
    opts = subset.Options(); opts.flavor = 'woff'; opts.layout_features = ['kern', 'liga', 'ccmp', 'locl', 'mark', 'mkmk']; opts.notdef_outline = True
    f = TTFont(FONTS[kind]); s = subset.Subsetter(opts); s.populate(text=all_text); s.subset(f)
    buf = io.BytesIO(); f.flavor = 'woff'; f.save(buf)
    fam = 'SecomMono' if kind == 'mono' else 'SecomSans'
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"@font-face{{font-family:'{fam}';font-weight:{weight};font-style:normal;src:url(data:font/woff;base64,{b64}) format('woff');}}"
css = ''.join([embed('reg', 400), embed('bold', 700), embed('mono', 400)])

defs = (f'<defs><style>{css}</style>'
        f'<marker id="secom-arrow" markerWidth="11" markerHeight="9" refX="10" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><polygon points="0 0, 11 4.5, 0 9" fill="{INK}"/></marker>'
        f'<marker id="secom-arrow-gray" markerWidth="11" markerHeight="9" refX="10" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><polygon points="0 0, 11 4.5, 0 9" fill="{DEPLOY}"/></marker>'
        f'<marker id="secom-arrow-fb" markerWidth="11" markerHeight="9" refX="10" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><polygon points="0 0, 11 4.5, 0 9" fill="{FB}"/></marker></defs>')
DESC = ('Sơ đồ kiến trúc giải pháp Industrial AI: luồng 7 bước từ Data Source đến Industrial Action, '
        'cùng khối huấn luyện và đánh giá offline và khối giám sát và cải tiến.')
body = ''.join(LAYERS[k] and ''.join(LAYERS[k]) for k in ['strip', 'arrows', 'boxes', 'masks', 'text'])
# masks must sit above arrows but below text/boxes that follow; boxes were drawn before masks only for node fills -> reorder: arrows, masks, boxes? keep arrows first
body = ''.join(LAYERS['strip']) + ''.join(LAYERS['arrows']) + ''.join(LAYERS['masks']) + ''.join(LAYERS['boxes']) + ''.join(LAYERS['text'])
H = int(H)
svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="secom-architecture-title secom-architecture-desc" '
       f'width="160mm" height="{n(160*H/W)}mm" viewBox="0 0 {W} {H}">'
       f'<title id="secom-architecture-title">{escape("Kiến trúc giải pháp Industrial AI (SECOM)")}</title><desc id="secom-architecture-desc">{escape(DESC)}</desc>'
       f'{defs}<rect width="{W}" height="{H}" fill="{PAPER}"/>{body}</svg>\n')
svg = unicodedata.normalize('NFC', svg)
(OUT / 'secom_system_architecture.svg').write_text(svg, encoding='utf-8')
json.dump(dict(W=W, H=H, texts=TEXTS), open(OUT / 'scene.json', 'w'), ensure_ascii=False)
print('W,H', W, H, 'CH', CH, 'tops', tops, 'OFF', OFF_Y, OFF_B, 'MON', MON_Y, MON_B_, 'ports', PORT3, PORT4, PORT6, 'svg KB', len(svg) // 1024)
