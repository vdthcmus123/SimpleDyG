"""Four added final-term slides: discrete-time and continuous-time architectures (hand-drawn SVG)
and a two-slide demo of SimpleDyG link prediction on real UCI test users (data/demo_uci.json)."""
import json
from html import escape
from pathlib import Path

NAVY, SKY, LABEL, LIGHT, BORDER, SLATE = '#0f172a', '#0ea5e9', '#0284c7', '#e0f2fe', '#e2e8f0', '#94a3b8'
ORANGE, TEAL, VIOLET, GREEN, RED, INK = '#f97316', '#0d9488', '#8b5cf6', '#16a34a', '#dc2626', '#334155'


# ---------------------------------------------------------------- svg helpers
def rect(x, y, w, h, fill='#fff', stroke=BORDER, r=8, sw=1, dash=None, extra=''):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} {extra}/>'


def text(x, y, s, size=14, weight=400, fill=INK, anchor='start', italic=False):
    st = ' font-style="italic"' if italic else ''
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{st}>{s}</text>'


def line(x1, y1, x2, y2, stroke=SLATE, sw=1.6, dash=None, arrow=False):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    m = ' marker-end="url(#ah)"' if arrow else ''
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{d}{m}/>'


def arrow_path(d, stroke=SLATE, sw=1.8):
    return f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" marker-end="url(#ah)"/>'


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{SLATE}"/></marker>'
        '<marker id="ahs" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{SKY}"/></marker></defs>')


def svg_wrap(w, h, body, show_h=None):
    show_h = show_h or h
    show_w = round(w * show_h / h)
    return (f'<svg viewBox="0 0 {w} {h}" style="width:{show_w}px;height:{show_h}px;display:block;margin:0 auto" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="Inter, sans-serif">{DEFS}{body}</svg>')


POS = {'A': (-46, -22), 'B': (-8, -32), 'C': (34, -20), 'D': (-36, 22), 'E': (4, 16), 'F': (46, 26)}


def small_graph(cx, cy, edges, dashed=(), hl=()):
    out = []
    for a, b in edges:
        (x1, y1), (x2, y2) = POS[a], POS[b]
        out.append(line(cx + x1, cy + y1, cx + x2, cy + y2, stroke='#64748b', sw=1.6))
    for a, b in dashed:
        (x1, y1), (x2, y2) = POS[a], POS[b]
        out.append(line(cx + x1, cy + y1, cx + x2, cy + y2, stroke=ORANGE, sw=2.4, dash='5 4'))
    for k, (x, y) in POS.items():
        out.append(f'<circle cx="{cx + x}" cy="{cy + y}" r="7.5" fill="{SKY if k in hl else "#fff"}" stroke="{NAVY}" stroke-width="1.4"/>')
    return ''.join(out)


# ---------------------------------------------------------------- discrete-time
def discrete_svg():
    W, H = 1108, 262
    b = []
    cols = [(95, 'G¹', [('A', 'B'), ('B', 'C'), ('A', 'D'), ('D', 'E')]),
            (285, 'G²', [('A', 'B'), ('B', 'E'), ('C', 'F'), ('D', 'E'), ('E', 'F')]),
            (475, '…', None),
            (665, 'Gᵀ⁻¹', [('B', 'C'), ('C', 'F'), ('E', 'F'), ('A', 'E'), ('B', 'E')])]
    for cx, name, edges in cols:
        if edges is None:
            b.append(text(cx, 60, '…', 34, 700, SLATE, 'middle'))
            b.append(text(cx, 140, '…', 26, 700, SLATE, 'middle'))
            b.append(text(cx, 182, '…', 26, 700, SLATE, 'middle'))
            continue
        b.append(rect(cx - 82, 4, 164, 98))
        b.append(text(cx - 72, 22, f'Snapshot {name}', 13.5, 700, NAVY))
        b.append(small_graph(cx, 64, edges))
        b.append(line(cx, 102, cx, 116, arrow=True))
        b.append(rect(cx - 74, 118, 148, 34, LIGHT, '#7dd3fc'))
        b.append(text(cx, 140, 'GNN · GCN / GAT', 14, 700, NAVY, 'middle'))
        b.append(line(cx, 152, cx, 164, arrow=True))
        for i in range(5):
            b.append(rect(cx - 30 + i * 12, 166, 10, 22, ['#bae6fd', '#7dd3fc', '#38bdf8', '#0ea5e9', '#0284c7'][(i + cx // 7) % 5], 'none', 2))
        b.append(text(cx + 36, 182, 'H' + (name[1:] if len(name) > 1 else ''), 13, 700, LABEL))
        b.append(line(cx, 190, cx, 204, arrow=True))
    for x1, x2 in ((169, 211), (359, 401), (549, 591)):
        b.append(line(x1, 135, x2, 135, stroke=SKY, sw=1.4, dash='4 3'))
    b.append(text(475, 116, 'GNN chia sẻ trọng số', 11.5, 600, LABEL, 'middle'))
    b.append(rect(14, 206, 742, 52, NAVY, NAVY, 10))
    b.append(text(28, 227, 'Mô hình thời gian trên chuỗi embedding H¹ … Hᵀ⁻¹', 14.5, 700, '#fff'))
    b.append(text(28, 247, 'RNN / LSTM (EvolveGCN: RNN cập nhật trọng số GCN) · self-attention theo thời gian (DySAT)', 12.5, 400, '#cbd5e1'))
    b.append(arrow_path('M756,232 L800,232', SKY))
    b.append(rect(802, 206, 104, 52, '#fff', SKY, 8, 1.6))
    b.append(text(854, 228, 'z_u, z_v', 14, 700, NAVY, 'middle'))
    b.append(text(854, 246, 'embedding cuối', 11.5, 400, '#64748b', 'middle'))
    b.append(arrow_path('M906,232 L938,232', SKY))
    b.append(rect(940, 200, 160, 60, LIGHT, '#7dd3fc', 8))
    b.append(text(1020, 220, 'Decoder', 14, 700, NAVY, 'middle'))
    b.append(text(1020, 240, 'ŷ_uv = σ(z_uᵀ z_v)', 13.5, 600, LABEL, 'middle'))
    b.append(text(1020, 255, 'cho mọi cặp (u, v)', 11, 400, '#64748b', 'middle'))
    b.append(arrow_path('M1020,200 L1020,124', SKY))
    b.append(rect(930, 4, 172, 116, '#fff7ed', '#fdba74', 8, 1.4))
    b.append(text(940, 22, 'Dự đoán snapshot Gᵀ', 13.5, 700, '#9a3412'))
    b.append(small_graph(1016, 68, [('B', 'C'), ('E', 'F'), ('B', 'E')], dashed=[('A', 'C'), ('D', 'F')]))
    b.append(text(1016, 112, '- - - cạnh mới được dự đoán', 11, 600, '#c2410c', 'middle'))
    b.append(text(768, 40, 'Mỗi snapshot gộp', 12, 600, '#64748b'))
    b.append(text(768, 56, 'mọi cạnh trong một', 12, 400, '#64748b'))
    b.append(text(768, 72, 'khoảng thời gian', 12, 400, '#64748b'))
    b.append(text(768, 88, '→ mất thứ tự bên trong', 12, 600, '#c2410c'))
    return svg_wrap(W, H, ''.join(b))


def slide_discrete():
    return f'''
<div class="chart" style="padding:12px 14px">{discrete_svg()}</div>
<div class="row" style="margin-top:12px">
 <div class="card" style="flex:1;padding:12px 16px"><h3>Cách hoạt động</h3><p>GNN học cấu trúc từng snapshot, mô hình thời gian nối các snapshot, decoder chấm điểm cặp nút.</p></div>
 <div class="card" style="flex:1;padding:12px 16px"><h3>Đại diện</h3><p><b>DySAT</b>: attention cấu trúc + thời gian.<br><b>EvolveGCN</b>: RNN tiến hoá trọng số GCN.</p></div>
 <div class="card" style="flex:1;padding:12px 16px"><h3>Hạn chế</h3><p>Mất thời điểm <i>trong</i> snapshot; chạy GNN cho mọi snapshot; dễ over-smoothing.</p></div>
 <div class="strip" style="flex:1;padding:12px 16px"><b style="font-size:17px">SimpleDyG giữ gì?</b><br>Time step (token <span class="o">⟨time t⟩</span>), nhưng bỏ GNN + RNN: mỗi ego-node là một chuỗi token.</div>
</div>
'''


# ---------------------------------------------------------------- continuous-time
def continuous_svg():
    W, H = 1108, 318
    b = []
    # block 1: event stream
    b.append(rect(0, 0, 300, 318))
    b.append(text(14, 22, '① Luồng sự kiện (u, v, τ)', 14.5, 700, NAVY))
    b.append(line(18, 74, 282, 74, stroke=NAVY, sw=1.6, arrow=True))
    b.append(text(282, 96, 'τ', 13, 700, NAVY, 'end', True))
    ev = [(38, 'u–a', True, 't₁'), (82, 'b–c', False, 't₂'), (126, 'u–d', True, 't₃'), (170, 'c–v', False, 't₄'), (214, 'u–b', True, 't₅')]
    for x, lab, isu, t in ev:
        col = SKY if isu else SLATE
        b.append(f'<circle cx="{x}" cy="74" r="6" fill="{col}"/>')
        b.append(text(x, 56, lab, 12, 700 if isu else 400, LABEL if isu else '#64748b', 'middle'))
        b.append(text(x, 94, t, 11.5, 400, '#64748b', 'middle'))
    b.append(f'<circle cx="256" cy="74" r="7" fill="#fff" stroke="{ORANGE}" stroke-width="2.2" stroke-dasharray="3 2"/>')
    b.append(text(256, 56, 'u–v ?', 12, 700, '#c2410c', 'middle'))
    b.append(text(256, 94, 't', 11.5, 700, '#c2410c', 'middle'))
    b.append(text(14, 126, 'Láng giềng thời gian của u trước t', 12.5, 700, NAVY))
    b.append(text(14, 143, '(K gần nhất; TGAT dùng K = 20)', 11.5, 400, '#64748b'))
    hdr_y = 158
    b.append(rect(14, hdr_y, 272, 26, NAVY, NAVY, 5))
    for x, s in ((30, 'w'), (90, 'τ_w'), (170, 'Δt = t − τ_w')):
        b.append(text(x, hdr_y + 18, s, 12.5, 700, '#fff'))
    rows = [('b', 't₅', '0,7'), ('d', 't₃', '4,1'), ('a', 't₁', '9,2')]
    for i, (w, tw, dt) in enumerate(rows):
        y = hdr_y + 26 + i * 28
        b.append(rect(14, y, 272, 28, '#f1f5f9' if i % 2 else '#fff', BORDER, 0))
        b.append(text(30, y + 19, w, 13, 700, LABEL))
        b.append(text(90, y + 19, tw, 13, 400, INK))
        b.append(text(170, y + 19, dt, 13, 600, INK))
    b.append(text(14, 302, 'Không chia snapshot: giữ đúng thời điểm.', 11.5, 600, TEAL))
    b.append(arrow_path('M302,200 L330,200'))
    # block 2: time encoding
    b.append(rect(332, 0, 220, 318))
    b.append(text(346, 22, '② Mã hoá thời gian', 14.5, 700, NAVY))
    b.append(rect(346, 36, 192, 34, LIGHT, '#7dd3fc', 6))
    b.append(text(442, 58, 'Φ(Δt) = cos(ω·Δt + φ)', 14, 700, LABEL, 'middle'))
    import math
    for k, (om, col) in enumerate(((0.06, '#bae6fd'), (0.13, '#38bdf8'), (0.27, '#0284c7'))):
        pts = ' '.join(f'{350 + i * 1.9:.1f},{112 + k * 26 + 9 * math.sin(om * i * 1.9 * 3):.1f}' for i in range(100))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
    b.append(text(442, 196, 'mỗi chiều một tần số ω', 11.5, 400, '#64748b', 'middle'))
    b.append(text(346, 224, 'Đặc trưng mỗi láng giềng:', 12.5, 700, NAVY))
    chips = [('x_w', '#e2e8f0', INK), ('e_uw', '#fed7aa', '#9a3412'), ('Φ(Δt)', '#bae6fd', '#0c4a6e')]
    x = 346
    for s, bg, fg in chips:
        w = 44 if len(s) < 5 else 58
        b.append(rect(x, 236, w, 28, bg, 'none', 5))
        b.append(text(x + w / 2, 255, s, 12.5, 700, fg, 'middle'))
        x += w + 4
        if s != 'Φ(Δt)':
            b.append(text(x - 2, 255, '‖', 13, 700, SLATE, 'middle'))
            x += 4
    b.append(text(346, 290, 'nút · cạnh · thời gian', 11.5, 400, '#64748b'))
    b.append(arrow_path('M554,160 L582,160'))
    # block 3: aggregator
    b.append(rect(584, 0, 262, 318, NAVY, NAVY, 10))
    b.append(text(598, 22, '③ Tổng hợp theo thời gian → z_u(t)', 14.5, 700, '#fff'))
    variants = [('TGAT', SKY, 'attention: query = [x_u ‖ Φ(0)],', 'key/value = đặc trưng K láng giềng'),
                ('GraphMixer', TEAL, 'MLP-Mixer trên K liên kết gần nhất', '+ trung bình đặc trưng láng giềng'),
                ('TGN', VIOLET, 'thêm memory s_u (GRU), cập nhật', 'sau mỗi sự kiện của u')]
    for i, (name, col, l1, l2) in enumerate(variants):
        y = 40 + i * 90
        b.append(rect(598, y, 234, 80, '#1e293b', '#334155', 8))
        b.append(rect(598, y, 6, 80, col, 'none', 3))
        b.append(text(614, y + 22, name, 14, 700, '#fff'))
        b.append(text(614, y + 44, l1, 11.8, 400, '#cbd5e1'))
        b.append(text(614, y + 62, l2, 11.8, 400, '#cbd5e1'))
    b.append(text(770, 62, 'baseline', 10.5, 700, '#7dd3fc', 'end'))
    b.append(text(770, 152, 'baseline', 10.5, 700, '#7dd3fc', 'end'))
    b.append(arrow_path('M848,160 L876,160'))
    # block 4: decoder
    b.append(rect(878, 0, 230, 318))
    b.append(text(892, 22, '④ Chấm điểm cặp (u, v, t)', 14.5, 700, NAVY))
    for k, (lab, y) in enumerate((('z_u(t)', 44), ('z_v(t)', 92))):
        for i in range(6):
            b.append(rect(892 + i * 16, y, 14, 30, ['#bae6fd', '#7dd3fc', '#38bdf8', '#0ea5e9', '#0284c7', '#7dd3fc'][(i + k * 2) % 6], 'none', 2))
        b.append(text(996, y + 20, lab, 13, 700, LABEL))
    b.append(line(990, 126, 990, 146, arrow=True))
    b.append(rect(892, 148, 202, 44, LIGHT, '#7dd3fc', 8))
    b.append(text(993, 175, 'MLP([z_u ‖ z_v]) → p(u, v, t)', 13, 700, NAVY, 'middle'))
    b.append(text(892, 218, 'Huấn luyện', 12.5, 700, NAVY))
    b.append(text(892, 236, 'cặp thật (u, v) vs cặp âm (u, v′)', 11.8, 400, INK))
    b.append(text(892, 254, 'ngẫu nhiên — BCE / BPR', 11.8, 400, INK))
    b.append(text(892, 282, 'Khi đánh giá như SimpleDyG:', 12.5, 700, '#c2410c'))
    b.append(text(892, 300, 'chấm mọi v, lấy top-k làm tập', 11.8, 400, INK))
    return svg_wrap(W, H, ''.join(b), 300)


def slide_continuous():
    return f'''
<div class="chart" style="padding:12px 14px">{continuous_svg()}</div>
<div class="row" style="margin-top:12px">
 <div class="card" style="flex:1;padding:12px 16px"><h3>Cách hoạt động</h3><p>Embedding của nút tính <i>tại thời điểm hỏi</i> từ K láng giềng gần nhất và Δt.</p></div>
 <div class="card" style="flex:1;padding:12px 16px"><h3>Trong đồ án</h3><p><b>TGAT</b>, <b>GraphMixer</b> là 2 baseline; xếp hạng mọi nút, top-k chọn trên validation.</p></div>
 <div class="card" style="flex:1;padding:12px 16px"><h3>Hạn chế</h3><p>K láng giềng gần → khó bắt phụ thuộc dài hạn; sampling tốn kém (42 giờ/lượt).</p></div>
 <div class="strip" style="flex:1;padding:12px 16px"><b style="font-size:17px">SimpleDyG giữ gì?</b><br>Thứ tự sự kiện, nhưng dùng <span class="o">toàn bộ lịch sử ego</span> thay cho sampling + Φ(Δt).</div>
</div>
'''


# ---------------------------------------------------------------- demo helpers
def chip(x, kind='hist', small=False):
    styles = {'hist': ('#e2e8f0', INK), 'focus': ('#bae6fd', '#0c4a6e'), 'hit': ('#dcfce7', '#166534'),
              'wrong': ('#fee2e2', '#991b1b'), 'truth': ('#0f172a', '#fff'), 'miss': ('#fff', '#64748b'),
              'tok': ('#334155', '#e2e8f0'), 'time': ('#fed7aa', '#9a3412'), 'spec': ('#7dd3fc', '#0f172a')}
    bg, fg = styles[kind]
    border = 'border:1.5px dashed #94a3b8;' if kind == 'miss' else ''
    fs = 12.5 if small else 13.5
    pad = '1px 6px' if small else '2px 8px'
    return f'<span style="display:inline-block;background:{bg};color:{fg};{border}border-radius:5px;padding:{pad};font-size:{fs}px;font-weight:600;margin:0 3px 3px 0;white-space:nowrap">{escape(str(x))}</span>'


def load_demo():
    return json.loads(Path('data/demo_uci.json').read_text(encoding='utf-8'))


def ego_graph_svg(case):
    """Radial temporal ego-graph of one test user; edge colour = recency, width = #interactions."""
    import math
    ego = case['ego']
    slots = {int(k): v for k, v in case['slots'].items()}
    first, last_t = {}, {}
    count = {}
    for t in sorted(slots):
        for x in slots[t]:
            first.setdefault(x, t)
            last_t[x] = t
            count[x] = count.get(x, 0) + 1
    nodes = sorted(first, key=lambda x: first[x])
    W, H = 400, 372
    cx, cy, R = 200, 178, 128
    b = []
    tmin, tmax = min(first.values()), max(last_t.values())
    shades = ['#cbd5e1', '#94a3b8', '#7dd3fc', '#38bdf8', '#0ea5e9', '#0284c7', '#075985']
    pos = {}
    for i, x in enumerate(nodes):
        a = -math.pi / 2 + 2 * math.pi * i / len(nodes)
        pos[x] = (cx + R * math.cos(a), cy + R * math.sin(a))
    pred, truth = set(case['pred']), set(case['truth'])
    for x in nodes:
        px, py = pos[x]
        f = (last_t[x] - tmin) / max(1, tmax - tmin)
        col = shades[min(len(shades) - 1, int(f * (len(shades) - 1) + .5))]
        b.append(line(cx, cy, px, py, stroke=col, sw=1.5 + 2.2 * (count[x] - 1)))
        mx, my = cx + (px - cx) * .55, cy + (py - cy) * .55
        times = sorted(t for t in slots if x in slots[t])
        lab = ','.join(f't{t}' for t in times)
        tw = 7 * len(lab) + 8
        b.append(rect(mx - tw / 2, my - 10, tw, 18, '#fff', 'none', 4, extra='opacity="0.92"'))
        b.append(text(mx, my + 3.5, lab, 11, 600, '#475569', 'middle'))
    for x in pred | truth:
        if x in pos:
            px, py = pos[x]
            ok = x in pred and x in truth
            col = GREEN if ok else (RED if x in pred else ORANGE)
            b.append(f'<path d="M{cx},{cy} Q{(cx + px) / 2 + 40},{(cy + py) / 2 - 40} {px},{py}" fill="none" stroke="{col}" stroke-width="3" stroke-dasharray="7 5"/>')
    for x in nodes:
        px, py = pos[x]
        ok = x in pred and x in truth
        ring = GREEN if ok else (RED if x in pred else (ORANGE if x in truth else NAVY))
        b.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="19" fill="#fff" stroke="{ring}" stroke-width="{3 if ring != NAVY else 1.4}"/>')
        b.append(text(px, py + 4.5, x, 12, 700, NAVY, 'middle'))
    b.append(f'<circle cx="{cx}" cy="{cy}" r="27" fill="{NAVY}"/>')
    b.append(text(cx, cy - 2, 'user', 10.5, 600, '#94a3b8', 'middle'))
    b.append(text(cx, cy + 13, ego, 14, 800, '#fff', 'middle'))
    # legend
    ly = 334
    b.append(line(14, ly, 44, ly, stroke=GREEN, sw=3, dash='7 5'))
    b.append(text(50, ly + 4, 'liên kết dự đoán cho t12 (đúng)', 12, 600, '#166534'))
    b.append(line(14, ly + 22, 44, ly + 22, stroke='#0284c7', sw=4))
    b.append(text(50, ly + 26, 'cạnh lịch sử: đậm = gần đây, dày = nhắn nhiều lần', 12, 400, '#475569'))
    return svg_wrap(W, H, ''.join(b))


def timeline_html(case, focus=(), t_from=None, small=False, show_query=True):
    slots = {int(k): v for k, v in case['slots'].items()}
    ts = [t for t in sorted(slots) if t_from is None or t >= t_from]
    cells = []
    for t in ts:
        xs = list(dict.fromkeys(slots[t]))
        inner = ''.join(chip(x, 'focus' if x in focus else 'hist', small) for x in xs) or '<span style="color:#cbd5e1;font-size:12px">–</span>'
        cells.append(f'<div style="flex:1;min-width:0;border-left:1px solid #e2e8f0;padding:0 4px">'
                     f'<div style="font-size:11.5px;font-weight:700;color:#9a3412;margin-bottom:4px">t{t}</div>{inner}</div>')
    if show_query:
        cells.append('<div style="flex:1.1;min-width:0;border-left:2px dashed #f97316;padding:0 6px;background:#fff7ed">'
                     '<div style="font-size:11.5px;font-weight:700;color:#c2410c;margin-bottom:4px">t12 · cần đoán</div>'
                     '<span style="font-size:22px;font-weight:800;color:#f97316">?</span></div>')
    return '<div style="display:flex;gap:0;align-items:stretch">' + ''.join(cells) + '</div>'


def slide_demo1():
    d = load_demo()
    case = next(c for c in d['cases'] if c['ego'] == '1302')
    s = d['summary']
    slots = {int(k): v for k, v in case['slots'].items()}
    toks = [chip('⟨history⟩', 'spec', True), chip(case['ego'], 'tok', True)]
    for t in sorted(slots):
        toks.append(chip(f'⟨time{t}⟩', 'time', True))
        toks += [chip(x, 'focus' if x == '1710' else 'tok', True) for x in slots[t]]
    toks += [chip('⟨endofhistory⟩', 'spec', True), chip('⟨pre⟩', 'spec', True), chip('⟨time12⟩', 'time', True)]
    return f'''
<div class="row" style="gap:14px">
 <div class="chart" style="flex:none;width:420px;padding:6px 8px">{ego_graph_svg(case)}</div>
 <div class="col" style="flex:1;gap:10px;min-width:0">
  <div class="card" style="padding:10px 14px"><h3 style="font-size:16px;margin-bottom:6px">① Lịch sử nhắn tin theo time step (dữ liệu test thật)</h3>{timeline_html(case, focus={'1710'})}</div>
  <div class="card" style="padding:10px 14px"><h3 style="font-size:16px;margin-bottom:6px">② Chuyển thành chuỗi token đưa vào Transformer</h3><div style="line-height:1.55">{''.join(toks)}</div></div>
  <div class="row" style="gap:10px">
   <div class="card" style="flex:1;padding:10px 14px;border:2px solid #16a34a"><h3 style="font-size:16px;color:#166534">③ SimpleDyG sinh ra</h3><div>{chip('1710', 'hit')}{chip('⟨endofpre⟩', 'spec', True)}</div><p style="font-size:13px;margin-top:4px">NDCG@5 = 1 · Jaccard = 1</p></div>
   <div class="card" style="flex:1;padding:10px 14px"><h3 style="font-size:16px">Thực tế ở t12</h3><div>{chip('1710', 'truth')}</div><p style="font-size:13px;margin-top:4px">user 1302 nhắn lại 1710</p></div>
   <div class="card" style="flex:1;padding:10px 14px;border:2px solid #fca5a5"><h3 style="font-size:16px;color:#991b1b">"Lặp lại slot gần nhất"</h3><div>{chip('1780', 'wrong')}</div><p style="font-size:13px;margin-top:4px">chép t11 → sai</p></div>
  </div>
 </div>
</div>
<div class="strip" style="margin-top:12px">Mô hình <b>nhớ liên hệ quen thuộc</b> (1710 xuất hiện ở t6, t9, t10) thay vì chỉ chép bước gần nhất. Mô hình thật: SimpleDyG full, seed {s['seed']} (NDCG@5 = <span class="o">{s['ndcg5']:.3f}</span>, gần trung bình 10 seed .104).</div>
'''


def case_card(case, title, verdict, vclass):
    pred, truth, last = case['pred'], case['truth'], case['last']
    slots = {int(k): v for k, v in case['slots'].items()}
    active = [t for t in sorted(slots) if slots[t]][-4:]
    tl = {'ego': case['ego'], 'slots': {str(t): slots[t][:5] for t in active}}
    model = ''.join(chip(x, 'hit' if x in truth else 'wrong', True) for x in pred) or '<i>rỗng</i>'
    heur = ''.join(chip(x, 'hit' if x in truth else 'wrong', True) for x in last[:5])
    tru = ''.join(chip(x, 'truth', True) for x in truth)
    return f'''<div class="card" style="flex:1;padding:10px 12px;min-width:0">
 <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px"><h3 style="font-size:15.5px;margin:0">User {case['ego']} · {title}</h3><span class="pill {vclass}" style="margin:0">{verdict}</span></div>
 <div style="font-size:11.5px;color:#64748b;margin-bottom:2px">4 step hoạt động gần nhất</div>
 {timeline_html(tl, focus=set(truth), small=True, show_query=False)}
 <table style="width:100%;font-size:13px;margin-top:6px;border-collapse:collapse">
  <tr><td style="width:40%;color:#0284c7;font-weight:700;padding:2px 0">SimpleDyG</td><td>{model}</td></tr>
  <tr><td style="color:#0f172a;font-weight:700;padding:2px 0">Thực tế t12</td><td>{tru}</td></tr>
  <tr><td style="color:#64748b;font-weight:700;padding:2px 0">Lặp lại slot gần nhất</td><td>{heur}</td></tr>
 </table></div>'''


def slide_demo2():
    d = load_demo()
    s = d['summary']
    by = {c['ego']: c for c in d['cases']}
    cards = [case_card(by['1468'], 'đều đúng', 'cả hai đúng', 'ok'),
             case_card(by['109'], 'đúng một phần', 'NDCG .61', 'part'),
             case_card(by['1302'], 'mô hình thắng', 'chỉ mô hình', 'b'),
             case_card(by['835'], 'heuristic thắng', 'chỉ heuristic', 'o')]
    n = s['n']
    seg = [('Cả hai đúng', s['both'], GREEN), ('Chỉ SimpleDyG', s['model_only'], SKY),
           ('Chỉ heuristic', s['heur_only'], ORANGE), ('Cả hai sai', s['neither'], '#cbd5e1')]
    bar = ''.join(f'<div style="width:{v / n * 100:.2f}%;background:{c};height:30px"></div>' for _, v, c in seg)
    leg = ''.join(f'<div style="display:flex;align-items:center;gap:8px;font-size:14px;margin-top:5px"><span style="width:12px;height:12px;border-radius:3px;background:{c};display:inline-block"></span>'
                  f'<span style="flex:1">{lab}</span><b style="color:#0f172a">{v}</b></div>' for lab, v, c in seg)
    return f'''
<div class="row" style="gap:14px">
 <div class="col" style="flex:1;gap:10px;min-width:0">
  <div class="row" style="gap:10px">{cards[0]}{cards[1]}</div>
  <div class="row" style="gap:10px">{cards[2]}{cards[3]}</div>
 </div>
 <div class="col" style="flex:none;width:330px;gap:10px">
  <div class="card" style="padding:12px 14px"><h3>Toàn bộ {n} user test</h3>
   <div style="font-size:13px;color:#64748b;margin-bottom:6px">Đoán trúng ít nhất 1 người được nhắn ở t12</div>
   <div style="display:flex;border-radius:6px;overflow:hidden">{bar}</div>{leg}</div>
  <div class="card" style="padding:12px 14px;display:flex;gap:14px;align-items:center"><div class="big" style="font-size:30px">{s['model_hits']}</div><p>user được SimpleDyG đoán trúng ≥ 1 người, so với <b>{s['heur_hits']}</b> của heuristic.</p></div>
  <div class="card" style="padding:12px 14px"><p><b>{s['single_pred']}/{n}</b> lần mô hình chỉ sinh <b>1</b> người; <b>{s['model_pred_in_history']}/{n}</b> lần mọi người được đoán đều đã từng nhắn với user → mô hình chủ yếu <i>chọn lại</i> từ lịch sử.</p></div>
  <p class="note" style="margin-top:0">Chip <b style="color:#166534">xanh lá</b> = đoán đúng, <b style="color:#991b1b">đỏ</b> = đoán sai, <b style="color:#0f172a">đen</b> = người thật sự được nhắn ở t12. SimpleDyG full, seed {s['seed']}.</p>
 </div>
</div>
'''
