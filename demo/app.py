"""TAKA10 demo: upload a PE file, see whether it is detected as malware and why.

Run inside the demo container (demo/README.md). The file is never executed. Strings from
the file are untrusted: they are shown only through st.dataframe / plotly text with
markup neutralised, never as HTML.
"""
from __future__ import annotations

import hashlib
import html
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(os.environ.get('MAL_CLASS_ROOT', Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import MAX_PE_BYTES, DetectorEngine  # noqa: E402

SKY, ORANGE, INK, SLATE, GREEN, RED, PURPLE = '#0EA5E9', '#E8A25C', '#1E293B', '#64748B', '#16A34A', '#DC2626', '#9975FF'
VERDICT_COLOR = {'MÃ ĐỘC': RED, 'NGHI NGỜ': ORANGE, 'KHÔNG CẢNH BÁO': '#1B3A5C'}

st.set_page_config(page_title='TAKA10 · PE Detector', page_icon='🛡️', layout='wide')
st.markdown(f"""<style>
.block-container {{padding-top: 1.4rem; max-width: 1500px;}}
.hero {{background:#0B1120; border-top:6px solid #38BDF8; border-radius:10px; padding:18px 24px; margin-bottom:14px;}}
.hero h1 {{color:#FFFFFF; font-size:1.7rem; margin:0;}} .hero p {{color:#94A3B8; margin:4px 0 0 0;}}
.verdict {{border-radius:12px; padding:18px 22px; color:#FFFFFF;}}
.verdict .big {{font-size:2.6rem; font-weight:800; line-height:1.1;}}
.steps {{display:flex; gap:8px; margin:6px 0 14px 0; flex-wrap:wrap;}}
.step {{flex:1; min-width:150px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:9px 12px;}}
.step b {{color:{SKY};}} .step span {{display:block; color:{INK}; font-weight:600;}} .step small {{color:{SLATE};}}
</style>""", unsafe_allow_html=True)


def safe(text, limit: int = 90) -> str:
    """Neutralise markup in untrusted strings before they reach plotly labels."""
    return str(text).replace('<', '‹').replace('>', '›').replace('&', '＆')[:limit]


def pct(x, digits: int = 1) -> str:
    return '–' if x is None else f'{x * 100:.{digits}f}%'.replace('.', ',')


def num(x, digits: int = 2) -> str:
    return '–' if x is None else f'{x:.{digits}f}'.replace('.', ',')


def size(n: int) -> str:
    return f'{n / 1024:,.1f} KiB'.replace(',', ' ').replace('.', ',') if n < 1 << 20 else \
        f'{n / (1 << 20):,.2f} MiB'.replace(',', ' ').replace('.', ',')


def hbar(labels, values, title, color=SKY, height=380, fmt='.3f', xaxis='Trọng số attention'):
    if not labels:
        st.info('Không có dữ liệu.')
        return
    colors = color if isinstance(color, list) else [color] * len(values)
    fig = go.Figure(go.Bar(x=values[::-1], y=[safe(l, 60) for l in labels][::-1], orientation='h',
                           marker_color=colors[::-1], text=[format(v, fmt) for v in values][::-1],
                           textposition='outside', cliponaxis=False))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=50, t=40, b=10), xaxis_title=xaxis,
                      plot_bgcolor='#FFFFFF')
    st.plotly_chart(fig, width='stretch')


@st.cache_resource(show_spinner='Đang nạp mô hình và kiểm tra SHA-256…')
def get_engine() -> DetectorEngine:
    return DetectorEngine(ROOT, ROOT / 'demo' / 'models.json')


@st.cache_data(show_spinner='Đang phân tích file (tĩnh, trong tiến trình cô lập)…', max_entries=30)
def analyze_cached(digest: str, data: bytes, name: str) -> dict:
    return get_engine().analyze(data, name)


engine = get_engine()
hold = engine.spec['holdout']
with st.sidebar:
    st.header('Nạp file')
    upload = st.file_uploader('File PE (.exe, .dll, .sys, .scr…), tối đa 50 MiB',
                              type=['exe', 'dll', 'sys', 'scr', 'cpl', 'ocx', 'drv', 'efi', 'bin', 'com'])
    st.caption('File chỉ được đọc byte và phân tích tĩnh trong tiến trình con bị giới hạn (không tạo được tiến '
               'trình, giới hạn CPU/RAM). Không bao giờ chạy file.')
    st.divider()
    st.subheader('Mô hình')
    st.markdown(f"**{engine.spec['name']}**  \nSHA-256 `{engine.spec['sha256'][:16]}…`  \n"
                f"Ngưỡng cảnh báo mã độc: **{num(engine.malware_threshold, 3)}**")

st.markdown('<div class="hero"><h1>TAKA10 · Phát hiện mã độc PE bằng Signature–Static Attention</h1>'
            '<p>Nạp một file .exe/.dll → parse cấu trúc PE → token hóa → attention → xác suất mã độc, họ gần nhất, '
            'số liệu giải thích cho chính file đó và ánh xạ MITRE ATT&CK → MBC → NIST.</p></div>',
            unsafe_allow_html=True)

preset = os.environ.get('MAL_CLASS_DEMO_PRESET')  # test hook for local checks only; unset in the image
if upload is None and not preset:
    st.info('Nạp một file PE ở thanh bên trái để bắt đầu.')
    st.stop()
if upload is not None:
    data, upload_name = upload.getvalue(), upload.name
else:
    data, upload_name = Path(preset).read_bytes()[:MAX_PE_BYTES + 1], Path(preset).name
if len(data) > MAX_PE_BYTES:
    st.error('File lớn hơn 50 MiB.')
    st.stop()
try:
    r = analyze_cached(hashlib.sha256(data).hexdigest(), data, upload_name)
except (ValueError, RuntimeError) as error:
    st.error(f'Không phân tích được file (không phải PE hợp lệ hoặc bị hỏng): {html.escape(str(error))[:200]}')
    st.stop()

f, det, fam, groups, att = r['file'], r['detection'], r['family'], r['groups'], r['attention']
p = det['malware_probability']
verdict = det['decision']
top_family = fam['families'][0] if fam['families'] else None
family_label = fam['decision'].get('label')
kind = ('DLL' if f['is_dll'] else 'EXE') + (' · PE32+ (64-bit)' if f['pe32_plus'] else ' · PE32 (32-bit)')
cov = r.get('coverage') or {}

steps = [('1', 'Parse PE (cô lập)', f"{len(f['sections'])} section · {f['import_count'] or 0} import · {num(r['timings']['parse'], 2)} s"),
         ('2', 'Token hóa', f"{f['evidence_tokens']} bằng chứng · đã biết {pct(cov.get('known_fraction'))}"),
         ('3', 'Self-attention', 'nhánh Signature + nhánh Static PE'),
         ('4', 'Cross-attention', 'Signature ↔ Static PE'),
         ('5', 'Kết luận', f'{verdict} · {pct(p, 2)}')]
st.markdown('<div class="steps">' + ''.join(
    f'<div class="step"><b>{n}</b><span>{html.escape(t)}</span><small>{html.escape(d)}</small></div>'
    for n, t, d in steps) + '</div>', unsafe_allow_html=True)

tabs = st.tabs(['① Kết luận', '② Vì sao (số liệu của file)', '③ Attention', '④ Phân tích file PE',
                '⑤ MITRE ATT&CK · MBC · NIST', '⑥ Họ mã độc'])

# ---------------------------------------------------------------- 1 verdict
with tabs[0]:
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown(f'<div class="verdict" style="background:{VERDICT_COLOR[verdict]}">'
                    f'<div style="opacity:.85">Kết luận</div><div class="big">{html.escape(verdict)}</div>'
                    f'<div style="font-size:1.3rem">Xác suất mã độc: <b>{pct(p, 2)}</b></div>'
                    f'<div style="opacity:.85">{html.escape(f["name"])} · {html.escape(kind)}</div></div>',
                    unsafe_allow_html=True)
        st.write('')
        c = st.columns(3)
        c[0].metric('Họ gần nhất', top_family['label'] if top_family else '–',
                    help=(f"xác suất họ {pct(top_family['probability'], 2)}; kết luận họ: {family_label}"
                          if top_family else None))
        c[1].metric('Entropy toàn file', num(f['entropy']), help='Shannon entropy, tối đa 8 bit/byte; ≥ 7,2 thường là dữ liệu nén/mã hóa')
        c[2].metric('Thời gian phân tích', f"{num(r['timings']['parse'] + r['timings']['model'] + r['timings']['evidence_groups'], 2)} s")
        c = st.columns(3)
        c[0].metric('Kích thước', size(f['bytes']))
        c[1].metric('Chữ ký số', 'Có' if f['signed'] else 'Không')
        c[2].metric('API nhạy cảm', len(r['sensitive_imports']))
        st.caption(f"SHA-256 `{f['sha256']}`")
    with right:
        fig = go.Figure(go.Indicator(
            mode='gauge+number', value=p * 100, number={'suffix': '%', 'valueformat': '.2f'},
            title={'text': 'Xác suất mã độc (malware head)'},
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': VERDICT_COLOR[verdict]},
                   'steps': [{'range': [0, 50], 'color': '#E2E8F0'}, {'range': [50, det['threshold'] * 100], 'color': '#FDE7CF'},
                             {'range': [det['threshold'] * 100, 100], 'color': '#FBD0D0'}],
                   'threshold': {'line': {'color': RED, 'width': 4}, 'value': det['threshold'] * 100}}))
        fig.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=10), separators=',.')
        st.plotly_chart(fig, width='stretch')
        rows_txt, benign_txt = f"{hold['rows']:,}".replace(',', '.'), f"{hold['benign_rows']:,}".replace(',', '.')
        st.markdown(f"- **≥ {pct(det['threshold'], 1)}** → MÃ ĐỘC · trên {rows_txt} mẫu holdout, "
                    f"{pct(hold['precision'])} cảnh báo là đúng, báo nhầm {pct(hold['false_positive_rate'], 2)} "
                    f"file lành tính ({hold['false_positives']}/{benign_txt}).\n"
                    f"- **50% – {pct(det['threshold'], 1)}** → NGHI NGỜ · ở ngưỡng 50%, validation có precision "
                    f"{pct(hold['validation_at_0_5']['precision'])}, recall {pct(hold['validation_at_0_5']['recall'])}.\n"
                    '- **< 50%** → KHÔNG CẢNH BÁO · không cảnh báo chưa phải bằng chứng file sạch.')
    if cov and not cov.get('supported'):
        st.warning('Phần lớn token của file chưa từng gặp khi train (độ phủ thấp): kết quả kém tin cậy hơn bình thường.')
    if not f['imports_complete']:
        st.warning('Bảng import không đọc được đầy đủ (thường gặp ở file bị nén/làm rối).')

# ---------------------------------------------------------------- 2 evidence groups
with tabs[1]:
    st.write('Mỗi dòng: **bỏ riêng một nhóm đặc trưng của chính file này**, giữ nguyên phần còn lại rồi chấm lại. '
             'Xác suất thay đổi càng nhiều thì nhóm đó càng quyết định kết luận.')
    labels = [g['group'] for g in groups]
    contrib = [g['contribution'] for g in groups]
    hbar(labels, contrib, 'Đóng góp của từng nhóm vào kết luận (logit; + đẩy về mã độc, − kéo về lành tính)',
         color=[RED if v > 0 else GREEN for v in contrib], fmt='+.2f', xaxis='Δ logit', height=400)
    st.dataframe(pd.DataFrame([{'Nhóm đặc trưng': g['group'], 'Số token': g['tokens'],
                                'Xác suất mã độc (đầy đủ)': pct(p, 2),
                                'Xác suất khi bỏ nhóm này': pct(g['without'], 2),
                                'Đóng góp (Δ logit)': f"{g['contribution']:+.2f}".replace('.', ',')} for g in groups]),
                 hide_index=True, width='stretch')
    strongest = max(groups, key=lambda g: g['contribution'])
    weakest = min(groups, key=lambda g: g['contribution'])
    st.success(f"Nhóm đẩy mạnh nhất về phía mã độc: **{strongest['group']}** — bỏ nhóm này, xác suất mã độc đổi từ "
               f"{pct(p, 2)} còn {pct(strongest['without'], 2)}.")
    if weakest['contribution'] < 0:
        st.info(f"Nhóm kéo về phía lành tính nhiều nhất: **{weakest['group']}** — bỏ nhóm này, xác suất thành "
                f"{pct(weakest['without'], 2)}.")
    st.caption('Đây là phép thử loại bỏ (occlusion) trên đúng file này, tính bằng mô hình; không phải số liệu trung '
               'bình của mô hình.')

# ---------------------------------------------------------------- 3 attention
with tabs[2]:
    mod = att['malware_modality']
    a, b = st.columns([1.5, 1])
    with a:
        toks = att['malware_tokens'][:15]
        hbar([t['token'] for t in toks], [t['weight'] for t in toks],
             'Malware head chú ý vào token nào (attention tới từng bằng chứng)', RED, height=460, fmt='.4f')
    with b:
        fig = go.Figure(go.Pie(labels=['Nhánh Signature', 'Nhánh Static PE'], values=[mod.get('signature', 0), mod.get('static', 0)],
                               marker_colors=['#9DB7E8', SKY], hole=.45, textinfo='percent'))
        fig.update_layout(title='Malware head chú ý vào nhánh nào', height=320, margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation='h', y=-0.1), separators=',.')
        st.plotly_chart(fig, width='stretch')
        st.metric('Xác suất mã độc khi tắt cross-attention', pct(det['malware_probability_without_cross'], 2),
                  f"{(det['malware_probability_without_cross'] - p) * 100:+.2f} điểm".replace('.', ','),
                  delta_color='inverse')
    c1, c2 = st.columns(2)
    with c1:
        sp = att['signature_pool'][:12]
        hbar([t['token'] for t in sp], [t['weight'] for t in sp], 'Self-attention pooling · nhánh Signature', '#9DB7E8',
             height=360)
    with c2:
        sp = att['static_pool'][:12]
        hbar([t['token'] for t in sp], [t['weight'] for t in sp], 'Self-attention pooling · nhánh Static PE', SKY,
             height=360)
    links = att['cross_links']
    if links:
        sig = list(dict.fromkeys(l['signature'] for l in links))[:8]
        sta = list(dict.fromkeys(l['static'] for l in links))[:10]
        grid = [[0.0] * len(sta) for _ in sig]
        for l in links:
            if l['signature'] in sig and l['static'] in sta:
                grid[sig.index(l['signature'])][sta.index(l['static'])] = l['mutual_attention']
        fig = go.Figure(go.Heatmap(z=grid, x=[safe(s, 40) for s in sta], y=[safe(s, 40) for s in sig],
                                   colorscale='Blues', colorbar=dict(title='mutual')))
        fig.update_layout(title='Cross-attention Signature ↔ Static PE (cặp token chú ý lẫn nhau)', height=400,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width='stretch')
    st.caption('Trọng số attention cho biết mô hình dựa vào token nào; đó là liên hệ mô hình học được, không phải '
               'bằng chứng nhân quả độc lập.')

# ---------------------------------------------------------------- 4 PE analysis
with tabs[3]:
    sec = pd.DataFrame(f['sections'])
    a, b = st.columns([1.2, 1])
    with a:
        st.subheader('Section và entropy')
        if not sec.empty:
            colors = [RED if (e >= 7.2) else (ORANGE if x and w else SKY) for e, x, w in
                      zip(sec['entropy'], sec['execute'], sec['write'])]
            fig = go.Figure(go.Bar(x=[safe(n, 20) or '(trống)' for n in sec['name']], y=sec['entropy'],
                                   marker_color=colors, text=[num(e) for e in sec['entropy']], textposition='outside'))
            fig.add_hline(y=7.2, line_dash='dot', line_color=RED, annotation_text='7,2: dấu hiệu nén/mã hóa')
            fig.update_layout(height=340, yaxis=dict(range=[0, 8.6], title='Entropy (bit/byte)'),
                              margin=dict(l=10, r=10, t=20, b=10), plot_bgcolor='#FFFFFF')
            st.plotly_chart(fig, width='stretch')
            st.dataframe(pd.DataFrame({'Section': sec['name'].map(lambda n: safe(n, 20)),
                                       'Entropy': sec['entropy'].round(3), 'Raw size': sec['raw_size'],
                                       'Virtual size': sec['virtual_size'], 'Thực thi': sec['execute'],
                                       'Ghi': sec['write'],
                                       'Ghi + thực thi': sec['execute'] & sec['write']}), hide_index=True, width='stretch')
    with b:
        st.subheader('Tóm tắt cấu trúc')
        rows = [('Loại', kind), ('Kích thước', size(f['bytes'])), ('Entropy toàn file', num(f['entropy'], 3)),
                ('Số section', len(f['sections'])),
                ('Section entropy ≥ 7,2', int((sec['entropy'] >= 7.2).sum()) if not sec.empty else 0),
                ('Section vừa ghi vừa thực thi', int((sec['execute'] & sec['write']).sum()) if not sec.empty else 0),
                ('DLL import', f['import_dlls']), ('Hàm import', f['import_count']),
                ('Bảng import đầy đủ', 'Có' if f['imports_complete'] else 'Không'), ('Export', f['exports']),
                ('Resource', f['resources']), ('Overlay', size(f['overlay'] or 0)),
                ('Chữ ký số (Authenticode)', 'Có' if f['signed'] else 'Không'),
                ('imphash', f['imphash'] or '–'), ('TLSH', (f['tlsh'] or '–')[:24])]
        st.dataframe(pd.DataFrame(rows, columns=['Thuộc tính', 'Giá trị']).astype(str), hide_index=True,
                     width='stretch', height=560)
    a, b = st.columns(2)
    with a:
        st.subheader('Import nhạy cảm')
        sens = r['sensitive_imports']
        if sens:
            st.dataframe(pd.DataFrame([{'DLL': safe(x['dll'], 40), 'API': safe(x['api'], 50)} for x in sens]),
                         hide_index=True, width='stretch', height=min(40 + 35 * len(sens), 360))
        else:
            st.info('Không có API nhạy cảm trong bảng import.')
        imp = pd.DataFrame(f['imports'])
        if not imp.empty:
            by = imp.groupby('dll').size().sort_values(ascending=False).head(12)
            hbar(list(by.index), [int(v) for v in by.values], 'Số hàm import theo DLL', SKY, height=360, fmt='d',
                 xaxis='Số hàm')
    with b:
        st.subheader('Chuỗi đáng chú ý')
        ss = f['suspicious_strings']
        st.caption(f"Đã trích {f['string_count']:,} chuỗi; lọc URL, khóa registry, lệnh shell, PowerShell…".replace(',', '.'))
        if ss:
            st.dataframe(pd.DataFrame({'Chuỗi': [safe(s, 160) for s in ss]}), hide_index=True, width='stretch',
                         height=420)
        else:
            st.info('Không thấy chuỗi đáng chú ý.')

# ---------------------------------------------------------------- 5 ATT&CK
with tabs[4]:
    caps = r['capabilities']
    st.write('Khả năng suy ra từ **import, section và chuỗi** (phân tích tĩnh, kiểu capa). Đây là khả năng file *có '
             'thể* thực hiện, chưa phải hành vi đã quan sát vì file không được chạy.')
    if not caps:
        st.info('Không khớp luật capability nào.')
    else:
        st.dataframe(pd.DataFrame([{'ATT&CK': c['technique'], 'Kỹ thuật': c['name'], 'Độ mạnh': c['strength'],
                                    'MBC': ', '.join(c['mbc']), 'NIST CSF 2.0': ', '.join(c['nist_csf']),
                                    'NIST SP 800-53 Rev. 5': ', '.join(c['nist_sp800_53']),
                                    'Bằng chứng': ' · '.join(safe(e, 60) for e in c['evidence'])} for c in caps]),
                     hide_index=True, width='stretch', height=min(80 + 36 * len(caps), 560))
        counts = pd.Series([c['strength'] for c in caps]).value_counts()
        cols = st.columns(3)
        for col, key in zip(cols, ['mạnh', 'trung bình', 'yếu']):
            col.metric(f'Chỉ dấu {key}', int(counts.get(key, 0)))
    st.caption('Ánh xạ ATT&CK 19.2 → MBC → NIST CSF 2.0 / SP 800-53 Rev. 5 là crosswalk nghiên cứu '
               '(mappings/attack_mbc_nist.json); T1027.002 và T1622 bổ sung cho phân tích tĩnh.')

# ---------------------------------------------------------------- 6 family
with tabs[5]:
    fams = fam['families']
    st.write(f"Mô hình phân loại họ trong **{len(engine.labels)} họ** của EMBER2024. Kết luận họ: "
             f"**{family_label}**" + (f" (lý do: `{html.escape(str(fam['decision'].get('reason')))}`)"
                                      if family_label == 'UNKNOWN' else ''))
    fig = go.Figure()
    fig.add_bar(x=[x['probability'] for x in fams][::-1], y=[safe(x['label']) for x in fams][::-1], orientation='h',
                name='Xác suất', marker_color=SKY, text=[pct(x['probability'], 2) for x in fams][::-1],
                textposition='outside', cliponaxis=False)
    fig.add_scatter(x=[x['threshold'] for x in fams][::-1], y=[safe(x['label']) for x in fams][::-1], mode='markers',
                    name='Ngưỡng calibration', marker=dict(symbol='line-ns-open', size=22, color=RED, line=dict(width=3)))
    fig.update_layout(height=440, xaxis=dict(range=[0, 1.12], title='Xác suất'), margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation='h', y=-0.15), plot_bgcolor='#FFFFFF')
    st.plotly_chart(fig, width='stretch')
    st.caption('Họ chỉ được kết luận khi vượt ngưỡng riêng của họ (fit trên calibration) và nằm trong tập dự đoán '
               'conformal; nếu không, kết luận là UNKNOWN và các họ trên chỉ để tham khảo. Họ chưa có trong 59 họ '
               'sẽ không được nhận ra.')
