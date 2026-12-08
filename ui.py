"""Identitas visual CardioPredict: ikon SVG, background, CSS, dan komponen HTML."""
import base64

import streamlit as st

RED, PINK, BLUE, NAVY, SKY = "#E53945", "#FF6B73", "#2563EB", "#163B73", "#60A5FA"

# Ikon garis 24x24 (digambar sebagai SVG, bukan emoji)
HEART = "M12 20.5S3.5 15.4 3.5 9.2A4.7 4.7 0 0 1 12 6.4a4.7 4.7 0 0 1 8.5 2.8c0 6.2-8.5 11.3-8.5 11.3z"
ICONS = {
    "heart": f'<path d="{HEART}"/>',
    "heart-pulse": f'<path d="{HEART}"/><path d="M5 12.5h3.5l1.8-3.2 3 6 1.7-2.8H19"/>',
    "pulse": '<path d="M2.5 12h4l2.5-7 5 14 2.5-7h5"/>',
    "home": '<path d="M3.5 11 12 4l8.5 7"/><path d="M5.5 9.8V20h13V9.8"/><path d="M10 20v-5h4v5"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="7.5" ry="2.8"/><path d="M4.5 5.5v13c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8v-13"/><path d="M4.5 12c0 1.500 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8"/>',
    "chart": '<path d="M4 4v16h16"/><path d="M8.5 16v-4M13 16V8M17.5 16v-6"/>',
    "flow": '<rect x="3" y="3.5" width="7" height="6" rx="1.5"/><rect x="14" y="14.5" width="7" height="6" rx="1.5"/><path d="M10 6.500h5a2.500 2.500 0 0 1 2.5 2.5v5.500M15 12l2.500 2.5L20 12"/>',
    "gauge": '<path d="M3.5 17a8.5 8.5 0 1 1 17 0"/><path d="m12 17 4-5"/><path d="M3.500 20h17"/>',
    "search": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.500 15.500 5 5"/>',
    "book": '<path d="M12 6.500C10 4.800 7 4.500 3.500 5v14c3.500-.5 6.500-.2 8.500 1.500 2-1.700 5-2 8.500-1.500V5C17 4.500 14 4.800 12 6.500z"/><path d="M12 6.500v14"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.500M12 7.500v.1"/>',
    "users": '<circle cx="9" cy="8" r="3.500"/><path d="M2.500 20c.5-4 3-6 6.500-6s6 2 6.500 6"/><path d="M16 4.800a3.500 3.500 0 0 1 0 6.400M18 14.500c2 .8 3.200 2.700 3.500 5.500"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12.200 2.700 2.700L16.200 9.400"/>',
    "alert": '<path d="M12 3.500 22 20.500H2z"/><path d="M12 10v4.500M12 17.500v.1"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "radar": '<path d="M12 12 18.500 5.500"/><path d="M20.200 9A9 9 0 1 1 15 3.800"/><circle cx="12" cy="12" r="4.500"/>',
    "scale": '<path d="M12 4v16M7 20h10M5 7h14"/><path d="m5 7-3 7h6zM19 7l-3 7h6z"/>',
    "percent": '<path d="M19 5 5 19"/><circle cx="7.500" cy="7.500" r="2.500"/><circle cx="16.500" cy="16.500" r="2.500"/>',
    "file": '<path d="M6 3h8l5 5v13H6z"/><path d="M14 3v5h5M9 13h7M9 17h7"/>',
    "columns": '<rect x="3.500" y="4" width="17" height="16" rx="2"/><path d="M9.500 4v16M15 4v16"/>',
    "copy": '<rect x="8.500" y="8.500" width="12" height="12" rx="2"/><path d="M15.500 5.500v-2h-12v12h2"/>',
    "question": '<circle cx="12" cy="12" r="9"/><path d="M9.500 9.500a2.500 2.500 0 1 1 3.500 2.300c-.7.300-1 .9-1 1.700M12 17v.1"/>',
    "broom": '<path d="M19.500 3.500 12 11"/><path d="m8.500 9.500 6 6-3.500 5-8-8z"/><path d="m6.500 15.500 2.500-2.500"/>',
    "split": '<path d="M3 12h6l5-6h7M9 12l5 6h7"/><path d="m18 3 3 3-3 3M18 15l3 3-3 3"/>',
    "sliders": '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9.500 2.500V6M14.500 2.500V6M9.500 18v3.500M14.500 18v3.500M2.500 9.500H6M2.500 14.500H6M18 9.500h3.500M18 14.500h3.500"/>',
    "ruler": '<path d="m3.500 15.500 12-12 5 5-12 12z"/><path d="m7 12 2 2M10 9l2 2M13 6l2 2"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4.500 20.500c.8-4.500 3.700-6.500 7.500-6.500s6.700 2 7.500 6.500"/>',
    "drop": '<path d="M12 3s6.500 7 6.500 11.500a6.500 6.500 0 0 1-13 0C5.500 10 12 3 12 3z"/>',
    "run": '<circle cx="14.500" cy="4.500" r="2"/><path d="m7 10 4-2.500 3 2.500 1.500 3.500 3.500.5M12 12.500 9.500 16 4.500 17M12 12.500l3 4-1 5"/>',
}


def svg(name: str, color: str = NAVY, size: int = 24, width: float = 1.8) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="{size}" height="{size}" '
            f'fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS[name]}</svg>')


def uri(markup: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(markup.encode()).decode()


def icon(name: str, color: str = NAVY, size: int = 24) -> str:
    """Ikon sebagai <img> data-URI (aman dari penyaringan HTML Streamlit)."""
    return f'<img class="ico" alt="" width="{size}" height="{size}" src="{uri(svg(name, color, size))}">'


LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#E53945"/>'
    '<stop offset="1" stop-color="#2563EB"/></linearGradient></defs>'
    '<rect width="64" height="64" rx="18" fill="url(#g)"/>'
    '<path d="M32 51S12 39.500 12 25.500A11 11 0 0 1 32 19a11 11 0 0 1 20 6.500C52 39.500 32 51 32 51z" fill="#fff"/>'
    '<path d="M13 32h11l4-8 7 15 4-7h12" fill="none" stroke="#E53945" stroke-width="3.200" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>')

# Garis EKG yang tergambar sekali saat halaman dibuka (elemen khas aplikasi)
ECG_PATH = ("M0 60H150l12-8 12 8h28l10 14 16-62 16 76 12-28h30l16-14 18 14H470l12-8 12 8h28"
            "l10 14 16-62 16 76 12-28h30l16-14 18 14H800")


def ecg(opacity: float = .55, width: float = 2.5) -> str:
    return uri(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 100" preserveAspectRatio="none">'
        '<style>path{stroke-dasharray:1600;animation:d 2.600s ease-out both}'
        '@keyframes d{from{stroke-dashoffset:1600}to{stroke-dashoffset:0}}'
        '@media (prefers-reduced-motion:reduce){path{animation:none}}</style>'
        f'<path d="{ECG_PATH}" fill="none" stroke="#fff" stroke-opacity="{opacity}" stroke-width="{width}" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>')


def background() -> str:
    """Ubin latar: kertas EKG tipis, gelombang jantung, dan tanda plus medis."""
    grid = "".join(f"M{v} 0V320M0 {v}H320" for v in range(0, 320, 32))
    return uri(
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320" viewBox="0 0 320 320">'
        f'<path d="{grid}" stroke="#2563EB" stroke-opacity=".055" fill="none"/>'
        '<path d="M0 208h86l8-6 8 6h18l7 10 11-48 11 60 8-22h22l12-11 13 11h116" fill="none" '
        'stroke="#E53945" stroke-opacity=".13" stroke-width="1.600"/>'
        '<path d="M60 58h8v-8h8v8h8v8h-8v8h-8v-8h-8z" fill="#2563EB" fill-opacity=".07"/>'
        f'<path transform="translate(232 62) scale(1.800)" d="{HEART}" fill="#E53945" fill-opacity=".06"/>'
        '</svg>')


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700&display=swap');
.stApp { background-color:#F5F8FF; background-attachment:fixed;
  background-image:url("__BG__"), radial-gradient(900px 600px at 100% 0%, rgba(229,57,69,.13), transparent 65%),
  radial-gradient(900px 700px at 15% 100%, rgba(37,99,235,.15), transparent 65%); }
[data-testid="stHeader"] { background:transparent; }
.stApp, .stApp div, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input, .stApp td, .stApp th { font-family:'Plus Jakarta Sans',system-ui,sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .display { font-family:'Sora','Plus Jakarta Sans',sans-serif; color:#163B73; letter-spacing:-.01em; }
.block-container { max-width:1200px; padding-top:3.500rem; padding-bottom:3rem; }
img.ico { display:inline-block; vertical-align:middle; flex:none; }

.hero { border-radius:28px; padding:46px 48px 92px; margin-bottom:20px; position:relative; overflow:hidden; color:#fff;
  background:url("__ECG__") bottom 12px left/100% 96px no-repeat, linear-gradient(135deg,#E53945 0%,#7B3F9E 45%,#2563EB 75%,#163B73 100%);
  box-shadow:0 24px 50px -18px rgba(22,59,115,.55); display:flex; justify-content:space-between; gap:24px; align-items:center; }
.hero .title { font-family:'Sora',sans-serif; font-size:3.100rem; font-weight:700; line-height:1.1; }
.hero .sub { font-size:1.150rem; font-weight:600; margin:12px 0; max-width:640px; line-height:1.5; }
.stApp .hero p { color:#fff; opacity:.92; max-width:620px; line-height:1.7; margin:0; }
.hero .emblem { flex:none; width:168px; height:168px; border-radius:50%; background:rgba(255,255,255,.13);
  border:1px solid rgba(255,255,255,.35); display:flex; align-items:center; justify-content:center;
  box-shadow:0 0 0 18px rgba(255,255,255,.06); }

.pagehead { display:flex; align-items:center; gap:20px; border-radius:22px; padding:24px 28px; margin-bottom:22px; color:#fff;
  background:url("__ECG_SOFT__") right center/38% 80% no-repeat, linear-gradient(120deg,#163B73 0%,#2563EB 58%,#E53945 100%);
  box-shadow:0 18px 36px -18px rgba(22,59,115,.55); }
.pagehead .badge { width:58px; height:58px; flex:none; border-radius:18px; background:#fff; display:flex; align-items:center; justify-content:center; }
.pagehead .title { font-family:'Sora',sans-serif; font-size:1.650rem; font-weight:600; line-height:1.25; }
.stApp .pagehead p { color:#fff; margin:4px 0 0; opacity:.93; }

.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:16px; margin-bottom:18px; }
.stat { background:rgba(255,255,255,.94); border:1px solid #E2E9F8; border-radius:20px; padding:18px 20px;
  box-shadow:0 12px 28px -18px rgba(22,59,115,.35); }
.chip { width:44px; height:44px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#E53945,#2563EB); flex:none; }
.stat .label { color:#64748B; font-size:.850rem; font-weight:600; margin-top:14px; }
.stat .value { font-family:'Sora',sans-serif; color:#163B73; font-size:1.850rem; font-weight:700; line-height:1.3; }
.stat .note { color:#64748B; font-size:.780rem; line-height:1.5; }

.section { display:flex; align-items:center; gap:12px; margin:22px 0 12px; font-family:'Sora',sans-serif; font-size:1.150rem; font-weight:600; color:#163B73; }
.section .chip { width:36px; height:36px; border-radius:11px; }
.section::after { content:''; flex:1; height:2px; border-radius:2px; background:linear-gradient(90deg,#C9D8F8,transparent); }
.explain { display:flex; gap:12px; background:#fff; border:1px solid #DDE7FA; border-radius:14px; padding:13px 16px;
  color:#334155; font-size:.900rem; line-height:1.65; margin:4px 0 18px; }
.tile { background:rgba(255,255,255,.95); border:1px solid #E2E9F8; border-radius:18px; padding:20px; box-shadow:0 12px 28px -20px rgba(22,59,115,.4); }
.tile .name { font-family:'Sora',sans-serif; font-weight:600; color:#163B73; margin:12px 0 6px; }
.tile .body { color:#475569; font-size:.890rem; line-height:1.65; }

.steps { margin:6px 0 18px; }
.step { display:flex; gap:18px; position:relative; padding-bottom:16px; }
.step:not(:last-child)::before { content:''; position:absolute; left:21px; top:44px; bottom:0; width:2px; background:linear-gradient(#E53945,#2563EB); opacity:.45; }
.step .box { flex:1; background:rgba(255,255,255,.96); border:1px solid #E2E9F8; border-radius:16px; padding:14px 18px; }
.step .name { font-family:'Sora',sans-serif; font-weight:600; color:#163B73; }
.step .body { color:#475569; font-size:.900rem; line-height:1.65; margin-top:4px; }

.disclaimer { display:flex; gap:14px; background:#FFF3F4; border:1px solid #FFC4C9; border-radius:16px; padding:16px 18px; color:#7F1D1D; margin:20px 0; font-size:.900rem; line-height:1.65; }
.result { border-radius:24px; padding:28px 30px; margin:18px 0; box-shadow:0 20px 44px -22px rgba(22,59,115,.45); }
.result.neg { border:2px solid #2563EB; background:linear-gradient(160deg,#E8F1FF,#fff 60%); }
.result.pos { border:2px solid #E53945; background:linear-gradient(160deg,#FFEAEC,#fff 60%); }
.result .head { display:flex; align-items:center; gap:16px; font-family:'Sora',sans-serif; font-size:1.500rem; font-weight:600; color:#163B73; }
.result.pos .head { color:#B91C2B; }
.result .badge { width:56px; height:56px; border-radius:50%; display:flex; align-items:center; justify-content:center; }
.stApp .result p { color:#1E293B; line-height:1.7; margin:14px 0 4px; }
.bar-label { display:flex; justify-content:space-between; font-weight:600; color:#1E293B; font-size:.900rem; margin-top:14px; }
.bar { height:12px; background:#E3EAF7; border-radius:99px; overflow:hidden; margin-top:6px; }
.bar div { height:100%; border-radius:99px; }

[class*="st-key-panel"], [data-testid="stForm"] { background:rgba(255,255,255,.95); border:1px solid #E2E9F8; border-radius:20px; padding:22px 26px; box-shadow:0 14px 32px -22px rgba(22,59,115,.4); }
[data-testid="stImage"] img { border-radius:18px; border:1px solid #E2E9F8; box-shadow:0 14px 30px -22px rgba(22,59,115,.45); }
[data-testid="stDataFrame"], [data-testid="stTable"] { background:#fff; border-radius:14px; }
[data-testid="stTabs"] [role="tablist"] { background:rgba(255,255,255,.92); border-radius:14px; padding:5px 8px; gap:6px; border:1px solid #E2E9F8; }
[data-testid="stTabs"] [role="tab"] { padding:6px 14px; border-radius:10px; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background:#EAF1FF; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color:#163B73; font-weight:700; }
[data-testid="stCaptionContainer"] p { color:#475569; }

.block-container .stButton button, .block-container .stDownloadButton button, .block-container .stFormSubmitButton button {
  border-radius:14px; padding:.650rem 1.400rem; background:#fff; border:1.500px solid #BFD0F5; transition:transform .15s, filter .15s; }
.block-container .stButton button p, .block-container .stDownloadButton button p { color:#163B73; font-weight:700; }
.block-container button[kind="primary"], .block-container [data-testid="stBaseButton-primary"], .block-container .stFormSubmitButton button {
  background:linear-gradient(135deg,#E53945 0%,#2563EB 100%); border:0; box-shadow:0 12px 24px -10px rgba(37,99,235,.7); }
.block-container button[kind="primary"] p, .block-container [data-testid="stBaseButton-primary"] p, .block-container .stFormSubmitButton button p { color:#fff; font-weight:700; }
.block-container .stButton button:hover, .block-container .stDownloadButton button:hover, .block-container .stFormSubmitButton button:hover { transform:translateY(-2px); filter:brightness(1.06); }
.block-container .stFormSubmitButton button { width:100%; padding:.850rem; display:flex; justify-content:center; gap:10px; }
.block-container .stFormSubmitButton button::before { content:''; width:20px; height:20px; align-self:center; background:url("__SUBMIT__") center/contain no-repeat; }

[data-testid="stSidebar"] { background:url("__ECG_SIDE__") bottom 20px left/100% 60px no-repeat, linear-gradient(185deg,#0F2A57 0%,#163B73 55%,#6B2B5C 100%); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] button { color:#fff; }
[data-testid="stSidebar"] .stButton button { width:100%; display:flex; justify-content:flex-start; align-items:center; gap:12px; background:transparent; border:0; border-radius:13px; padding:.600rem .850rem; transition:background .2s; }
[data-testid="stSidebar"] .stButton button, [data-testid="stSidebar"] .stButton button > div,
[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] .stButton button p {
  text-align:left !important; justify-content:flex-start !important; width:100%; margin:0; }
[data-testid="stSidebar"] .stButton button p { font-size:.920rem; line-height:1.35; }
[data-testid="stSidebar"] .stButton button:hover { background:rgba(255,255,255,.11); color:#fff; }
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] { background:linear-gradient(120deg,#E53945,#2563EB) !important; box-shadow:0 10px 20px -10px rgba(0,0,0,.6); }
[data-testid="stSidebar"] .stButton button::before { content:''; width:20px; height:20px; flex:none; background-position:center; background-size:contain; background-repeat:no-repeat; }
.brand { text-align:center; padding:0 0 18px; margin-bottom:6px; border-bottom:1px solid rgba(255,255,255,.18); }
.brand img { width:70px; height:70px; filter:drop-shadow(0 10px 14px rgba(0,0,0,.35)); }
.brand .name { font-family:'Sora',sans-serif; font-size:1.400rem; font-weight:700; color:#fff; margin-top:8px; }
.brand .desc { color:#C7DBFF; font-size:.800rem; line-height:1.5; }
.sidenote { color:#D5E3FF; font-size:.780rem; line-height:1.6; border-top:1px solid rgba(255,255,255,.18); padding-top:14px; margin-top:8px; padding-bottom:70px; }
button:focus-visible { outline:3px solid #60A5FA !important; outline-offset:2px; }
@media (max-width:700px) { .hero { padding:28px 24px 90px; } .hero .title { font-size:2.100rem; } .hero .emblem { display:none; }
  .pagehead { padding:18px; gap:14px; } .pagehead .title { font-size:1.300rem; } }
"""


def html(markup: str):
    """Render HTML; indentasi dibuang agar tidak dianggap blok kode Markdown."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def inject_css(nav_icons: dict):
    css = CSS
    for key, value in {"__BG__": background(), "__ECG__": ecg(.6, 2.5), "__ECG_SOFT__": ecg(.25, 2),
                       "__ECG_SIDE__": ecg(.22, 2), "__SUBMIT__": uri(svg("heart-pulse", "#fff"))}.items():
        css = css.replace(key, value)
    for key, name in nav_icons.items():
        css += (f'[data-testid="stSidebar"] .st-key-{key} button::before '
                f'{{ background-image:url("{uri(svg(name, "#fff"))}"); }}\n')
    css = "\n".join(line for line in css.splitlines() if line.strip())  # tanpa baris kosong
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


def brand():
    html(f'<div class="brand"><img alt="Logo CardioPredict" src="{uri(LOGO_SVG)}">'
         '<div class="name">CardioPredict</div>'
         '<div class="desc">Prediksi risiko kardiovaskular dengan SVM</div></div>')


def hero():
    html('<div class="hero"><div><div class="title">CardioPredict</div>'
         '<div class="sub">Sistem Prediksi Penyakit Kardiovaskular Menggunakan Machine Learning SVM</div>'
         '<p>Telusuri data kesehatan pasien, ikuti proses pembentukan model Support Vector Machine, '
         'periksa performanya, lalu coba klasifikasi dari 11 faktor kesehatan. Untuk edukasi dan '
         'penelitian, bukan diagnosis medis.</p></div>'
         f'<div class="emblem">{icon("heart-pulse", "#fff", 104)}</div></div>')


def header(title: str, subtitle: str, name: str):
    html(f'<div class="pagehead"><div class="badge">{icon(name, RED, 32)}</div>'
         f'<div><div class="title">{title}</div><p>{subtitle}</p></div></div>')


def section(title: str, name: str):
    html(f'<div class="section"><span class="chip">{icon(name, "#fff", 20)}</span>{title}</div>')


def explain(text: str):
    html(f'<div class="explain">{icon("info", BLUE, 20)}<div>{text}</div></div>')


def metric_cards(items):
    """items: daftar (nama_ikon, label, nilai, catatan)."""
    cards = "".join(
        f'<div class="stat"><div class="chip">{icon(i, "#fff", 24)}</div><div class="label">{l}</div>'
        f'<div class="value">{v}</div><div class="note">{n}</div></div>' for i, l, v, n in items)
    html(f'<div class="grid">{cards}</div>')


def tiles(items):
    """items: daftar (nama_ikon, judul, isi)."""
    body = "".join(
        f'<div class="tile"><div class="chip">{icon(i, "#fff", 24)}</div><div class="name">{t}</div>'
        f'<div class="body">{b}</div></div>' for i, t, b in items)
    html(f'<div class="grid">{body}</div>')


def steps(items):
    """Alur berurutan. items: daftar (nama_ikon, judul, isi)."""
    body = "".join(
        f'<div class="step"><div class="chip">{icon(i, "#fff", 24)}</div><div class="box">'
        f'<div class="name">{n}. {t}</div><div class="body">{b}</div></div></div>'
        for n, (i, t, b) in enumerate(items, 1))
    html(f'<div class="steps">{body}</div>')


def disclaimer(text: str):
    html(f'<div class="disclaimer">{icon("alert", RED, 24)}<div><b>Disclaimer.</b> {text}</div></div>')


def result_card(pred: int, proba, text: str, labels: dict):
    colors = [BLUE, RED]
    bars = "".join(
        f'<div class="bar-label"><span>Estimasi probabilitas {labels[k]}</span><span>{p:.1%}</span></div>'
        f'<div class="bar"><div style="width:{p * 100:.1f}%;background:{colors[k]}"></div></div>'
        for k, p in enumerate(proba))
    style, name = ("pos", "heart-pulse") if pred == 1 else ("neg", "check")
    html(f'<div class="result {style}"><div class="head"><span class="badge" style="background:{colors[pred]}">'
         f'{icon(name, "#fff", 32)}</span>Hasil Prediksi: Kelas {pred}</div><p>{text}</p>{bars}</div>')
