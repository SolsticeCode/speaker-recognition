import math
import time
from collections import deque

import numpy as np
import sounddevice as sd
import streamlit as st
import torch

from src.model import SpeakerIdentifier

# ──────────────────────────────────────────────────────────────
# Konfigurasi Halaman
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VoiceID • Real-Time Speaker Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SAMPLE_RATE = 16000
WINDOW_SAMPLES = int(1.5 * SAMPLE_RATE)  # 24.000 samples (1.5 detik)
HOP_SAMPLES = int(0.5 * SAMPLE_RATE)     # 8.000 samples (0.5 detik)
PANEL_HEIGHT = 400                       # tinggi panel bawah (agar kiri-kanan sama)


def clean_html(raw_html: str) -> str:
    """Hapus indentasi & baris kosong agar Streamlit tidak merender HTML sebagai blok kode."""
    return "\n".join(
        line.strip() for line in raw_html.strip().splitlines() if line.strip()
    )


@st.cache_resource
def load_identifier(checkpoint_path: str):
    return SpeakerIdentifier.load(checkpoint_path)


# ──────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --bg-0: #040712;
    --bg-1: #0b1220;
    --card: rgba(15, 23, 42, 0.62);
    --card-border: rgba(148, 163, 184, 0.14);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --dim: #64748b;
    --green: #34d399;
    --green-d: #10b981;
    --amber: #fbbf24;
    --cyan: #22d3ee;
    --indigo: #818cf8;
    --radius: 20px;
}

/* Sembunyikan elemen bawaan Streamlit */
#MainMenu, footer, header[data-testid="stHeader"],
section[data-testid="stSidebar"], button[data-testid="collapsedControl"] {
    display: none !important;
}
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2rem !important;
    max-width: 1240px;
}

/* Latar belakang */
.stApp {
    background:
        radial-gradient(900px 500px at 8% -5%, rgba(34, 211, 238, 0.10), transparent 60%),
        radial-gradient(800px 500px at 95% 5%, rgba(129, 140, 248, 0.10), transparent 60%),
        radial-gradient(circle at 50% 120%, #0b1220 0%, #040712 70%);
    color: var(--text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp, .stApp * { box-sizing: border-box; }

/* ── Header ───────────────────────────── */
.top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 16px 24px;
    margin-bottom: 16px;
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: var(--radius);
    backdrop-filter: blur(14px);
}
.brand { display: flex; align-items: center; gap: 14px; }
.brand-logo {
    width: 46px; height: 46px; border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem;
    background: linear-gradient(135deg, rgba(34,211,238,.25), rgba(129,140,248,.25));
    border: 1px solid rgba(148,163,184,.25);
}
.brand-title { font-size: 1.25rem; font-weight: 700; letter-spacing: -0.02em; }
.brand-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }

.live-pill {
    display: inline-flex; align-items: center; gap: 9px;
    padding: 7px 16px; border-radius: 999px;
    font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em;
}
.pill-on  { background: rgba(16,185,129,.14); color: var(--green); border: 1px solid rgba(16,185,129,.4); }
.pill-off { background: rgba(100,116,139,.14); color: var(--muted); border: 1px solid rgba(148,163,184,.25); }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green-d); box-shadow: 0 0 10px var(--green-d); animation: pulse 1.4s ease-in-out infinite; }
.dot-off { background: #64748b; box-shadow: none; animation: none; }
@keyframes pulse { 0%,100% { opacity: 1; transform: scale(1);} 50% { opacity: .45; transform: scale(.8);} }

/* ── Control bar (kolom pertama ditandai .ctrl-anchor) ── */
div[data-testid="stHorizontalBlock"]:has(.ctrl-anchor) {
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: var(--radius);
    padding: 14px 20px 16px 20px;
    margin-bottom: 16px;
    align-items: flex-end !important;
    backdrop-filter: blur(14px);
}
.field-label {
    font-size: 0.68rem; font-weight: 700; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.09em;
    margin-bottom: 6px; height: 14px; line-height: 14px;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: rgba(8, 13, 28, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 12px !important;
    min-height: 44px !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="input"] input {
    color: #e2e8f0 !important;
    font-size: 0.88rem !important;
}
div[data-testid="stToggle"] label p, div[data-testid="stToggle"] p {
    color: #cbd5e1 !important; font-size: 0.86rem !important; font-weight: 500 !important;
}
div[data-testid="stToggle"] { min-height: 44px; display: flex; align-items: center; }

.stButton > button {
    height: 44px !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border: none !important;
    transition: all .2s ease !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
    color: #fff !important;
    box-shadow: 0 4px 18px rgba(16,185,129,.35) !important;
}
.stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 6px 24px rgba(16,185,129,.55) !important; }
.stButton > button[kind="secondary"] {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
    color: #fff !important;
    box-shadow: 0 4px 18px rgba(239,68,68,.35) !important;
}

/* ── Hero card ───────────────────────── */
.hero-card {
    display: grid;
    grid-template-columns: 1fr auto;
    align-items: center;
    gap: 24px;
    padding: 26px 30px;
    margin-bottom: 16px;
    border-radius: var(--radius);
    transition: all .25s ease;
}
.hero-recognized {
    background: linear-gradient(135deg, rgba(16,185,129,.20) 0%, rgba(6,78,59,.28) 100%);
    border: 1px solid rgba(52,211,153,.45);
    box-shadow: 0 10px 40px rgba(16,185,129,.14);
}
.hero-unknown {
    background: linear-gradient(135deg, rgba(245,158,11,.18) 0%, rgba(120,53,15,.28) 100%);
    border: 1px solid rgba(251,191,36,.45);
    box-shadow: 0 10px 40px rgba(245,158,11,.12);
}
.hero-silence {
    background: var(--card);
    border: 1px solid var(--card-border);
}
.hero-left { display: flex; align-items: center; gap: 22px; min-width: 0; }
.avatar-circle {
    width: 78px; height: 78px; flex: none; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.7rem; font-weight: 800; text-transform: uppercase;
}
.av-rec { background: linear-gradient(135deg,#10b981,#059669); color:#fff; box-shadow: 0 0 0 6px rgba(16,185,129,.15), 0 0 28px rgba(16,185,129,.5); }
.av-unk { background: linear-gradient(135deg,#f59e0b,#d97706); color:#fff; box-shadow: 0 0 0 6px rgba(245,158,11,.14); }
.av-sil { background: rgba(51,65,85,.6); color: var(--muted); }
.status-tag { font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; margin-bottom: 6px; }
.speaker-name {
    font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.05;
    text-transform: capitalize; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.hero-right { display: flex; align-items: center; gap: 20px; }
.hero-meta { text-align: right; }
.meta-label { font-size: .68rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .09em; }
.meta-value { font-family: 'JetBrains Mono', monospace; font-size: .82rem; color: #cbd5e1; margin-top: 4px; }

/* ── Stat tiles ──────────────────────── */
.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
.stat-tile {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 16px; padding: 14px 18px; backdrop-filter: blur(12px);
}
.stat-label { font-size: .66rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .09em; }
.stat-value { font-family: 'JetBrains Mono', monospace; font-size: 1.3rem; font-weight: 700; margin-top: 6px; color: var(--text); }
.stat-unit { font-size: .72rem; color: var(--dim); font-weight: 500; margin-left: 4px; }

/* ── Panel (waveform & ranking) ──────── */
.panel {
    display: flex; flex-direction: column;
    height: """ + str(PANEL_HEIGHT) + """px;
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: var(--radius); padding: 22px 24px;
    backdrop-filter: blur(12px);
}
.panel-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
.panel-title { font-size: .74rem; font-weight: 700; text-transform: uppercase; letter-spacing: .09em; color: var(--muted); }
.panel-badge {
    font-family: 'JetBrains Mono', monospace; font-size: .7rem; color: var(--muted);
    padding: 3px 10px; border-radius: 999px; background: rgba(30,41,59,.7); border: 1px solid rgba(148,163,184,.15);
}
.panel-body { flex: 1; min-height: 0; display: flex; flex-direction: column; justify-content: center; }
.panel-scroll { flex: 1; min-height: 0; overflow-y: auto; padding-right: 6px; }
.panel-scroll::-webkit-scrollbar { width: 5px; }
.panel-scroll::-webkit-scrollbar-thumb { background: rgba(148,163,184,.25); border-radius: 99px; }

.wave-wrap {
    flex: 1; min-height: 0; display: flex; align-items: center;
    background: rgba(5, 8, 17, 0.55); border: 1px solid rgba(148,163,184,.1);
    border-radius: 14px; padding: 10px 12px;
}
.meter-row { display: flex; align-items: center; gap: 12px; margin-top: 16px; }
.meter-label { font-size: .66rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .09em; flex: none; }
.meter-track { flex: 1; height: 8px; border-radius: 999px; background: rgba(30,41,59,.85); overflow: hidden; }
.meter-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #10b981 0%, #fbbf24 75%, #ef4444 100%); transition: width .15s ease; }
.meter-db { font-family: 'JetBrains Mono', monospace; font-size: .74rem; color: #cbd5e1; flex: none; min-width: 74px; text-align: right; }

/* ── Ranking ─────────────────────────── */
.rank-row { margin-bottom: 14px; }
.rank-meta { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: .88rem; }
.rank-name { font-weight: 600; text-transform: capitalize; color: #e2e8f0; }
.rank-name-top { color: var(--green); font-weight: 700; }
.rank-score { font-family: 'JetBrains Mono', monospace; font-size: .8rem; color: var(--muted); }
.bar-track { width: 100%; height: 9px; background: rgba(30,41,59,.85); border-radius: 999px; overflow: hidden; }
.bar-fill-top { height: 100%; border-radius: 999px; background: linear-gradient(90deg,#06b6d4 0%,#10b981 100%); box-shadow: 0 0 10px rgba(16,185,129,.5); transition: width .2s ease; }
.bar-fill-normal { height: 100%; border-radius: 999px; background: linear-gradient(90deg,#3b82f6 0%,#6366f1 100%); opacity: .7; transition: width .2s ease; }
.empty-state { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; text-align: center; color: var(--dim); font-size: .88rem; }
.empty-icon { font-size: 2rem; opacity: .6; }
</style>
"""
st.markdown(clean_html(CSS), unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Komponen HTML / SVG
# ──────────────────────────────────────────────────────────────
def build_gauge_svg(value: float, color: str, text_color: str) -> str:
    size, r, stroke = 92, 38, 8
    circ = 2 * math.pi * r
    pct = max(0.0, min(1.0, value))
    dash = pct * circ
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="rgba(148,163,184,.18)" stroke-width="{stroke}"/>'
        f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="{color}" stroke-width="{stroke}" '
        f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {circ:.1f}" '
        f'transform="rotate(-90 {size/2} {size/2})"/>'
        f'<text x="50%" y="50%" text-anchor="middle" dominant-baseline="central" '
        f'font-family="JetBrains Mono, monospace" font-size="17" font-weight="700" fill="{text_color}">{value:.2f}</text>'
        f'</svg>'
    )


def build_waveform_svg(buffer: np.ndarray, is_active: bool) -> str:
    num_bars = 80
    usable = (len(buffer) // num_bars) * num_bars  # pastikan habis dibagi
    bins = buffer[:usable].reshape(num_bars, -1)
    peaks = np.max(np.abs(bins), axis=1)
    scaled = np.clip(peaks * 4.5, 0.05, 1.0)

    width, height = 800, 190
    step = width / num_bars
    bar_w = step * 0.56
    grad = "wgA" if is_active else "wgI"

    rects = []
    for i, amp in enumerate(scaled):
        bar_h = max(5.0, float(amp) * (height - 20))
        x = i * step + (step - bar_w) / 2
        y = (height - bar_h) / 2
        opacity = (0.5 + 0.5 * float(amp)) if is_active else 0.4
        rects.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'rx="{bar_w/2:.1f}" fill="url(#{grad})" fill-opacity="{opacity:.2f}"/>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'preserveAspectRatio="none" style="display:block;">'
        f'<defs>'
        f'<linearGradient id="wgA" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="#22d3ee"/><stop offset="100%" stop-color="#34d399"/></linearGradient>'
        f'<linearGradient id="wgI" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="#475569"/><stop offset="100%" stop-color="#64748b"/></linearGradient>'
        f'</defs>'
        f'<line x1="0" y1="{height/2}" x2="{width}" y2="{height/2}" stroke="rgba(148,163,184,.12)" stroke-width="1" stroke-dasharray="4 6"/>'
        + "".join(rects)
        + "</svg>"
    )


def build_hero_html(speaker: str, conf: float, raw_speaker: str, raw_conf: float) -> str:
    if speaker == "Silence":
        gauge = build_gauge_svg(0.0, "#475569", "#64748b")
        return clean_html(f"""
        <div class="hero-card hero-silence">
            <div class="hero-left">
                <div class="avatar-circle av-sil">•••</div>
                <div>
                    <div class="status-tag" style="color:#94a3b8;">Standby • Menunggu Suara</div>
                    <div class="speaker-name" style="color:#cbd5e1;">Silence</div>
                </div>
            </div>
            <div class="hero-right">
                <div class="hero-meta">
                    <div class="meta-label">Voice Activity</div>
                    <div class="meta-value">VAD &lt; 60%</div>
                </div>
                {gauge}
            </div>
        </div>
        """)
    if speaker == "Unknown":
        gauge = build_gauge_svg(conf, "#fbbf24", "#fde68a")
        return clean_html(f"""
        <div class="hero-card hero-unknown">
            <div class="hero-left">
                <div class="avatar-circle av-unk">?</div>
                <div>
                    <div class="status-tag" style="color:#fbbf24;">Tidak Terdaftar</div>
                    <div class="speaker-name" style="color:#fef3c7;">Unknown</div>
                </div>
            </div>
            <div class="hero-right">
                <div class="hero-meta">
                    <div class="meta-label">Raw Prediction</div>
                    <div class="meta-value">{raw_speaker} · {raw_conf:.3f}</div>
                </div>
                {gauge}
            </div>
        </div>
        """)
    initials = speaker[:2].upper()
    gauge = build_gauge_svg(conf, "#34d399", "#ecfdf5")
    return clean_html(f"""
    <div class="hero-card hero-recognized">
        <div class="hero-left">
            <div class="avatar-circle av-rec">{initials}</div>
            <div>
                <div class="status-tag" style="color:#34d399;">Pembicara Terverifikasi</div>
                <div class="speaker-name" style="color:#ffffff;">{speaker}</div>
            </div>
        </div>
        <div class="hero-right">
            <div class="hero-meta">
                <div class="meta-label">Raw Prediction</div>
                <div class="meta-value">{raw_speaker} · {raw_conf:.3f}</div>
            </div>
            {gauge}
        </div>
    </div>
    """)


def build_stats_html(hop: int, rms_db: float, use_ema: bool) -> str:
    level = f"{rms_db:.1f}" if rms_db > -79 else "—"
    ema_txt = "EMA ×3" if use_ema else "Off"
    return clean_html(f"""
    <div class="stat-grid">
        <div class="stat-tile"><div class="stat-label">Hop</div><div class="stat-value">#{hop}</div></div>
        <div class="stat-tile"><div class="stat-label">Level</div><div class="stat-value">{level}<span class="stat-unit">dBFS</span></div></div>
        <div class="stat-tile"><div class="stat-label">Window</div><div class="stat-value">1.5<span class="stat-unit">detik</span></div></div>
        <div class="stat-tile"><div class="stat-label">Smoothing</div><div class="stat-value">{ema_txt}</div></div>
    </div>
    """)


def build_wave_panel(buffer: np.ndarray, is_active: bool, rms_db: float) -> str:
    svg = build_waveform_svg(buffer, is_active)
    meter_pct = max(0.0, min(100.0, (rms_db + 60.0) / 60.0 * 100.0))
    db_txt = f"{rms_db:.1f} dBFS" if rms_db > -79 else "— dBFS"
    badge = "● Merekam" if is_active else "○ Idle"
    return clean_html(f"""
    <div class="panel">
        <div class="panel-head">
            <span class="panel-title">Sinyal Audio Real-Time</span>
            <span class="panel-badge">{badge} · 1.5s</span>
        </div>
        <div class="wave-wrap">{svg}</div>
        <div class="meter-row">
            <span class="meter-label">Level</span>
            <div class="meter-track"><div class="meter-fill" style="width:{meter_pct:.0f}%;"></div></div>
            <span class="meter-db">{db_txt}</span>
        </div>
    </div>
    """)


def build_rank_panel(scores: dict, active_speaker: str) -> str:
    head = (
        '<div class="panel-head">'
        '<span class="panel-title">Peringkat Kemiripan Suara</span>'
        '<span class="panel-badge">Cosine Score</span>'
        '</div>'
    )
    if not scores:
        body = (
            '<div class="empty-state"><div class="empty-icon">🎧</div>'
            '<div>Mulai berbicara untuk melihat<br>peringkat kemiripan suara…</div></div>'
        )
        return clean_html(f'<div class="panel">{head}{body}</div>')

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    rows = []
    for idx, (spk, sc) in enumerate(sorted_items):
        pct = max(4.0, min(100.0, ((sc + 0.25) / 1.0) * 100.0))
        is_top = idx == 0 and active_speaker not in ("Silence", "Unknown")
        name_cls = "rank-name rank-name-top" if is_top else "rank-name"
        fill_cls = "bar-fill-top" if is_top else "bar-fill-normal"
        badge = "★ " if is_top else f"#{idx + 1} "
        rows.append(
            f'<div class="rank-row">'
            f'<div class="rank-meta"><span class="{name_cls}">{badge}{spk}</span>'
            f'<span class="rank-score">{sc:+.3f}</span></div>'
            f'<div class="bar-track"><div class="{fill_cls}" style="width:{pct:.1f}%;"></div></div>'
            f'</div>'
        )
    body = f'<div class="panel-scroll">{"".join(rows)}</div>'
    return clean_html(f'<div class="panel">{head}{body}</div>')


# ──────────────────────────────────────────────────────────────
# State
# ──────────────────────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state.running = False

# 1. Header
if st.session_state.running:
    pill_html = '<span class="live-pill pill-on"><span class="dot"></span>LIVE MIC ACTIVE</span>'
else:
    pill_html = '<span class="live-pill pill-off"><span class="dot dot-off"></span>STANDBY</span>'

st.markdown(
    clean_html(f"""
    <div class="top-header">
        <div class="brand">
            <div class="brand-logo">🎙️</div>
            <div>
                <div class="brand-title">VoiceID Biometrics</div>
                <div class="brand-sub">ECAPA-TDNN 192-d • Silero VAD • 1.5s Circular Ring-Buffer</div>
            </div>
        </div>
        <div>{pill_html}</div>
    </div>
    """),
    unsafe_allow_html=True,
)

# 2. Control bar
devices = sd.query_devices()
input_devices = {
    f"{i}: {d['name']}": i
    for i, d in enumerate(devices)
    if d["max_input_channels"] > 0
}

ctrl_mic, ctrl_ckpt, ctrl_ema, ctrl_btn = st.columns([2.2, 1.7, 1.0, 1.1], gap="medium")

with ctrl_mic:
    st.markdown('<span class="ctrl-anchor"></span><div class="field-label">Perangkat Mikrofon</div>', unsafe_allow_html=True)
    selected_device_name = st.selectbox(
        "Perangkat Mikrofon",
        options=list(input_devices.keys()),
        disabled=st.session_state.running,
        label_visibility="collapsed",
    )
    device_id = input_devices[selected_device_name]

with ctrl_ckpt:
    st.markdown('<div class="field-label">Model Checkpoint</div>', unsafe_allow_html=True)
    checkpoint_path = st.text_input(
        "Model Checkpoint",
        value="checkpoints/speaker_id.pt",
        disabled=st.session_state.running,
        label_visibility="collapsed",
    )

with ctrl_ema:
    st.markdown('<div class="field-label">Penghalusan</div>', unsafe_allow_html=True)
    use_ema = st.toggle("3-Hop EMA", value=True)

with ctrl_btn:
    st.markdown('<div class="field-label">&nbsp;</div>', unsafe_allow_html=True)
    if not st.session_state.running:
        if st.button("▶  Mulai Live", type="primary", use_container_width=True):
            st.session_state.running = True
            st.rerun()
    else:
        if st.button("⏹  Hentikan", type="secondary", use_container_width=True):
            st.session_state.running = False
            st.rerun()

# 3. Layout utama: Hero (penuh) → Statistik (4 tile) → Dua panel sama tinggi
hero_placeholder = st.empty()
stats_placeholder = st.empty()

col_left, col_right = st.columns(2, gap="medium")
with col_left:
    wave_placeholder = st.empty()
with col_right:
    rank_placeholder = st.empty()

# Tampilan awal (standby)
if not st.session_state.running:
    hero_placeholder.markdown(build_hero_html("Silence", 0.0, "Silence", 0.0), unsafe_allow_html=True)
    stats_placeholder.markdown(build_stats_html(0, -80.0, use_ema), unsafe_allow_html=True)
    wave_placeholder.markdown(
        build_wave_panel(np.zeros(WINDOW_SAMPLES, dtype=np.float32), False, -80.0),
        unsafe_allow_html=True,
    )
    rank_placeholder.markdown(build_rank_panel({}, "Silence"), unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# Loop Streaming Real-Time
# ──────────────────────────────────────────────────────────────
if st.session_state.running:
    try:
        identifier = load_identifier(checkpoint_path)
    except Exception as e:
        st.error(f"Gagal memuat checkpoint: {e}")
        st.session_state.running = False
        st.stop()

    ring_buffer = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    score_history = deque(maxlen=3)
    hop_count = 0

    try:
        with sd.InputStream(
            device=device_id,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=HOP_SAMPLES,
        ) as stream:
            while st.session_state.running:
                audio_chunk, _ = stream.read(HOP_SAMPLES)
                chunk_1d = audio_chunk.flatten()

                ring_buffer = np.roll(ring_buffer, -len(chunk_1d))
                ring_buffer[-len(chunk_1d):] = chunk_1d
                hop_count += 1

                window_tensor = torch.from_numpy(ring_buffer.copy())
                result = identifier.predict_window(window_tensor)

                raw_speaker = result["speaker_id"]
                scores = result.get("scores", {})
                conf = result.get("confidence", 0.0)

                if use_ema and scores and raw_speaker != "Silence":
                    score_history.append(scores)
                    avg_scores = {
                        spk: float(np.mean([h.get(spk, 0.0) for h in score_history]))
                        for spk in scores
                    }
                    best_spk = max(avg_scores, key=avg_scores.get)
                    best_conf = avg_scores[best_spk]
                    display_speaker = raw_speaker if raw_speaker == "Unknown" else best_spk
                    display_conf = conf if raw_speaker == "Unknown" else best_conf
                    display_scores = avg_scores
                else:
                    if raw_speaker == "Silence":
                        score_history.clear()
                    display_speaker = raw_speaker
                    display_conf = conf
                    display_scores = scores

                is_speaking = display_speaker != "Silence"
                rms_db = float(20 * np.log10(np.sqrt(np.mean(ring_buffer**2)) + 1e-8))

                hero_placeholder.markdown(
                    build_hero_html(display_speaker, display_conf, raw_speaker, conf),
                    unsafe_allow_html=True,
                )
                stats_placeholder.markdown(
                    build_stats_html(hop_count, rms_db, use_ema),
                    unsafe_allow_html=True,
                )
                wave_placeholder.markdown(
                    build_wave_panel(ring_buffer, is_speaking, rms_db),
                    unsafe_allow_html=True,
                )
                rank_placeholder.markdown(
                    build_rank_panel(display_scores, display_speaker),
                    unsafe_allow_html=True,
                )

                time.sleep(0.02)

    except Exception as e:
        st.error(f"Error pada stream audio: {e}")
        st.session_state.running = False
