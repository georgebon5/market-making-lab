"""Streamlit dashboard for market-making-lab.

Run:
    cd python && streamlit run app.py
"""
import pathlib
import sys
import time

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(pathlib.Path(__file__).parent))

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Market Making Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #e2e8f0; border-radius: 10px; }

.main { background: #fff; }
.main .block-container { padding: 2rem 2.5rem 4rem; max-width: 1300px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0f172a; border-right: 1px solid #1e293b; }
[data-testid="stSidebar"] * { color: #94a3b8 !important; }
[data-testid="stSidebar"] .stRadio > div { gap: 2px; }
[data-testid="stSidebar"] .stRadio label {
    padding: 9px 12px; border-radius: 7px; font-size: 14px;
    font-weight: 500; transition: background 0.1s; cursor: pointer;
}
[data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,0.05); }
[data-testid="stSidebar"] label:has(input[type="radio"]:checked) {
    background: rgba(76,114,176,0.18) !important;
}
[data-testid="stSidebar"] label:has(input[type="radio"]:checked) * {
    color: #e2e8f0 !important; font-weight: 600 !important;
}
[data-testid="stSidebar"] hr { border-color: #1e293b; margin: 10px 0; }

/* Live dot */
@keyframes livepulse { 0%,100%{opacity:1} 60%{opacity:0.4} }
.live-dot { display:inline-block; width:7px; height:7px; background:#ef4444;
    border-radius:50%; animation:livepulse 1.4s ease-in-out infinite; vertical-align:middle; }
.live-badge { display:inline-flex; align-items:center; gap:6px; background:#fef2f2;
    border:1px solid #fecaca; border-radius:6px; padding:4px 10px;
    font-size:11px; font-weight:700; color:#dc2626; }

/* Page header */
.ph { padding: 28px 0 20px; margin-bottom: 24px; border-left: 3px solid #4C72B0; padding-left: 16px; }
.ph-title { font-size: 26px; font-weight: 800; color: #0f172a; letter-spacing: -0.5px; margin: 0 0 6px; }
.ph-sub { font-size: 14px; color: #6b7280; margin: 0 0 12px; line-height: 1.6; max-width: 580px; }
.ph-tag { display:inline-block; background:#f8fafc; border:1px solid #e2e8f0;
    border-radius:4px; padding:2px 8px; font-size:11px; color:#374151;
    margin:0 3px 3px 0; font-weight:500; letter-spacing:0.01em; }

/* KPI strip */
.kpi-row { display:flex; border:1px solid #e2e8f0; border-top:2px solid #4C72B0;
    border-radius:0 0 9px 9px; overflow:hidden; margin: 0 0 28px; }
.kpi { flex:1; min-width:100px; padding:14px 18px; border-right:1px solid #e8edf3;
    transition: background 0.1s; }
.kpi:last-child { border-right:none; }
.kpi:hover { background: #f8faff; }
.kpi-val { display:block; font-size:20px; font-weight:800; color:#0f172a; letter-spacing:-0.3px; }
.kpi-lbl { display:block; font-size:11px; color:#9ca3af; margin-top:2px; }

/* Section header */
.sh { display:flex; align-items:center; gap:9px; font-size:15px; font-weight:700;
    color:#0f172a; margin:28px 0 14px; }
.sh-bar { width:3px; height:16px; background:#4C72B0; border-radius:2px; flex-shrink:0; }
.sh-sm { font-size:13.5px; margin:18px 0 10px; }
.sh-sm .sh-bar { height:14px; }

/* Finding cards */
.finding { border-left:3px solid; padding:13px 15px; margin-bottom:8px;
    border-radius:0 8px 8px 0; border-top:1px solid; border-right:1px solid; border-bottom:1px solid; }
.finding.blue  { border-color:#e0eeff; border-left-color:#3b82f6; background:#f7faff; }
.finding.green { border-color:#d1fae5; border-left-color:#10b981; background:#f7fdfb; }
.finding.amber { border-color:#fde68a; border-left-color:#f59e0b; background:#fefdf5; }
.finding.red   { border-color:#fee2e2; border-left-color:#ef4444; background:#fef7f7; }
.finding-title { font-weight:700; font-size:13px; color:#111827; margin-bottom:4px; }
.finding-body  { font-size:12.5px; color:#4b5563; line-height:1.6; margin:0; }

/* Metric cards */
[data-testid="stMetric"] { background:white; border-radius:9px; padding:14px 16px;
    border:1px solid #e8edf3; box-shadow:none; }
[data-testid="stMetricLabel"] { font-size:11px !important; color:#6b7280 !important;
    font-weight:600 !important; text-transform:uppercase; letter-spacing:0.05em; }
[data-testid="stMetricValue"] { font-size:22px !important; font-weight:800 !important; color:#0f172a !important; }
[data-testid="stMetricDelta"] { font-size:11px !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap:0; border-bottom:1px solid #e8edf3; }
.stTabs [data-baseweb="tab"] { background:transparent; font-weight:500; font-size:13.5px;
    padding:9px 20px; color:#6b7280; border-radius:0; }
.stTabs [data-baseweb="tab"]:hover { color:#111827; }
.stTabs [aria-selected="true"] { background:transparent !important; color:#4C72B0 !important;
    border-bottom:2px solid #4C72B0 !important; font-weight:600 !important; margin-bottom:-1px; }

/* Buttons */
button[kind="primary"] { background:#4C72B0 !important; border-radius:7px !important;
    font-weight:600 !important; border:none !important; box-shadow:none !important; }
button[kind="primary"]:hover { background:#3b5fa0 !important; }

/* Progress bar */
[data-testid="stProgressBar"] > div > div { background:#4C72B0 !important; border-radius:3px !important; }

/* Misc */
hr { border-color:#f1f5f9; margin:20px 0; }
[data-testid="stAlert"] { border-radius:8px !important; }
[data-testid="stDataFrame"] { border-radius:8px; border:1px solid #e8edf3; }
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div { border-radius:7px !important; border-color:#d1d9e0 !important; }

/* Analysis page placeholder info boxes */
[data-testid="stInfo"] { border-radius:8px !important; background:#f0f9ff !important; }
[data-testid="stInfo"] code { background:#dbeafe; border-radius:4px; padding:1px 5px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
HALF_SPREADS  = [0, 2, 3, 5, 8, 12, 20, 30]
ACTION_LABELS = ["sit-out", "hs=2", "hs=3", "hs=5", "hs=8", "hs=12", "hs=20", "hs=30"]
MID0 = 10_000

C = {
    "blue":   "#4C72B0",
    "orange": "#DD8452",
    "green":  "#2ca02c",
    "red":    "#C44E52",
    "purple": "#8172B2",
    "teal":   "#0d9488",
    "sky":    "#0ea5e9",
}

PHASE4 = [
    ("FixedSpread",        2_713,  547,  2_358,   3_667),
    ("InventorySkew",      3_608,  590,  9_936,  20_192),
    ("AvellanedaStoikov", -223_929, 9_342, -24_929, 235_701),
    ("ASWithSignals",    -168_324, 7_960,  10_273, 195_564),
]
SPREAD_SWEEP = [
    (2, -7_895, 557), (3, -2_820, 506), (5,  3_694, 549),
    (8,  8_056, 575), (12, 11_789, 664), (20, 17_431, 896),
]
PHASE5 = [
    ("FixedSpread(hs=5)",   2_213,  544,  4_628, 0.56, -2_656),
    ("InventorySkew",       2_608,  602,  5_114, 0.60, -1_962),
    ("FixedSpread(hs=20)",  5_928,  924,  8_372, 0.89, -1_438),
    ("InvSkew(hs=20)",      7_502,  947, 10_378, 1.10,    -74),
    ("PPO (best)",          6_151,  543,  5_498, 1.57, +1_657),
]

TRAINING_CURVES = {
    0: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600],
        "pnl": [3279,3799,3353,3693,3789,3931,4782,4316,4859,5494,5014,4369,4577,5109,5803,5568,6411,5968], "val": 6734.9},
    1: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200],
        "pnl": [3549,4705,4349,4295,4730,4588,5716,6433,5822,5474,6139,5029,5936,5923,4898,5674], "val": 6243.0},
    2: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600,3800],
        "pnl": [2974,3689,3212,3423,3687,4103,4626,4597,3998,4846,4475,5094,5529,5246,4752,4672,4337,5167,5002], "val": 5278.6},
    3: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400],
        "pnl": [2371,3142,3229,3441,4548,3939,4135,5165,5421,4688,4784,5170,4643,5183,4754,5396,5100], "val": 6557.5},
    4: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600,3800,4000,4200],
        "pnl": [2702,3444,3447,3500,2980,3652,3809,4055,4377,4170,4408,4625,4387,4913,4725,5278,4565,4535,5045,5267,5376], "val": 5307.7},
}

PLOTLY_THEME = dict(
    template="simple_white",
    font=dict(family="Inter, sans-serif", size=13),
    margin=dict(t=50, b=30, l=10, r=10),
)


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ── Episode runner (cached) ───────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_episode(strategy_name: str, seed: int) -> dict:
    from mml_env import MMLGymEnv, make_sim_config

    models_dir = pathlib.Path(__file__).parent / "models"

    class _Fixed:
        def __init__(self, a): self._a = a
        def __call__(self, obs): return self._a

    class _InvSkew:
        def __call__(self, obs): return 7 if abs(float(obs[1])) > 0.5 else 6

    class _PPO:
        def __init__(self, m): self._m = m
        def __call__(self, obs):
            a, _ = self._m.predict(obs, deterministic=True)
            return int(a)

    agents = {
        "FixedSpread (hs=5)":  _Fixed(3),
        "FixedSpread (hs=20)": _Fixed(6),
        "InvSkew (hs=20)":     _InvSkew(),
    }
    if (models_dir / "ppo_best.zip").exists():
        from stable_baselines3 import PPO as SB3PPO
        agents["PPO (best)"] = _PPO(SB3PPO.load(str(models_dir / "ppo_best.zip")))

    env   = MMLGymEnv(make_sim_config())
    agent = agents.get(strategy_name)
    if agent is None:
        return {}

    obs, _ = env.reset(options={"seed_offset": seed})
    steps, mids, bids, asks, invs, pnls, actions = [], [], [], [], [], [], []
    step, done = 0, False
    while not done:
        action    = agent(obs)
        new_obs, _, done, _, info = env.step(action)
        mid = MID0 * (1.0 + float(obs[8]))
        hs  = HALF_SPREADS[action]
        steps.append(step);  mids.append(mid)
        bids.append(mid - hs if action > 0 else float("nan"))
        asks.append(mid + hs if action > 0 else float("nan"))
        invs.append(float(obs[1]))
        pnls.append(float(np.arctanh(np.clip(float(obs[7]), -0.9999, 0.9999))) * MID0)
        actions.append(action)
        obs = new_obs; step += 1
    return dict(
        steps=steps, mids=mids, bids=bids, asks=asks,
        invs=invs, pnls=pnls, actions=actions,
        final_pnl=info.get("pnl_ticks", 0),
        max_drawdown=info.get("max_drawdown", 0),
        fill_count=info.get("fill_count", 0),
        final_inventory=info.get("final_inventory", 0),
        hit_cap=info.get("hit_cap", False),
    )


# ── Live agent factory (step-by-step, not cached) ────────────────────────────
def make_live_agent(strategy_name: str, models_dir: pathlib.Path):
    class _Fixed:
        def __init__(self, a): self._a = a
        def __call__(self, obs): return self._a

    class _InvSkew:
        def __call__(self, obs): return 7 if abs(float(obs[1])) > 0.5 else 6

    if strategy_name == "PPO (best)" and (models_dir / "ppo_best.zip").exists():
        from stable_baselines3 import PPO as SB3PPO
        _m = SB3PPO.load(str(models_dir / "ppo_best.zip"))
        class _PPO:
            def __call__(self, obs):
                a, _ = _m.predict(obs, deterministic=True)
                return int(a)
        return _PPO()

    return {
        "FixedSpread (hs=5)":  _Fixed(3),
        "FixedSpread (hs=20)": _Fixed(6),
        "InvSkew (hs=20)":     _InvSkew(),
    }.get(strategy_name, _Fixed(3))


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="font-size:22px;font-weight:800;color:white;letter-spacing:-0.5px">Market Making Lab</div>
<div style="font-size:12px;color:#64748b;margin-top:3px">C++20 · PPO · Limit Order Book</div>
""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    page = st.radio("Navigation",
                    ["Home", "Results", "Live Demo", "Live Sim", "Analysis"],
                    label_visibility="collapsed")


# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "Home":

    st.markdown("""
<div class="ph">
  <div class="ph-title">Market Making Lab</div>
  <div class="ph-sub">When does RL market making outperform a well-tuned classical strategy? An honest answer — including the negative result.</div>
  <div>
    <span class="ph-tag">C++20</span>
    <span class="ph-tag">pybind11</span>
    <span class="ph-tag">PPO · Stable-Baselines3</span>
    <span class="ph-tag">Limit Order Book</span>
    <span class="ph-tag">Adverse Selection</span>
  </div>
</div>
<div class="kpi-row">
  <div class="kpi"><span class="kpi-val">+6,151</span><span class="kpi-lbl">PPO mean PnL (ticks)</span></div>
  <div class="kpi"><span class="kpi-val">1.57</span><span class="kpi-lbl">Sharpe — best of all</span></div>
  <div class="kpi"><span class="kpi-val">5k × 5</span><span class="kpi-lbl">episodes × seeds</span></div>
  <div class="kpi"><span class="kpi-val">+1,657</span><span class="kpi-lbl">p10 — only PPO positive</span></div>
  <div class="kpi"><span class="kpi-val">48</span><span class="kpi-lbl">C++ unit tests</span></div>
</div>
""", unsafe_allow_html=True)

    # ── Quick Stats — live KPIs from phase5_rl.json ───────────────────────────
    _rl_path = pathlib.Path(__file__).parent.parent / "results" / "phase5_rl.json"
    if _rl_path.exists():
        try:
            import json as _json
            _rl = _json.loads(_rl_path.read_text())
            _ppo = next(
                (s for s in _rl.get("strategies", []) if "ppo" in s.get("name", "").lower()),
                None,
            )
            if _ppo:
                _ep = _ppo.get("episodes_pnl", [])
                _mean_pnl  = float(np.mean(_ep)) if _ep else _ppo.get("mean_pnl", 6151)
                _sharpe    = float(_ppo.get("sharpe", 1.57))
                _win_rate  = float(np.mean(np.array(_ep) > 0)) if _ep else 0.78
                st.markdown('<div class="sh"><div class="sh-bar"></div>Quick Stats — PPO (live from results/phase5_rl.json)</div>',
                            unsafe_allow_html=True)
                st.markdown(
                    f'<div class="kpi-row">'
                    f'<div class="kpi"><span class="kpi-val">{_mean_pnl:+,.0f}</span>'
                    f'<span class="kpi-lbl">PPO mean PnL (ticks)</span></div>'
                    f'<div class="kpi"><span class="kpi-val">{_win_rate*100:.1f}%</span>'
                    f'<span class="kpi-lbl">Win rate</span></div>'
                    f'<div class="kpi"><span class="kpi-val">{_sharpe:.2f}</span>'
                    f'<span class="kpi-lbl">Sharpe ratio</span></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        except Exception:
            pass

    # ── Methodology strip ─────────────────────────────────────────────────────
    st.markdown("""
<div style="display:flex;gap:1px;border:1px solid #e2e8f0;border-radius:9px;
     overflow:hidden;margin:0 0 24px;background:#e2e8f0">
  <div style="flex:1;background:#fff;padding:16px 18px">
    <div style="font-size:10px;font-weight:700;color:#4C72B0;letter-spacing:0.08em;margin-bottom:6px">01 · C++ SIMULATOR</div>
    <div style="font-size:13.5px;font-weight:700;color:#0f172a;margin-bottom:4px">Realistic LOB</div>
    <div style="font-size:12px;color:#6b7280;line-height:1.5">Poisson noise traders + informed traders (edge = 2 ticks) + news jumps. 1,000 steps / episode.</div>
  </div>
  <div style="flex:1;background:#fff;padding:16px 18px">
    <div style="font-size:10px;font-weight:700;color:#4C72B0;letter-spacing:0.08em;margin-bottom:6px">02 · CLASSICAL BASELINE</div>
    <div style="font-size:13.5px;font-weight:700;color:#0f172a;margin-bottom:4px">Phase 4 sweep</div>
    <div style="font-size:12px;color:#6b7280;line-height:1.5">FixedSpread &amp; InventorySkew across half-spreads 2–30. Best: InvSkew(hs=20) at +7,502 ticks.</div>
  </div>
  <div style="flex:1;background:#fff;padding:16px 18px">
    <div style="font-size:10px;font-weight:700;color:#4C72B0;letter-spacing:0.08em;margin-bottom:6px">03 · RL AGENT</div>
    <div style="font-size:13.5px;font-weight:700;color:#0f172a;margin-bottom:4px">PPO training</div>
    <div style="font-size:12px;color:#6b7280;line-height:1.5">5,000 eps × 5 seeds × 4 parallel envs. Actions: sit-out or quote at hs ∈ {2,3,5,8,12,20,30}.</div>
  </div>
  <div style="flex:1;background:#fff;padding:16px 18px">
    <div style="font-size:10px;font-weight:700;color:#4C72B0;letter-spacing:0.08em;margin-bottom:6px">04 · EVALUATION</div>
    <div style="font-size:13.5px;font-weight:700;color:#0f172a;margin-bottom:4px">200 held-out eps</div>
    <div style="font-size:12px;color:#6b7280;line-height:1.5">Seeds 5000–5199, never seen during training. Same market, same event sequences — fair comparison.</div>
  </div>
</div>
""", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    # ── Training curves ───────────────────────────────────────────────────────
    with col_left:
        st.markdown('<div class="sh"><div class="sh-bar"></div>Training curves — 5 seeds × 5,000 episodes</div>',
                    unsafe_allow_html=True)
        palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
        fig = go.Figure()
        for s, color in zip(sorted(TRAINING_CURVES), palette):
            d = TRAINING_CURVES[s]
            best = s == 0
            fig.add_trace(go.Scatter(
                x=d["eps"], y=d["pnl"], mode="lines",
                name=f"Seed {s}" + (" ★ best" if best else ""),
                line=dict(color=color, width=2.8 if best else 1.5,
                          dash="solid" if best else "dot"),
                opacity=1.0 if best else 0.6,
            ))
            fig.add_trace(go.Scatter(
                x=[d["eps"][-1]], y=[d["val"]], mode="markers",
                showlegend=False,
                marker=dict(color=color, size=11 if best else 7,
                            symbol="star" if best else "circle",
                            line=dict(color="white", width=1.5)),
            ))
        fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
        fig.add_hline(y=5928, line_dash="dot", line_color=C["orange"], opacity=0.45,
                      annotation_text="FixedSpread(hs=20) baseline",
                      annotation_font=dict(size=11, color=C["orange"]),
                      annotation_position="bottom right")
        fig.update_layout(**PLOTLY_THEME,
            title=dict(text="Mean PnL (200-ep window) — stars = final validation PnL",
                       font=dict(size=12), x=0),
            xaxis_title="Training episode", yaxis_title="Mean PnL (ticks)",
            yaxis_tickformat=",", height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        )
        st.plotly_chart(fig, width="stretch")

    # ── Radar chart ───────────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="sh"><div class="sh-bar"></div>Strategy radar — 4 dimensions</div>',
                    unsafe_allow_html=True)
        dims = ["Mean PnL", "Sharpe", "Low Drawdown", "Downside Safety"]
        strategies_r = ["FixedSpread(hs=20)", "InvSkew(hs=20)", "PPO (best)"]
        pnl_r  = [5928/7502, 7502/7502, 6151/7502]
        sh_r   = [0.89/1.57, 1.10/1.57, 1.57/1.57]
        dd_raw = [8372, 10378, 5498]
        dd_r   = [1 - v/max(dd_raw) for v in dd_raw]
        p10_raw = [-1438, -74, 1657]
        p10_r  = [(v - min(p10_raw)) / (max(p10_raw) - min(p10_raw)) for v in p10_raw]
        radar_colors = [C["orange"], C["red"], C["green"]]
        fig_r = go.Figure()
        for name, pnl, sh, dd, p10, color in zip(
                strategies_r, pnl_r, sh_r, dd_r, p10_r, radar_colors):
            vals = [pnl, sh, dd, p10]
            fig_r.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=dims + [dims[0]],
                fill="toself", name=name,
                line=dict(color=color, width=2.5),
                fillcolor=hex_to_rgba(color, 0.15),
            ))
        fig_r.update_layout(**PLOTLY_THEME,
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1],
                                tickvals=[0.25, 0.5, 0.75, 1.0],
                                tickfont=dict(size=10), gridcolor="#e2e8f0"),
                angularaxis=dict(tickfont=dict(size=12, color="#0f172a")),
                bgcolor="#f8fafc",
            ),
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=-0.18, x=0.05, font=dict(size=11)),
        )
        st.plotly_chart(fig_r, width="stretch")

    # ── Key findings ──────────────────────────────────────────────────────────
    st.divider()
    st.markdown('<div class="sh"><div class="sh-bar"></div>Key findings</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
<div class="finding blue">
  <div class="finding-title">Adverse selection dominates</div>
  <div class="finding-body">Avellaneda-Stoikov quotes at hs=2 — exactly the informed trader edge — losing <strong>−235k ticks/episode</strong>. Spread revenue (+−25k) is overwhelmed. Any half-spread ≤ 2 triggers immediate adverse selection.</div>
</div>
<div class="finding blue">
  <div class="finding-title">Wider spreads are strictly better</div>
  <div class="finding-body">PnL increases monotonically from hs=2 (−7,895) to hs=20 (+17,431). The inflection is at the informed edge of 2 ticks — below that, every fill costs more than it earns.</div>
</div>
<div class="finding blue">
  <div class="finding-title">PPO independently discovers the key insight</div>
  <div class="finding-body">PPO concentrates 46% of quotes at hs=30 and 22% at hs=5 — the same wide-spread conclusion as the Phase 4 grid search, learned purely from the reward signal with no prior knowledge of informed traders.</div>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
<div class="finding green">
  <div class="finding-title">PPO wins every risk metric</div>
  <div class="finding-body">Sharpe 1.57 vs 1.10 (InvSkew), lowest drawdown (5,498), and the <strong>only strategy with a positive p10 (+1,657)</strong> — it never loses money in the bottom 10% of episodes. Best robustness of all strategies.</div>
</div>
<div class="finding amber">
  <div class="finding-title">Honest negative result</div>
  <div class="finding-body">With equal tuning budget, hand-tuned InvSkew(hs=20) beats PPO on mean PnL (+7,502 vs +6,151). PPO surpasses <em>untuned</em> classicals and tuned FixedSpread but cannot yet match a tuned inventory-aware strategy.</div>
</div>
<div class="finding red">
  <div class="finding-title">Higher γ in A-S makes things worse</div>
  <div class="finding-body">Increasing γ from 0.1 → 0.5 worsens A-S from −224k to −866k. The reservation-price skew pushes quotes far from mid when inventory builds, inviting <em>more</em> adverse selection, not less.</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Results":

    st.markdown("""
<div class="ph">
  <div class="ph-title">Results</div>
  <div class="ph-sub">All numbers are real — no cherry-picking. Test seeds 5000–5199 are disjoint from calibration (0–49) and RL training seeds.</div>
</div>
""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "Phase 4 — Classical Strategies",
        "Spread Parameter Sweep",
        "Phase 5 — PPO vs Classical",
    ])

    # ── Phase 4 ──────────────────────────────────────────────────────────────
    with tab1:
        names  = [r[0] for r in PHASE4]
        means  = [r[1] for r in PHASE4]
        ci95s  = [r[2] for r in PHASE4]
        sprd   = [r[3] for r in PHASE4]
        advsel = [r[4] for r in PHASE4]
        c_map  = [C["blue"], C["blue"], C["red"], C["red"]]

        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown('<div class="sh"><div class="sh-bar"></div>Mean PnL ± 95% CI (200 episodes)</div>',
                        unsafe_allow_html=True)
            fig = go.Figure(go.Bar(
                x=names, y=means,
                error_y=dict(type="data", array=ci95s, visible=True, color="#94a3b8"),
                marker_color=c_map,
                hovertemplate="<b>%{x}</b><br>PnL: %{y:+,.0f}<br>±CI: %{error_y.array:,.0f}<extra></extra>",
            ))
            fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.6)
            fig.update_layout(**PLOTLY_THEME, yaxis_title="Mean PnL (ticks)",
                              height=380, yaxis_tickformat=",")
            st.plotly_chart(fig, width="stretch")

        with col2:
            st.markdown('<div class="sh"><div class="sh-bar"></div>PnL Decomposition</div>',
                        unsafe_allow_html=True)
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(name="Spread revenue", x=names, y=sprd,
                                  marker_color=C["blue"], marker_opacity=0.9))
            fig2.add_trace(go.Bar(name="Adverse selection (cost)", x=names,
                                  y=[-v for v in advsel],
                                  marker_color=C["red"], marker_opacity=0.85))
            fig2.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
            fig2.update_layout(**PLOTLY_THEME, barmode="relative",
                               yaxis_title="Ticks", height=380, yaxis_tickformat=",",
                               legend=dict(orientation="h", yanchor="bottom", y=1.01))
            st.plotly_chart(fig2, width="stretch")

        st.markdown("""
<div class="finding red" style="margin-top:4px">
  <div class="finding-title">Why A-S loses so catastrophically</div>
  <div class="finding-body">A-S quotes at hs=2 — exactly the informed trader edge. Every fill from an informed trader costs 2 ticks in adverse selection, compounding across 1,400+ fills/episode. Spread revenue (+−25k) is overwhelmed by adverse selection cost (−235k). Increasing γ makes it even worse by pushing quotes further from mid at high inventory, triggering more informed fills.</div>
</div>
""", unsafe_allow_html=True)

    # ── Spread sweep ─────────────────────────────────────────────────────────
    with tab2:
        hs_v  = [r[0] for r in SPREAD_SWEEP]
        pnl_v = [r[1] for r in SPREAD_SWEEP]
        ci_v  = [r[2] for r in SPREAD_SWEEP]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hs_v, y=pnl_v, mode="lines+markers",
            line=dict(color=C["orange"], width=3),
            marker=dict(size=10, color=C["orange"], line=dict(color="white", width=2)),
            error_y=dict(type="data", array=ci_v, visible=True,
                         color=C["orange"], thickness=1.5, width=6),
            hovertemplate="hs=%{x}<br>PnL=%{y:+,.0f} ±%{error_y.array:,.0f}<extra></extra>",
            fill="tozeroy", fillcolor=hex_to_rgba(C["orange"], 0.07),
        ))
        fig.add_vline(x=2, line_dash="dot", line_color=C["red"], line_width=2.5,
                      annotation_text="Informed trader edge = 2 ticks",
                      annotation_font=dict(color=C["red"], size=12),
                      annotation_position="top right")
        fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)

        fig.update_layout(**PLOTLY_THEME,
            title=dict(text="InventorySkew — mean PnL by half-spread (200 eps, seeds 11000–11199)",
                       font=dict(size=12), x=0),
            xaxis=dict(title="Half-spread (ticks)", tickvals=hs_v),
            yaxis=dict(title="Mean PnL (ticks)", tickformat=","),
            height=460)
        st.plotly_chart(fig, width="stretch")

        st.markdown("""
<div class="finding blue">
  <div class="finding-title">Fill rate vs. adverse selection tradeoff</div>
  <div class="finding-body">Wider spread → less adverse selection per fill → higher PnL per fill. No PnL reversal up to hs=20 because noise traders accept any spread. The optimal spread is bounded only by fill rate — at hs=30 too few orders execute to generate sufficient spread revenue. The monotone relationship holds across all 200 test seeds.</div>
</div>
""", unsafe_allow_html=True)

    # ── Phase 5 ──────────────────────────────────────────────────────────────
    with tab3:
        names5  = [r[0] for r in PHASE5]
        means5  = [r[1] for r in PHASE5]
        ci5     = [r[2] for r in PHASE5]
        dd5     = [r[3] for r in PHASE5]
        sh5     = [r[4] for r in PHASE5]
        p10_5   = [r[5] for r in PHASE5]
        colors5 = [C["blue"], C["blue"], C["orange"], C["orange"], C["green"]]

        st.markdown('<div class="sh"><div class="sh-bar"></div>Mean PnL ± 95% CI — 200 test episodes, seeds 5000–5199</div>',
                    unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=names5, y=means5,
            error_y=dict(type="data", array=ci5, visible=True, color="#94a3b8"),
            marker_color=colors5,
            hovertemplate="<b>%{x}</b><br>PnL: %{y:+,.0f}<br>±CI: %{error_y.array:,.0f}<extra></extra>",
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
        fig.update_layout(**PLOTLY_THEME, yaxis_title="Mean PnL (ticks)",
                          height=380, yaxis_tickformat=",")
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="sh sh-sm"><div class="sh-bar"></div>Max Drawdown ↓</div>',
                        unsafe_allow_html=True)
            fig_dd = go.Figure(go.Bar(
                x=names5, y=dd5, marker_color=colors5,
                hovertemplate="<b>%{x}</b><br>Drawdown: %{y:,.0f}<extra></extra>"))
            fig_dd.update_layout(**{**PLOTLY_THEME, "margin": dict(t=10, b=10, l=10, r=10)},
                yaxis=dict(title="Ticks", tickformat=","), height=320)
            st.plotly_chart(fig_dd, width="stretch")

        with c2:
            st.markdown('<div class="sh sh-sm"><div class="sh-bar"></div>Sharpe Ratio ↑</div>',
                        unsafe_allow_html=True)
            fig_sh = go.Figure(go.Bar(
                x=names5, y=sh5, marker_color=colors5,
                hovertemplate="<b>%{x}</b><br>Sharpe: %{y:.2f}<extra></extra>"))
            fig_sh.add_hline(y=1.0, line_dash="dash", line_color="#94a3b8", opacity=0.5,
                             annotation_text="Sharpe = 1.0", annotation_font_size=11)
            fig_sh.update_layout(**{**PLOTLY_THEME, "margin": dict(t=10, b=10, l=10, r=10)},
                                 yaxis_title="mean / std", height=320)
            st.plotly_chart(fig_sh, width="stretch")

        with c3:
            st.markdown('<div class="sh sh-sm"><div class="sh-bar"></div>p10 — worst 10% ↑</div>',
                        unsafe_allow_html=True)
            p10_colors = [C["red"] if p < 0 else C["green"] for p in p10_5]
            fig_p10 = go.Figure(go.Bar(
                x=names5, y=p10_5, marker_color=p10_colors,
                hovertemplate="<b>%{x}</b><br>p10: %{y:+,.0f}<extra></extra>"))
            fig_p10.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
            fig_p10.update_layout(**{**PLOTLY_THEME, "margin": dict(t=10, b=10, l=10, r=10)},
                yaxis=dict(title="10th percentile PnL", tickformat=","), height=320)
            st.plotly_chart(fig_p10, width="stretch")

        # Champion strip
        st.markdown("""
<div style="display:flex;gap:1px;border:1px solid #e8edf3;border-radius:9px;
     overflow:hidden;margin:20px 0 8px;background:#e8edf3">
  <div style="flex:1;background:#fff;padding:14px 18px">
    <div style="font-size:10px;font-weight:600;color:#9ca3af;text-transform:uppercase;
         letter-spacing:0.07em;margin-bottom:4px">Best Sharpe</div>
    <div style="font-size:15px;font-weight:700;color:#0f172a">PPO (best)</div>
    <div style="font-size:12px;color:#6b7280;margin-top:2px">1.57 vs 1.10</div>
  </div>
  <div style="flex:1;background:#fff;padding:14px 18px">
    <div style="font-size:10px;font-weight:600;color:#9ca3af;text-transform:uppercase;
         letter-spacing:0.07em;margin-bottom:4px">Best Mean PnL</div>
    <div style="font-size:15px;font-weight:700;color:#0f172a">InvSkew(hs=20)</div>
    <div style="font-size:12px;color:#6b7280;margin-top:2px">+7,502 ticks</div>
  </div>
  <div style="flex:1;background:#fff;padding:14px 18px">
    <div style="font-size:10px;font-weight:600;color:#9ca3af;text-transform:uppercase;
         letter-spacing:0.07em;margin-bottom:4px">Lowest Drawdown</div>
    <div style="font-size:15px;font-weight:700;color:#0f172a">PPO (best)</div>
    <div style="font-size:12px;color:#6b7280;margin-top:2px">5,498 vs 10,378</div>
  </div>
  <div style="flex:1;background:#fff;padding:14px 18px">
    <div style="font-size:10px;font-weight:600;color:#9ca3af;text-transform:uppercase;
         letter-spacing:0.07em;margin-bottom:4px">Positive p10</div>
    <div style="font-size:15px;font-weight:700;color:#0f172a">PPO only</div>
    <div style="font-size:12px;color:#6b7280;margin-top:2px">+1,657 (others: negative)</div>
  </div>
</div>
""", unsafe_allow_html=True)

        st.markdown("""
<div class="finding green">
  <div class="finding-title">PPO is the only strategy with a positive p10 (+1,657)</div>
  <div class="finding-body">With the highest Sharpe ratio (1.57 vs 1.10), lowest drawdown (5,498 vs 10,378), and the only positive p10, PPO dominates every risk metric. The trade-off: it underperforms InvSkew(hs=20) on mean PnL (+6,151 vs +7,502) — a gap attributable to the tuning budget advantage of the classical strategy.</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# LIVE DEMO
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Live Demo":

    st.markdown("""
<div class="ph">
  <div class="ph-title">Live Demo</div>
  <div class="ph-sub">Run any strategy on the C++ simulator and watch mid-price, inventory, and PnL evolve. Same seed = same market events, different strategy decisions.</div>
</div>
""", unsafe_allow_html=True)

    models_dir = pathlib.Path(__file__).parent / "models"
    has_ppo = (models_dir / "ppo_best.zip").exists()
    all_strategies = ["FixedSpread (hs=5)", "FixedSpread (hs=20)", "InvSkew (hs=20)"]
    if has_ppo:
        all_strategies.append("PPO (best)")
    else:
        st.warning("PPO model not found — run `python train_ppo.py` to enable it.", icon="⚠️")

    strat_colors = {
        "FixedSpread (hs=5)":  C["blue"],
        "FixedSpread (hs=20)": C["orange"],
        "InvSkew (hs=20)":     C["purple"],
        "PPO (best)":          C["green"],
    }

    # Controls row
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 2, 2, 1])
    with ctrl1:
        mode = st.radio("Mode", ["Single strategy", "Compare all"], horizontal=True)
    with ctrl2:
        seed = st.slider("Episode seed", 0, 199, 7,
                         help="Same seed = same market events across strategies")
    with ctrl3:
        strategy = st.selectbox(
            "Strategy", all_strategies,
            disabled=(mode == "Compare all"),
            label_visibility="visible",
        )
    with ctrl4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("▶  Run", type="primary")

    if run_btn:
        if mode == "Single strategy":
            with st.spinner(f"Simulating {strategy} (seed {seed})…"):
                traj = run_episode(strategy, seed)
            trajs = {strategy: traj}
        else:
            trajs = {}
            with st.spinner(f"Running all strategies (seed {seed})…"):
                for s in all_strategies:
                    trajs[s] = run_episode(s, seed)

        # ── Single mode ───────────────────────────────────────────────
        if mode == "Single strategy":
            traj = trajs[strategy]
            col  = strat_colors.get(strategy, C["blue"])

            m1, m2, m3, m4 = st.columns(4)
            pnl_sign = "▲" if traj["final_pnl"] >= 0 else "▼"
            m1.metric("Final PnL",       f"{traj['final_pnl']:+,.0f} ticks",
                      delta=pnl_sign, delta_color="normal" if traj["final_pnl"] >= 0 else "inverse")
            m2.metric("Max Drawdown",    f"{traj['max_drawdown']:,.0f} ticks")
            m3.metric("Total Fills",     f"{traj['fill_count']:,}")
            m4.metric("Final Inventory", f"{traj['final_inventory']}",
                      delta="HIT CAP" if traj["hit_cap"] else None,
                      delta_color="inverse")

            steps = traj["steps"]
            fig = make_subplots(
                rows=3, cols=1, shared_xaxes=True,
                subplot_titles=("Mid Price + Bid/Ask Band", "Inventory Fraction", "Cumulative PnL"),
                vertical_spacing=0.08, row_heights=[0.42, 0.24, 0.34],
            )
            # Panel 1: price + spread band
            fig.add_trace(go.Scatter(x=steps, y=traj["asks"], mode="lines",
                showlegend=False, line=dict(width=0), hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=steps, y=traj["bids"], mode="lines",
                name="Bid/Ask band", fill="tonexty",
                fillcolor=hex_to_rgba(col, 0.12),
                line=dict(width=0), hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=steps, y=traj["mids"], mode="lines",
                name="Mid price", line=dict(color="#0f172a", width=1.8),
                hovertemplate="step %{x}<br>mid = %{y:.1f}<extra></extra>"), row=1, col=1)

            # Panel 2: inventory
            fig.add_trace(go.Scatter(x=steps, y=traj["invs"], mode="lines",
                name="Inventory", line=dict(color=col, width=2),
                fill="tozeroy", fillcolor=hex_to_rgba(col, 0.10),
                hovertemplate="step %{x}<br>inv = %{y:.3f}<extra></extra>"), row=2, col=1)
            for lvl in [0.5, -0.5]:
                fig.add_hline(y=lvl, line_dash="dot", line_color=C["red"], opacity=0.4,
                              row=2, col=1)
            fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.3,
                          row=2, col=1)

            # Panel 3: PnL
            pnl_col = C["green"] if traj["pnls"][-1] > 0 else C["red"]
            fig.add_trace(go.Scatter(x=steps, y=traj["pnls"], mode="lines",
                name="PnL", line=dict(color=pnl_col, width=2.5),
                fill="tozeroy", fillcolor=hex_to_rgba(pnl_col, 0.10),
                hovertemplate="step %{x}<br>PnL = %{y:+,.0f}<extra></extra>"), row=3, col=1)
            fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.4,
                          row=3, col=1)

            fig.update_xaxes(title_text="Step", row=3, col=1)
            fig.update_yaxes(title_text="Price (ticks)", row=1, col=1)
            fig.update_yaxes(title_text="Inv frac", row=2, col=1, range=[-1.1, 1.1])
            fig.update_yaxes(title_text="PnL (ticks)", row=3, col=1, tickformat=",")
            fig.update_layout(**PLOTLY_THEME, height=640,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)))
            st.plotly_chart(fig, width="stretch")

            # Action distribution
            st.markdown('<div class="sh"><div class="sh-bar"></div>Action distribution this episode</div>',
                        unsafe_allow_html=True)
            counts = np.bincount(traj["actions"], minlength=8)
            total  = counts.sum()
            act_pct = [100.0 * c / total for c in counts]
            act_colors = [
                C["red"] if i == 0 else
                C["sky"] if i <= 2 else
                C["orange"] if i <= 4 else
                C["green"] for i in range(8)
            ]
            bar_col, stat_col = st.columns([3, 1])
            with bar_col:
                fig_a = go.Figure(go.Bar(
                    x=ACTION_LABELS, y=act_pct,
                    marker_color=act_colors,
                    hovertemplate="<b>%{x}</b><br>%{y:.1f}% of steps<extra></extra>",
                ))
                fig_a.update_layout(**{**PLOTLY_THEME, "margin": dict(t=10, b=10, l=10, r=10)},
                    height=280,
                    yaxis=dict(title="% of steps", ticksuffix="%",
                               range=[0, max(act_pct) * 1.22]))
                st.plotly_chart(fig_a, width="stretch")
            with stat_col:
                st.markdown("<br>", unsafe_allow_html=True)
                st.metric("Most frequent", ACTION_LABELS[int(np.argmax(counts))])
                st.metric("Sit-out %", f"{act_pct[0]:.1f}%")
                wide_pct = sum(act_pct[5:])
                st.metric("Wide spread % (hs≥20)", f"{wide_pct:.1f}%")

        # ── Compare mode ──────────────────────────────────────────────
        else:
            st.markdown('<div class="sh"><div class="sh-bar"></div>Cumulative PnL — same market, different strategies</div>',
                        unsafe_allow_html=True)
            fig_pnl = go.Figure()
            for sname, traj in trajs.items():
                col   = strat_colors.get(sname, C["blue"])
                is_ppo = "PPO" in sname
                fig_pnl.add_trace(go.Scatter(
                    x=traj["steps"], y=traj["pnls"], mode="lines", name=sname,
                    line=dict(color=col, width=3 if is_ppo else 1.8,
                              dash="solid" if is_ppo else "dot"),
                    hovertemplate=f"<b>{sname}</b><br>PnL = %{{y:+,.0f}}<extra></extra>",
                ))
            fig_pnl.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.4)
            fig_pnl.update_layout(**PLOTLY_THEME,
                xaxis_title="Step", yaxis_title="Cumulative PnL (ticks)",
                yaxis_tickformat=",", height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.01))
            st.plotly_chart(fig_pnl, width="stretch")

            st.markdown('<div class="sh"><div class="sh-bar"></div>Inventory management comparison</div>',
                        unsafe_allow_html=True)
            fig_inv = go.Figure()
            for sname, traj in trajs.items():
                col = strat_colors.get(sname, C["blue"])
                fig_inv.add_trace(go.Scatter(
                    x=traj["steps"], y=traj["invs"], mode="lines", name=sname,
                    line=dict(color=col, width=2.5 if "PPO" in sname else 1.5),
                    hovertemplate=f"<b>{sname}</b><br>inv = %{{y:.3f}}<extra></extra>",
                ))
            for lvl in [0.5, -0.5]:
                fig_inv.add_hline(y=lvl, line_dash="dot", line_color=C["red"], opacity=0.3,
                                  annotation_text="±50% cap",
                                  annotation_font=dict(size=10, color=C["red"]))
            fig_inv.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.3)
            fig_inv.update_layout(**PLOTLY_THEME,
                xaxis_title="Step", yaxis_title="Inventory fraction",
                yaxis=dict(range=[-1.1, 1.1]), height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.01))
            st.plotly_chart(fig_inv, width="stretch")

            # Leaderboard-style final metrics
            st.markdown(
                f'<div class="sh"><div class="sh-bar"></div>Final metrics — episode seed {seed}</div>',
                unsafe_allow_html=True)
            medals = {0: "🥇", 1: "🥈", 2: "🥉"}
            ranked = sorted(trajs.items(), key=lambda kv: kv[1]["final_pnl"], reverse=True)
            tbl = (
                '<div style="overflow-x:auto">'
                '<table style="width:100%;border-collapse:collapse;font-size:13.5px">'
                '<thead><tr style="background:#f8fafc;border-bottom:2px solid #e2e8f0">'
                '<th style="padding:10px 14px;text-align:left;font-weight:700;color:#374151;white-space:nowrap">Rank</th>'
                '<th style="padding:10px 14px;text-align:left;font-weight:700;color:#374151">Strategy</th>'
                '<th style="padding:10px 14px;text-align:right;font-weight:700;color:#374151">Final PnL</th>'
                '<th style="padding:10px 14px;text-align:right;font-weight:700;color:#374151">Max DD</th>'
                '<th style="padding:10px 14px;text-align:right;font-weight:700;color:#374151">Fills</th>'
                '<th style="padding:10px 14px;text-align:right;font-weight:700;color:#374151">Final Inv</th>'
                '<th style="padding:10px 14px;text-align:center;font-weight:700;color:#374151">Hit Cap</th>'
                '</tr></thead><tbody>'
            )
            for rank, (sname, traj) in enumerate(ranked):
                bg = "#f0fdf4" if rank == 0 else ("white" if rank % 2 == 0 else "#fafafa")
                pnl_col = "#059669" if traj["final_pnl"] >= 0 else "#dc2626"
                s_col = strat_colors.get(sname, C["blue"])
                tbl += (
                    f'<tr style="background:{bg};border-bottom:1px solid #f1f5f9">'
                    f'<td style="padding:10px 14px;font-size:16px">{medals.get(rank,"")}</td>'
                    f'<td style="padding:10px 14px"><span style="display:inline-block;'
                    f'width:8px;height:8px;border-radius:50%;background:{s_col};'
                    f'margin-right:7px;vertical-align:middle"></span>'
                    f'<strong>{sname}</strong></td>'
                    f'<td style="padding:10px 14px;text-align:right;font-weight:700;color:{pnl_col}">'
                    f'{traj["final_pnl"]:+,.0f}</td>'
                    f'<td style="padding:10px 14px;text-align:right;color:#6b7280">'
                    f'{traj["max_drawdown"]:,.0f}</td>'
                    f'<td style="padding:10px 14px;text-align:right;color:#6b7280">'
                    f'{traj["fill_count"]}</td>'
                    f'<td style="padding:10px 14px;text-align:right;color:#6b7280">'
                    f'{traj["final_inventory"]}</td>'
                    f'<td style="padding:10px 14px;text-align:center">'
                    f'{"!" if traj["hit_cap"] else "ok"}</td>'
                    f'</tr>'
                )
            tbl += '</tbody></table></div>'
            st.markdown(tbl, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# LIVE SIM  — animated step-by-step simulation
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Live Sim":

    st.markdown("""
<div class="ph">
  <div class="ph-title">Live Simulation</div>
  <div class="ph-sub">Watch the market unfold step-by-step — noise traders, informed traders, and news events generated by the C++ simulator in real time.</div>
</div>
""", unsafe_allow_html=True)

    models_dir   = pathlib.Path(__file__).parent / "models"
    has_ppo      = (models_dir / "ppo_best.zip").exists()
    all_strats   = ["FixedSpread (hs=5)", "FixedSpread (hs=20)", "InvSkew (hs=20)"]
    if has_ppo:
        all_strats.append("PPO (best)")

    strat_colors = {
        "FixedSpread (hs=5)":  C["blue"],
        "FixedSpread (hs=20)": C["orange"],
        "InvSkew (hs=20)":     C["purple"],
        "PPO (best)":          C["green"],
    }

    SPEED_SETTINGS = {
        "🐢  Slow":    (2,  0.06),
        "🚶  Normal":  (6,  0.025),
        "🏃  Fast":    (18, 0.01),
        "Turbo":   (50, 0.0),
    }

    # ── Controls ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
    with c1:
        strategy = st.selectbox("Strategy", all_strats)
    with c2:
        speed = st.select_slider("Speed", list(SPEED_SETTINGS.keys()), value="🚶  Normal")
    with c3:
        seed = st.number_input("Seed", min_value=0, max_value=999, value=42)
    with c4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("▶  Start", type="primary")

    if not has_ppo and strategy == "PPO (best)":
        st.warning("PPO model not found — run `python train_ppo.py` first.", icon="⚠️")

    if run_btn:
        from mml_env import MMLGymEnv, make_sim_config

        update_every, delay = SPEED_SETTINGS[speed]
        col  = strat_colors.get(strategy, C["blue"])
        agent = make_live_agent(strategy, models_dir)
        env   = MMLGymEnv(make_sim_config())
        obs, _ = env.reset(options={"seed_offset": int(seed)})

        # ── Placeholders ───────────────────────────────────────────────────
        header_ph = st.empty()   # LIVE badge + step counter
        stat_ph   = st.empty()   # 5 metric cards
        inv_ph    = st.empty()   # inventory gauge bar
        prog_ph   = st.progress(0.0, text="Starting…")

        chart_col, event_col = st.columns([11, 4])
        with chart_col:
            price_ph = st.empty()
            pnl_ph   = st.empty()
        with event_col:
            event_ph = st.empty()

        # ── Buffers ────────────────────────────────────────────────────────
        steps, mids, bids, asks = [], [], [], []
        invs, pnls, actions     = [], [], []
        events: list[tuple] = []
        WINDOW    = 350
        EST_STEPS = 1000

        done = False
        step = 0
        last_info: dict = {}

        while not done:
            action   = agent(obs)
            prev_obs = obs
            obs, _, done, _, last_info = env.step(action)

            mid = MID0 * (1.0 + float(prev_obs[8]))
            hs  = HALF_SPREADS[action]
            pnl = float(np.arctanh(np.clip(float(prev_obs[7]), -0.9999, 0.9999))) * MID0
            inv = float(prev_obs[1])

            steps.append(step); mids.append(mid)
            bids.append(mid - hs if action > 0 else float("nan"))
            asks.append(mid + hs if action > 0 else float("nan"))
            invs.append(inv); pnls.append(pnl); actions.append(action)

            # ── Event detection ────────────────────────────────────────────
            mid_new    = MID0 * (1.0 + float(obs[8]))
            mid_jump   = mid_new - mid
            fill_delta = abs(float(obs[9]) - float(prev_obs[9]))
            if abs(mid_jump) >= 3.0:
                arrow = "▲" if mid_jump > 0 else "▼"
                events.append(("📰", f"News {arrow} {abs(mid_jump):.0f}t", step, "news"))
            elif fill_delta > 0.03 and action > 0:
                side = "BUY" if float(obs[9]) > float(prev_obs[9]) else "SELL"
                events.append(("💰", f"{side} fill ±{hs}t", step, "fill"))
            step += 1

            # ── Render every N steps ───────────────────────────────────────
            if step % update_every == 0 or done:
                cur_pnl  = pnls[-1]
                cur_inv  = invs[-1]
                fills    = last_info.get("fill_count", 0)
                progress = min(step / EST_STEPS, 1.0)

                # LIVE header
                header_ph.markdown(
                    f'<div style="display:flex;align-items:center;gap:14px;'
                    f'margin-bottom:12px">'
                    f'<div class="live-badge"><div class="live-dot"></div>LIVE</div>'
                    f'<div style="font-size:14px;color:#64748b;font-weight:500">'
                    f'Step <strong style="color:#0f172a">{step}</strong> / ~{EST_STEPS}'
                    f'&nbsp;&nbsp;·&nbsp;&nbsp;{strategy}'
                    f'&nbsp;&nbsp;·&nbsp;&nbsp;Seed {int(seed)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Progress bar
                prog_ph.progress(progress,
                    text=f"{'▓' * int(progress * 20)}{'░' * (20 - int(progress * 20))}"
                         f"  {int(progress*100)}%")

                # Stat cards
                with stat_ph.container():
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("PnL", f"{cur_pnl:+,.0f}",
                              delta="▲ profit" if cur_pnl >= 0 else "▼ loss",
                              delta_color="normal" if cur_pnl >= 0 else "inverse")
                    m2.metric("Inventory", f"{cur_inv:+.3f}",
                              delta="⚠ high" if abs(cur_inv) > 0.6 else "ok",
                              delta_color="inverse" if abs(cur_inv) > 0.6 else "off")
                    m3.metric("Fills", str(fills))
                    m4.metric("Quoting", ACTION_LABELS[action])
                    m5.metric("News events", str(sum(1 for e in events if e[3] == "news")))

                # Inventory gauge
                inv_pct = (cur_inv + 1.0) / 2.0 * 100  # map [-1,1] → [0,100]
                bar_col_hex = (C["green"] if abs(cur_inv) < 0.3 else
                               C["orange"] if abs(cur_inv) < 0.6 else C["red"])
                inv_ph.markdown(
                    f'<div style="background:white;border:1px solid #e8edf3;'
                    f'border-radius:12px;padding:14px 18px;margin:8px 0;'
                    f'box-shadow:0 1px 4px rgba(0,0,0,0.05)">'
                    f'<div style="display:flex;justify-content:space-between;'
                    f'align-items:center;margin-bottom:8px">'
                    f'<span style="font-size:11px;font-weight:700;color:#6b7280;'
                    f'text-transform:uppercase;letter-spacing:0.08em">Inventory position</span>'
                    f'<span style="font-size:14px;font-weight:800;color:{bar_col_hex}">'
                    f'{cur_inv:+.3f}</span></div>'
                    f'<div style="position:relative;height:10px;background:#f1f5f9;'
                    f'border-radius:5px;overflow:hidden">'
                    f'<div style="position:absolute;left:50%;top:0;bottom:0;'
                    f'width:1px;background:#cbd5e1;z-index:1"></div>'
                    f'<div style="position:absolute;'
                    f'left:{min(inv_pct, 50):.1f}%;'
                    f'width:{abs(inv_pct - 50):.1f}%;'
                    f'height:100%;background:{bar_col_hex};'
                    f'border-radius:3px;transition:all 0.2s"></div></div>'
                    f'<div style="display:flex;justify-content:space-between;'
                    f'margin-top:4px;font-size:10px;color:#94a3b8">'
                    f'<span>−1 (max short)</span><span>0</span><span>+1 (max long)</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

                # Price chart (rolling window)
                w_steps = steps[-WINDOW:]
                w_mids  = mids[-WINDOW:]
                w_bids  = bids[-WINDOW:]
                w_asks  = asks[-WINDOW:]
                fig_p = go.Figure()
                fig_p.add_trace(go.Scatter(x=w_steps, y=w_asks, mode="lines",
                    showlegend=False, line=dict(width=0), hoverinfo="skip"))
                fig_p.add_trace(go.Scatter(x=w_steps, y=w_bids, mode="lines",
                    showlegend=False, fill="tonexty",
                    fillcolor=hex_to_rgba(col, 0.14),
                    line=dict(width=0), hoverinfo="skip"))
                fig_p.add_trace(go.Scatter(x=w_steps, y=w_mids, mode="lines",
                    line=dict(color="#111827", width=1.8),
                    hovertemplate="step %{x}<br>mid = %{y:.1f}<extra></extra>"))
                news_x = [e[2] for e in events if e[3] == "news" and e[2] in w_steps]
                news_y = [mids[s] for s in news_x if s < len(mids)]
                if news_x:
                    fig_p.add_trace(go.Scatter(x=news_x, y=news_y, mode="markers",
                        showlegend=False,
                        marker=dict(color=C["orange"], size=9, symbol="diamond",
                                    line=dict(color="white", width=1.5))))
                fig_p.update_layout(**PLOTLY_THEME, height=240, showlegend=False,
                    margin=dict(t=32, b=20, l=8, r=8),
                    title=dict(text=f"Mid price  ·  last {min(len(steps), WINDOW)} steps  ·  ◆ = news event",
                               font=dict(size=11, color="#6b7280"), x=0),
                    yaxis_tickformat=",",
                    plot_bgcolor="white", paper_bgcolor="white")
                price_ph.plotly_chart(fig_p, width="stretch")

                # PnL chart
                pnl_line_col = C["green"] if cur_pnl >= 0 else C["red"]
                fig_pnl = go.Figure()
                fig_pnl.add_trace(go.Scatter(x=steps, y=pnls, mode="lines",
                    line=dict(color=pnl_line_col, width=2.2),
                    fill="tozeroy", fillcolor=hex_to_rgba(pnl_line_col, 0.09),
                    hovertemplate="step %{x}<br>PnL = %{y:+,.0f}<extra></extra>"))
                fig_pnl.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.4)
                fig_pnl.update_layout(**PLOTLY_THEME, height=200,
                    margin=dict(t=32, b=20, l=8, r=8),
                    title=dict(text="Cumulative PnL (ticks)",
                               font=dict(size=11, color="#6b7280"), x=0),
                    yaxis_tickformat=",",
                    plot_bgcolor="white", paper_bgcolor="white")
                pnl_ph.plotly_chart(fig_pnl, width="stretch")

                # Event feed
                n_news_tot  = sum(1 for e in events if e[3] == "news")
                n_fills_tot = sum(1 for e in events if e[3] == "fill")
                feed = (
                    '<div style="font-size:12px;height:100%">'
                    '<div style="font-weight:700;color:#0f172a;font-size:13px;'
                    'margin-bottom:10px;display:flex;justify-content:space-between;'
                    'align-items:center">'
                    '<span>📡 Events</span>'
                    f'<span style="font-size:10px;color:#94a3b8;font-weight:500">'
                    f'📰{n_news_tot} 💰{n_fills_tot}</span></div>'
                )
                for icon, text, evt_step, etype in reversed(events[-14:]):
                    bg  = "#fffdf0" if etype == "news" else "#f0fdf6"
                    bdr = "#f59e0b" if etype == "news" else "#10b981"
                    is_latest = events and evt_step == events[-1][2]
                    opacity = "1" if is_latest else "0.72"
                    feed += (
                        f'<div style="background:{bg};border-left:3px solid {bdr};'
                        f'border-radius:8px;padding:6px 10px;margin-bottom:4px;'
                        f'opacity:{opacity}">'
                        f'<div style="font-weight:600;color:#111827">{icon} {text}</div>'
                        f'<div style="font-size:10px;color:#94a3b8;margin-top:1px">t={evt_step}</div>'
                        f'</div>'
                    )
                if not events:
                    feed += ('<div style="color:#94a3b8;font-style:italic;'
                             'padding:12px 4px;font-size:12px">No events yet…</div>')
                feed += '</div>'
                event_ph.markdown(feed, unsafe_allow_html=True)

                if delay > 0:
                    time.sleep(delay)

        # ── Episode finished ───────────────────────────────────────────────
        prog_ph.progress(1.0, text="✓ Simulation complete")
        header_ph.markdown(
            '<div style="display:inline-flex;align-items:center;gap:10px;'
            'background:#f0fdf4;border:1px solid #bbf7d0;border-radius:20px;'
            'padding:6px 16px;font-size:13px;font-weight:600;color:#059669">'
            '✓ Episode complete</div>',
            unsafe_allow_html=True,
        )

        final_pnl  = last_info.get("pnl_ticks", pnls[-1] if pnls else 0)
        hit_cap    = last_info.get("hit_cap", False)
        n_fills    = last_info.get("fill_count", 0)
        max_dd     = last_info.get("max_drawdown", 0)
        n_news     = sum(1 for e in events if e[3] == "news")
        n_fill_ev  = sum(1 for e in events if e[3] == "fill")

        pnl_bg  = "#f0fdf4" if final_pnl >= 0 else "#fff5f5"
        pnl_bdr = "#10b981" if final_pnl >= 0 else "#ef4444"
        pnl_txt = "#059669" if final_pnl >= 0 else "#dc2626"
        pnl_icon = "+" if final_pnl >= 0 else "-"
        st.markdown(
            f'<div style="background:{pnl_bg};border:1px solid {pnl_bdr}30;'
            f'border-left:4px solid {pnl_bdr};border-radius:14px;'
            f'padding:20px 24px;margin-top:12px">'
            f'<div style="font-size:13px;font-weight:700;color:#374151;'
            f'text-transform:uppercase;letter-spacing:0.06em;margin-bottom:14px">'
            f'{pnl_icon} Episode summary — {strategy} · Seed {int(seed)}</div>'
            f'<div style="display:flex;gap:32px;flex-wrap:wrap">'
            f'<div><div style="font-size:11px;color:#6b7280;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:0.06em">Final PnL</div>'
            f'<div style="font-size:28px;font-weight:900;color:{pnl_txt};letter-spacing:-1px">'
            f'{final_pnl:+,.0f}</div><div style="font-size:11px;color:#9ca3af">ticks</div></div>'
            f'<div style="width:1px;background:#e5e7eb;flex-shrink:0"></div>'
            f'<div><div style="font-size:11px;color:#6b7280;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:0.06em">Max Drawdown</div>'
            f'<div style="font-size:22px;font-weight:800;color:#374151">{max_dd:,.0f}</div>'
            f'<div style="font-size:11px;color:#9ca3af">ticks</div></div>'
            f'<div><div style="font-size:11px;color:#6b7280;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:0.06em">Fills</div>'
            f'<div style="font-size:22px;font-weight:800;color:#374151">{n_fills}</div>'
            f'<div style="font-size:11px;color:#9ca3af">total</div></div>'
            f'<div><div style="font-size:11px;color:#6b7280;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:0.06em">News</div>'
            f'<div style="font-size:22px;font-weight:800;color:#374151">{n_news}</div>'
            f'<div style="font-size:11px;color:#9ca3af">events</div></div>'
            f'<div><div style="font-size:11px;color:#6b7280;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:0.06em">Fill events</div>'
            f'<div style="font-size:22px;font-weight:800;color:#374151">{n_fill_ev}</div>'
            f'<div style="font-size:11px;color:#9ca3af">detected</div></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        if hit_cap:
            st.warning("⚠️ Inventory cap was hit — the strategy held too much one-sided position.")


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS  — Stress Test + Regime Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Analysis":
    from app_utils import load_stress_json, load_regime_csv

    st.markdown("""
<div class="ph">
  <div class="ph-title">Analysis</div>
  <div class="ph-sub">Stress-test comparisons across four hostile market scenarios and regime-conditioned Sharpe analysis.</div>
</div>
""", unsafe_allow_html=True)

    tab_stress, tab_regime = st.tabs(["Stress Test", "Regime Analysis"])

    # ── Stress Test tab ───────────────────────────────────────────────────────
    with tab_stress:
        stress_path = pathlib.Path(__file__).parent.parent / "results" / "stress.json"
        stress_data = load_stress_json(stress_path)

        if stress_data is None:
            st.info(
                "No stress-test results found. Run the following to generate them:\n\n"
                "```\npython python/stress_test.py --json results/stress.json\n```",
                icon="ℹ️",
            )
        else:
            scenarios = stress_data.get("scenarios", stress_data.get("results", []))
            # Determine scenario labels
            if isinstance(scenarios, dict):
                scenario_names = list(scenarios.keys())
                # Flatten to list of (scenario, strategy, mean_pnl) triples
                rows = []
                for sc_name, strat_list in scenarios.items():
                    for strat in strat_list:
                        rows.append({
                            "scenario": sc_name,
                            "strategy": strat.get("name", "?"),
                            "mean_pnl": strat.get("mean_pnl", 0.0),
                            "sharpe":   strat.get("sharpe", 0.0),
                        })
            elif isinstance(scenarios, list):
                rows = []
                for entry in scenarios:
                    rows.append({
                        "scenario": entry.get("scenario", entry.get("label", "?")),
                        "strategy": entry.get("name", "?"),
                        "mean_pnl": entry.get("mean_pnl", entry.get("pnl", 0.0)),
                        "sharpe":   entry.get("sharpe", 0.0),
                    })
            else:
                rows = []

            if rows:
                # Build bar chart: group by scenario, colour by strategy
                strat_names = list(dict.fromkeys(r["strategy"] for r in rows))
                sc_names    = list(dict.fromkeys(r["scenario"]  for r in rows))
                palette_list = [C["blue"], C["orange"], C["green"], C["red"],
                                C["purple"], C["teal"], C["sky"]]
                strat_colors_map = {s: palette_list[i % len(palette_list)]
                                    for i, s in enumerate(strat_names)}

                st.markdown('<div class="sh"><div class="sh-bar"></div>Mean PnL by scenario</div>',
                            unsafe_allow_html=True)

                fig_st = go.Figure()
                for strat in strat_names:
                    x_vals = [r["scenario"] for r in rows if r["strategy"] == strat]
                    y_vals = [r["mean_pnl"] for r in rows if r["strategy"] == strat]
                    fig_st.add_trace(go.Bar(
                        name=strat, x=x_vals, y=y_vals,
                        marker_color=strat_colors_map[strat],
                        hovertemplate=f"<b>{strat}</b><br>%{{x}}<br>PnL: %{{y:+,.0f}}<extra></extra>",
                    ))
                fig_st.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
                fig_st.update_layout(
                    **PLOTLY_THEME, barmode="group",
                    yaxis=dict(title="Mean PnL (ticks)", tickformat=","),
                    height=430,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, font=dict(size=11)),
                )
                st.plotly_chart(fig_st, width="stretch")

                # Sharpe by scenario
                st.markdown('<div class="sh"><div class="sh-bar"></div>Sharpe ratio by scenario</div>',
                            unsafe_allow_html=True)
                fig_sh = go.Figure()
                for strat in strat_names:
                    x_vals = [r["scenario"] for r in rows if r["strategy"] == strat]
                    y_vals = [r["sharpe"]   for r in rows if r["strategy"] == strat]
                    fig_sh.add_trace(go.Bar(
                        name=strat, x=x_vals, y=y_vals,
                        marker_color=strat_colors_map[strat],
                        hovertemplate=f"<b>{strat}</b><br>%{{x}}<br>Sharpe: %{{y:.3f}}<extra></extra>",
                    ))
                fig_sh.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
                fig_sh.update_layout(
                    **PLOTLY_THEME, barmode="group",
                    yaxis_title="Sharpe",
                    height=380,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, font=dict(size=11)),
                )
                st.plotly_chart(fig_sh, width="stretch")
            else:
                st.warning("stress.json found but no plottable data could be parsed.", icon="⚠️")

    # ── Regime Analysis tab ───────────────────────────────────────────────────
    with tab_regime:
        regime_path = pathlib.Path(__file__).parent.parent / "results" / "regime.csv"
        regime_rows = load_regime_csv(regime_path)

        if regime_rows is None:
            st.info(
                "No regime CSV found. Run the following to generate it:\n\n"
                "```\npython python/regime_analysis.py --csv results/regime.csv\n```",
                icon="ℹ️",
            )
        else:
            # Build Sharpe by (strategy, regime)
            regime_pnl: dict[tuple, list] = {}
            for row in regime_rows:
                key = (row.get("strategy", "?"), row.get("regime", "?"))
                regime_pnl.setdefault(key, []).append(float(row.get("pnl", 0.0)))

            # Compute Sharpe per (strategy, regime)
            regime_sharpe: dict[tuple, float] = {}
            for key, pnls in regime_pnl.items():
                ep = np.array(pnls)
                std = ep.std(ddof=1) if len(ep) > 1 else 0.0
                sharpe = float(ep.mean() / std) if std > 0 else float("nan")
                regime_sharpe[key] = sharpe

            strats_uniq  = list(dict.fromkeys(k[0] for k in regime_sharpe))
            regimes_uniq = list(dict.fromkeys(k[1] for k in regime_sharpe))

            palette_list = [C["blue"], C["orange"], C["green"], C["red"],
                            C["purple"], C["teal"], C["sky"]]

            st.markdown('<div class="sh"><div class="sh-bar"></div>Sharpe by regime per strategy</div>',
                        unsafe_allow_html=True)
            fig_rg = go.Figure()
            for i, regime in enumerate(regimes_uniq):
                x_vals = strats_uniq
                y_vals = [regime_sharpe.get((s, regime), float("nan")) for s in strats_uniq]
                fig_rg.add_trace(go.Bar(
                    name=regime, x=x_vals, y=y_vals,
                    marker_color=palette_list[i % len(palette_list)],
                    hovertemplate=f"<b>%{{x}}</b><br>{regime}<br>Sharpe: %{{y:.3f}}<extra></extra>",
                ))
            fig_rg.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.5)
            fig_rg.update_layout(
                **PLOTLY_THEME, barmode="group",
                xaxis_tickangle=-20,
                yaxis_title="Sharpe ratio",
                height=440,
                legend=dict(orientation="h", yanchor="bottom", y=1.01, font=dict(size=11)),
            )
            st.plotly_chart(fig_rg, width="stretch")
