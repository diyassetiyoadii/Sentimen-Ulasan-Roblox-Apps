import streamlit as st
import os, sys, pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from utils.preprocessing  import preprocess_step_by_step
from utils.database       import (init_db, save_prediction,
                                   get_prediction_history, get_best_evaluation,
                                   save_evaluation, get_all_evaluations)
from utils.modelling      import (load_model, predict_sentiment,
                                   train_and_save_models, load_eval_data,
                                   MODEL_PATH)
from utils.evaluation     import plot_confusion_matrix, plot_roc_curve, plot_probability_bar
from utils.static_results import (STATIC_RESULTS, MODEL_ORDER, get_best_model,
                                   get_best_static_roc, get_best_static_cm,
                                   BEST_MACRO_AUC, CLASSES)

st.set_page_config(
    page_title="Klasifikasi Sentimen Roblox",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

USERS = {"admin": "admin"}

def init_session():
    defaults = {
        "logged_in": False,
        "username": "",
        "theme": "dark",
        "page": "login",
        "login_error": "",
        "forgot_step": 1,
        "forgot_user": "",
        "forgot_success": False,
        "pred_result": None,
        "auto_trained": False,
        "db_ok": False,
        "db_msg": "",
        "db_initialized": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

def get_theme_vars(theme):
    if theme == "dark":
        return {
            "bg_main": "#060b18", "bg_card": "#101826", "bg_card2": "#0d1626",
            "border": "#192234", "border_hero": "rgba(99,102,241,.22)",
            "text_primary": "#e2e8f0", "text_secondary": "#94a3b8",
            "text_muted": "#4b5e7a", "text_label": "#475569",
            "text_dim": "#334155", "text_very_dim": "#1e293b",
            "hero_bg": "linear-gradient(160deg,#0c1330 0%,#07091a 60%,#090d1f 100%)",
            "scrollbar_track": "#0a0f1e", "scrollbar_thumb": "#1e2d45",
            "footer_border": "#0c1120",
            "badge_bg": "rgba(99,102,241,.11)", "badge_border": "rgba(99,102,241,.32)",
            "badge_color": "#a5b4fc",
            "input_focus_shadow": "0 0 0 3px rgba(99,102,241,.16)",
            "mcard_bg": "linear-gradient(165deg,#0f1928,#0a1020)",
            "btn_bg": "linear-gradient(135deg,#4338ca 0%,#6d28d9 50%,#5b5ef4 100%)",
            "btn_shadow": "0 4px 28px rgba(99,102,241,.38)",
            "btn_shadow_hover": "0 12px 36px rgba(99,102,241,.52)",
            "login_card_bg": "linear-gradient(160deg,#0c1330,#07091a)",
            "login_card_border": "rgba(99,102,241,.25)",
            "input_bg": "#070c18", "input_color": "#e2e8f0", "input_border": "#192234",
            "link_color": "#818cf8", "toggle_bg": "#0f172a",
            "theme_icon": "☀️", "theme_label": "Mode Terang",
            "bg_paper": "#1e293b", "bg_plot": "#0f172a",
            "txt_clr": "#e2e8f0", "grid_clr": "#334155",
        }
    else:
        return {
            "bg_main": "#f0f4ff", "bg_card": "#ffffff", "bg_card2": "#f8faff",
            "border": "#dde3f0", "border_hero": "rgba(99,102,241,.3)",
            "text_primary": "#1e293b", "text_secondary": "#475569",
            "text_muted": "#64748b", "text_label": "#64748b",
            "text_dim": "#94a3b8", "text_very_dim": "#cbd5e1",
            "hero_bg": "linear-gradient(160deg,#eef0ff 0%,#f5f3ff 60%,#eff6ff 100%)",
            "scrollbar_track": "#e2e8f0", "scrollbar_thumb": "#94a3b8",
            "footer_border": "#e2e8f0",
            "badge_bg": "rgba(99,102,241,.08)", "badge_border": "rgba(99,102,241,.3)",
            "badge_color": "#4f46e5",
            "input_focus_shadow": "0 0 0 3px rgba(99,102,241,.15)",
            "mcard_bg": "linear-gradient(165deg,#ffffff,#f8faff)",
            "btn_bg": "linear-gradient(135deg,#4338ca 0%,#6d28d9 50%,#5b5ef4 100%)",
            "btn_shadow": "0 4px 28px rgba(99,102,241,.28)",
            "btn_shadow_hover": "0 12px 36px rgba(99,102,241,.42)",
            "login_card_bg": "linear-gradient(160deg,#ffffff,#f5f3ff)",
            "login_card_border": "rgba(99,102,241,.2)",
            "input_bg": "#ffffff", "input_color": "#1e293b", "input_border": "#dde3f0",
            "link_color": "#4f46e5", "toggle_bg": "#e2e8f0",
            "theme_icon": "🌙", "theme_label": "Mode Gelap",
            "bg_paper": "#ffffff", "bg_plot": "#f8faff",
            "txt_clr": "#1e293b", "grid_clr": "#dde3f0",
        }

T = get_theme_vars(st.session_state["theme"])

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800;900&display=swap');

/* ─── RESET & BASE ─────────────────────────────────────── */
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main{{
    background:{T["bg_main"]} !important;color:{T["text_primary"]};
    font-family:'Inter','Plus Jakarta Sans',sans-serif !important;
    transition:background .35s ease,color .35s ease;}}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],
#MainMenu,[data-testid="collapsedControl"],footer{{display:none!important}}
[data-testid="stSidebar"]{{display:none!important}}
.block-container{{padding:2rem 2rem 4rem!important;max-width:1120px!important;}}
::-webkit-scrollbar{{width:4px}}
::-webkit-scrollbar-track{{background:{T["scrollbar_track"]}}}
::-webkit-scrollbar-thumb{{background:{T["scrollbar_thumb"]};border-radius:99px}}

/* ─── HERO ──────────────────────────────────────────────── */
.hero{{
    position:relative;background:{T["hero_bg"]};
    border:1px solid {T["border_hero"]};border-radius:28px;
    padding:60px 72px 52px;text-align:center;overflow:hidden;margin-bottom:36px;
    box-shadow:0 24px 80px rgba(99,102,241,.08);}}
.hero::before{{
    content:'';position:absolute;inset:0;
    background:radial-gradient(ellipse 65% 55% at 18% 25%,rgba(99,102,241,.14) 0%,transparent 65%),
               radial-gradient(ellipse 55% 50% at 82% 75%,rgba(139,92,246,.10) 0%,transparent 65%),
               radial-gradient(ellipse 45% 35% at 50% 110%,rgba(56,189,248,.07) 0%,transparent 65%);
    pointer-events:none;}}
.hero::after{{
    content:'';position:absolute;top:0;left:0;right:0;height:2px;
    background:linear-gradient(90deg,transparent 0%,#6366f1 25%,#a78bfa 55%,#38bdf8 85%,transparent 100%);}}
.hero-badge{{
    display:inline-flex;align-items:center;gap:8px;background:{T["badge_bg"]};
    border:1px solid {T["badge_border"]};color:{T["badge_color"]};
    padding:6px 22px;border-radius:99px;font-size:.7rem;font-weight:700;
    letter-spacing:.1em;text-transform:uppercase;margin-bottom:26px;
    backdrop-filter:blur(8px);}}
.hero-title{{
    font-size:clamp(1.8rem,3.5vw,2.8rem);font-weight:900;line-height:1.12;
    margin-bottom:18px;letter-spacing:-.03em;
    background:linear-gradient(135deg,#c7d2fe 0%,#a78bfa 38%,#818cf8 68%,#38bdf8 100%);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}}
.hero-sub{{font-size:.9rem;color:{T["text_muted"]};font-weight:400;line-height:1.9;}}
.hero-sub b{{color:{T["text_secondary"]};font-weight:600}}

/* ─── SECTION LABELS ────────────────────────────────────── */
.slabel{{
    display:flex;align-items:center;gap:10px;font-size:.68rem;font-weight:800;
    letter-spacing:.14em;text-transform:uppercase;color:#6366f1;margin:32px 0 16px;}}
.slabel::after{{content:'';flex:1;height:1px;background:linear-gradient(90deg,rgba(99,102,241,.35),transparent);}}

/* ─── TOP-BAR PILLS ─────────────────────────────────────── */
.user-pill{{
    display:inline-flex;align-items:center;gap:8px;background:{T["badge_bg"]};
    border:1px solid {T["badge_border"]};color:{T["badge_color"]};
    padding:7px 18px;border-radius:99px;font-size:.78rem;font-weight:700;
    box-shadow:0 2px 8px rgba(99,102,241,.1);}}

/* ─── LOGIN CARD ────────────────────────────────────────── */
.login-logo{{text-align:center;font-size:3.4rem;margin-bottom:12px;line-height:1;filter:drop-shadow(0 4px 16px rgba(99,102,241,.4));}}
.login-title{{text-align:center;font-size:1.55rem;font-weight:900;color:{T["text_primary"]};margin-bottom:6px;letter-spacing:-.02em;}}
.login-sub{{text-align:center;font-size:.83rem;color:{T["text_muted"]};margin-bottom:32px;line-height:1.7;}}
.login-card-wrap{{
    background:{T["login_card_bg"]};border:1px solid {T["login_card_border"]};
    border-radius:28px;padding:52px 48px 44px;position:relative;overflow:hidden;
    box-shadow:0 32px 80px rgba(0,0,0,.22),0 0 0 1px rgba(99,102,241,.06);}}
.login-card-wrap::after{{
    content:'';position:absolute;top:0;left:0;right:0;height:2px;
    background:linear-gradient(90deg,transparent,#6366f1,#a78bfa,transparent);}}

/* ─── ALERT BOXES ───────────────────────────────────────── */
.err-box{{
    display:flex;align-items:center;gap:10px;
    background:rgba(239,68,68,.09);border:1px solid rgba(239,68,68,.3);
    border-radius:14px;padding:14px 20px;color:#ef4444;font-size:.86rem;
    font-weight:600;margin-bottom:16px;}}
.success-box{{
    display:flex;align-items:center;gap:10px;
    background:rgba(34,197,94,.09);border:1px solid rgba(34,197,94,.3);
    border-radius:14px;padding:14px 20px;color:#22c55e;font-size:.86rem;
    font-weight:600;margin-bottom:16px;}}
.forgot-title{{font-size:1.45rem;font-weight:900;color:{T["text_primary"]};text-align:center;margin-bottom:4px;letter-spacing:-.02em;}}
.forgot-sub{{font-size:.83rem;color:{T["text_muted"]};text-align:center;margin-bottom:28px;line-height:1.7;}}
.info-box{{
    background:rgba(99,102,241,.07);border:1px solid rgba(99,102,241,.18);
    border-radius:12px;padding:12px 18px;margin-bottom:16px;
    font-size:.83rem;color:#818cf8;line-height:1.6;}}

/* ─── FORM INPUTS ───────────────────────────────────────── */
.stTextInput>label,.stTextArea>label,.stSelectbox>label,.stNumberInput>label{{
    font-size:.72rem!important;font-weight:700!important;
    color:{T["text_label"]}!important;letter-spacing:.07em!important;
    text-transform:uppercase!important;margin-bottom:8px!important;}}
.stTextInput input,.stTextArea textarea{{
    background:{T["input_bg"]}!important;
    border:1.5px solid {T["input_border"]}!important;border-radius:16px!important;
    color:{T["input_color"]}!important;font-size:.95rem!important;
    font-family:'Inter','Plus Jakarta Sans',sans-serif!important;
    padding:14px 18px!important;
    transition:border-color .2s ease,box-shadow .2s ease,background .2s ease!important;}}
.stTextInput input:focus,.stTextArea textarea:focus{{
    border-color:#6366f1!important;
    box-shadow:{T["input_focus_shadow"]}!important;
    outline:none!important;}}
.stTextInput input::placeholder,.stTextArea textarea::placeholder{{color:{T["text_very_dim"]}!important}}
.stTextArea textarea{{resize:vertical!important;line-height:1.8!important;padding:16px 18px!important;}}

/* ─── BUTTONS — REDESIGN ────────────────────────────────── */
/* Base: all Streamlit buttons get a clean pill style */
div[data-testid="stButton"]>button{{
    background:{T["btn_bg"]}!important;
    color:#fff!important;border:none!important;border-radius:14px!important;
    padding:13px 28px!important;font-size:.92rem!important;font-weight:700!important;
    font-family:'Inter','Plus Jakarta Sans',sans-serif!important;
    letter-spacing:.03em!important;width:auto!important;min-width:fit-content!important;
    box-shadow:{T["btn_shadow"]}!important;
    transition:transform .18s ease,box-shadow .18s ease,filter .18s ease!important;
    cursor:pointer!important;white-space:nowrap!important;}}
div[data-testid="stButton"]>button:hover{{
    transform:translateY(-2px) scale(1.01)!important;
    box-shadow:{T["btn_shadow_hover"]}!important;filter:brightness(1.08)!important;}}
div[data-testid="stButton"]>button:active{{
    transform:translateY(0) scale(.99)!important;filter:brightness(.96)!important;}}

/* ──────────────────────────────────────────────────────────
   NOTE ON SELECTORS BELOW
   Streamlit does NOT expose a widget's `key=` as an HTML
   attribute on the <button> itself (so `button[key="..."]`
   and `button[data-testid="..."]` never match anything).
   What Streamlit actually does is add a CSS class named
   `.st-key-<key>` to the *wrapper div* of the widget.
   All per-button targeting below uses that real class so the
   styles below actually apply consistently (this was the main
   cause of buttons looking inconsistent / "messy").
   ────────────────────────────────────────────────────────── */

/* Theme toggle — compact icon button (matched by key, all 4 pages) */
.st-key-theme_login, .st-key-theme_forgot, .st-key-theme_app, .st-key-theme_crud{{width:auto!important;}}
.st-key-theme_login button, .st-key-theme_forgot button,
.st-key-theme_app button, .st-key-theme_crud button{{
    padding:10px 14px!important;font-size:1.05rem!important;
    background:rgba(99,102,241,.12)!important;
    box-shadow:none!important;border:1px solid rgba(99,102,241,.2)!important;
    border-radius:12px!important;}}
.st-key-theme_login button:hover, .st-key-theme_forgot button:hover,
.st-key-theme_app button:hover, .st-key-theme_crud button:hover{{
    background:rgba(99,102,241,.22)!important;box-shadow:none!important;
    transform:translateY(-1px)!important;}}

/* Classify main button — large & prominent */
.st-key-btn_pred button{{
    width:100%!important;padding:18px 0!important;font-size:1.05rem!important;
    letter-spacing:.05em!important;border-radius:18px!important;
    box-shadow:0 6px 40px rgba(99,102,241,.42)!important;}}

/* Login / primary action buttons — full width, prominent */
div.st-key-btn_frg_next button,
div.st-key-btn_frg_save button,
div.st-key-btn_create button,
div.st-key-btn_save_edit button {{
    width:100%!important;padding:15px 0!important;
    font-size:.97rem!important;border-radius:16px!important;
}}

/* Secondary / outline buttons */
div.st-key-btn_frg_cancel button,
div.st-key-btn_frg_back2 button,
div.st-key-btn_back_success button {{
    background:transparent!important;
    border:1.5px solid rgba(99,102,241,.35)!important;
    color:{T["badge_color"]}!important;
    box-shadow:none!important;width:100%!important;padding:13px 0!important;
    border-radius:16px!important;font-size:.88rem!important;font-weight:600!important;
}}

div.st-key-btn_frg_cancel button:hover,
div.st-key-btn_frg_back2 button:hover,
div.st-key-btn_back_success button:hover {{
    background:rgba(99,102,241,.09)!important;
    border-color:rgba(99,102,241,.6)!important;
    box-shadow:none!important;
}}

/* ─── KHUSUS TOMBOL MASUK & LUPA SANDI (TENGAH MUTLAK) ─── */
/* 1. Paksa wadah terluar menjadi lebar 100% */
div.st-key-btn_login,
div.st-key-btn_goto_forgot {{
    width: 100% !important;
    display: block !important;
}}

/* 2. Paksa wadah lapisan kedua (bawaan Streamlit) menjadi 100% dan rata tengah */
div.st-key-btn_login > div[data-testid="stButton"],
div.st-key-btn_goto_forgot > div[data-testid="stButton"] {{
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
}}

/* 3. Desain tombol dengan lebar tetap (240px) */
div.st-key-btn_login button {{
    width: 240px !important;
    padding: 15px 0 !important;
    font-size: .97rem !important;
    border-radius: 16px !important;
}}

div.st-key-btn_goto_forgot button {{
    width: 240px !important;
    padding: 13px 0 !important;
    font-size: .88rem !important;
    font-weight: 600 !important;
    border-radius: 16px !important;
    background: transparent !important;
    border: 1.5px solid rgba(99,102,241,.35) !important;
    color: {T["badge_color"]} !important;
    box-shadow: none !important;
}}

div.st-key-btn_goto_forgot button:hover {{
    background: rgba(99,102,241,.09) !important;
    border-color: rgba(99,102,241,.6) !important;
    box-shadow: none !important;
}}

/* Danger button — delete all / delete one */
.st-key-btn_del_all button,
.st-key-btn_del_one button{{
    background:linear-gradient(135deg,#b91c1c,#ef4444)!important;
    box-shadow:0 4px 24px rgba(239,68,68,.32)!important;
    width:100%!important;padding:13px 0!important;border-radius:16px!important;}}
.st-key-btn_del_all button:hover,
.st-key-btn_del_one button:hover{{
    box-shadow:0 8px 32px rgba(239,68,68,.48)!important;}}

/* Nav buttons — topbar */
.st-key-btn_goto_crud button,
.st-key-btn_crud_home button{{
    background:rgba(99,102,241,.12)!important;
    border:1px solid rgba(99,102,241,.25)!important;
    color:{T["badge_color"]}!important;
    box-shadow:none!important;padding:9px 20px!important;
    border-radius:12px!important;font-size:.82rem!important;font-weight:700!important;
    width:100%!important;}}
.st-key-btn_goto_crud button:hover,
.st-key-btn_crud_home button:hover{{
    background:rgba(99,102,241,.2)!important;box-shadow:none!important;}}

/* Logout */
.st-key-btn_logout button,
.st-key-btn_crud_logout button{{
    background:rgba(239,68,68,.1)!important;
    border:1px solid rgba(239,68,68,.25)!important;
    color:#f87171!important;box-shadow:none!important;
    padding:9px 18px!important;border-radius:12px!important;
    font-size:.82rem!important;font-weight:700!important;
    width:100%!important;}}
.st-key-btn_logout button:hover,
.st-key-btn_crud_logout button:hover{{
    background:rgba(239,68,68,.2)!important;box-shadow:none!important;}}

/* Fetch / load data button */
.st-key-btn_fetch_edit button{{
    background:rgba(99,102,241,.12)!important;
    border:1px solid rgba(99,102,241,.28)!important;
    color:{T["badge_color"]}!important;
    box-shadow:none!important;padding:11px 24px!important;border-radius:12px!important;
    font-size:.86rem!important;font-weight:700!important;}}

/* ─── SENTIMENT RESULT CARDS ────────────────────────────── */
.scard{{
    border-radius:24px;padding:52px 32px 44px;text-align:center;position:relative;
    overflow:hidden;display:flex;flex-direction:column;align-items:center;
    justify-content:center;min-height:270px;}}
.scard::before{{
    content:'';position:absolute;inset:0;
    background:radial-gradient(ellipse 80% 65% at 50% 0%,var(--gc),transparent 72%);
    pointer-events:none;}}
.scard::after{{
    content:'';position:absolute;bottom:0;left:10%;right:10%;height:1px;
    background:linear-gradient(90deg,transparent,var(--lc),transparent);opacity:.4;}}
.sc-pos{{background:linear-gradient(160deg,#021a0c,#041208);border:1.5px solid #16a34a;
    --gc:rgba(34,197,94,.16);--lc:#22c55e;
    box-shadow:0 0 60px rgba(34,197,94,.12),inset 0 1px 0 rgba(34,197,94,.2)}}
.sc-neg{{background:linear-gradient(160deg,#1e0505,#140303);border:1.5px solid #dc2626;
    --gc:rgba(239,68,68,.16);--lc:#ef4444;
    box-shadow:0 0 60px rgba(239,68,68,.12),inset 0 1px 0 rgba(239,68,68,.2)}}
.sc-net{{background:linear-gradient(160deg,#140d00,#0d0800);border:1.5px solid #ca8a04;
    --gc:rgba(234,179,8,.16);--lc:#eab308;
    box-shadow:0 0 60px rgba(234,179,8,.12),inset 0 1px 0 rgba(234,179,8,.2)}}
.se{{font-size:4.8rem;margin-bottom:16px;line-height:1;position:relative;z-index:1;
    filter:drop-shadow(0 4px 20px var(--gc));}}
.sl-pos{{font-size:2.4rem;font-weight:900;color:#22c55e;letter-spacing:.14em;position:relative;z-index:1}}
.sl-neg{{font-size:2.4rem;font-weight:900;color:#ef4444;letter-spacing:.14em;position:relative;z-index:1}}
.sl-net{{font-size:2.4rem;font-weight:900;color:#eab308;letter-spacing:.14em;position:relative;z-index:1}}
.sc-conf{{margin-top:14px;font-size:.8rem;color:{T["text_dim"]};font-weight:500;position:relative;z-index:1;line-height:1.6;}}
.sc-conf b{{color:{T["text_secondary"]}}}

/* ─── PREPROCESSING CARD ────────────────────────────────── */
.pcard{{
    background:{T["bg_card2"]};border:1px solid {T["border"]};border-radius:22px;
    padding:30px 34px;margin-bottom:22px;
    box-shadow:0 4px 24px rgba(0,0,0,.06);}}
.pcard-ttl{{
    font-size:.69rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;
    color:#6366f1;margin-bottom:22px;display:flex;align-items:center;gap:8px;}}
.prow{{
    display:grid;grid-template-columns:200px 1fr;gap:10px 24px;padding:14px 0;
    border-bottom:1px solid {T["border"]};align-items:flex-start;}}
.prow:last-child{{border-bottom:none}}
.pkey{{
    font-size:.71rem;font-weight:800;color:#6366f1;text-transform:uppercase;
    letter-spacing:.07em;padding-top:3px;white-space:nowrap}}
.pval{{font-size:.88rem;color:{T["text_secondary"]};line-height:1.7;word-break:break-word}}
.pval-empty{{color:{T["text_very_dim"]};font-style:italic;font-size:.83rem}}
.pval-final{{
    background:rgba(99,102,241,.08);border-left:3px solid #6366f1;
    border-radius:0 10px 10px 0;padding:10px 16px;
    font-size:.88rem;color:#a5b4fc;font-weight:600;}}

/* ─── METRIC CARDS ──────────────────────────────────────── */
.mrow{{display:grid;grid-template-columns:repeat(5,1fr);gap:16px;margin-bottom:28px;}}
.mcard{{
    background:{T["mcard_bg"]};border:1px solid {T["border"]};border-radius:20px;
    padding:28px 14px 24px;text-align:center;position:relative;overflow:hidden;
    transition:transform .22s ease,box-shadow .22s ease;}}
.mcard:hover{{transform:translateY(-4px);box-shadow:0 16px 40px rgba(99,102,241,.18)}}
.mcard::before{{content:'';position:absolute;top:0;left:0;right:0;height:3px;border-radius:99px 99px 0 0;}}
.ma::before{{background:linear-gradient(90deg,#6366f1,#818cf8)}}
.mp::before{{background:linear-gradient(90deg,#8b5cf6,#a78bfa)}}
.mr::before{{background:linear-gradient(90deg,#06b6d4,#38bdf8)}}
.mf::before{{background:linear-gradient(90deg,#10b981,#34d399)}}
.mu::before{{background:linear-gradient(90deg,#f59e0b,#fbbf24)}}
.mico{{font-size:1.5rem;margin-bottom:10px;line-height:1;}}
.mlbl{{font-size:.65rem;font-weight:700;color:{T["text_dim"]};text-transform:uppercase;letter-spacing:.1em}}
.mval{{font-size:2rem;font-weight:900;margin:8px 0 4px;letter-spacing:-.03em;line-height:1;}}
.ma .mval{{color:#818cf8}}.mp .mval{{color:#a78bfa}}
.mr .mval{{color:#38bdf8}}.mf .mval{{color:#34d399}}.mu .mval{{color:#fbbf24}}
.munit{{font-size:.67rem;color:{T["text_very_dim"]};font-weight:600;letter-spacing:.04em;}}

/* ─── CHART CARD ────────────────────────────────────────── */
.ccrd{{
    background:{T["bg_card2"]};border:1px solid {T["border"]};border-radius:22px;
    overflow:hidden;padding:8px 6px 6px;
    box-shadow:0 4px 24px rgba(0,0,0,.06);}}

/* ─── DATAFRAME ─────────────────────────────────────────── */
[data-testid="stDataFrame"]{{border-radius:16px!important;overflow:hidden!important;}}

/* ─── STATUS PILLS ──────────────────────────────────────── */
.pill-ok{{
    display:inline-flex;align-items:center;gap:6px;background:rgba(34,197,94,.09);
    border:1px solid rgba(34,197,94,.28);color:#22c55e;padding:6px 16px;
    border-radius:99px;font-size:.72rem;font-weight:700;
    box-shadow:0 2px 8px rgba(34,197,94,.12);}}
.pill-err{{
    display:inline-flex;align-items:center;gap:6px;background:rgba(239,68,68,.09);
    border:1px solid rgba(239,68,68,.28);color:#ef4444;padding:6px 16px;
    border-radius:99px;font-size:.72rem;font-weight:700;
    box-shadow:0 2px 8px rgba(239,68,68,.12);}}
.pill-warn{{
    display:inline-flex;align-items:center;gap:6px;background:rgba(245,158,11,.09);
    border:1px solid rgba(245,158,11,.28);color:#f59e0b;padding:6px 16px;
    border-radius:99px;font-size:.72rem;font-weight:700;
    box-shadow:0 2px 8px rgba(245,158,11,.12);}}

/* ─── TABS ──────────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"]{{
    gap:4px!important;border-bottom:1px solid {T["border"]}!important;
    padding-bottom:0!important;}}
[data-testid="stTabs"] button[role="tab"]{{
    font-size:.8rem!important;font-weight:700!important;
    border-radius:10px 10px 0 0!important;padding:10px 20px!important;
    color:{T["text_muted"]}!important;
    transition:color .2s,background .2s!important;}}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{{
    color:#818cf8!important;
    border-bottom:2px solid #6366f1!important;
    background:rgba(99,102,241,.07)!important;}}

/* ─── SELECTBOX & NUMBER INPUT ──────────────────────────── */
[data-testid="stSelectbox"] [data-baseweb="select"] div,
[data-testid="stSelectbox"] [data-baseweb="select"] span{{
    background:{T["input_bg"]}!important;color:{T["input_color"]}!important;
    border-radius:12px!important;font-size:.9rem!important;}}
[data-testid="stNumberInput"] input{{
    background:{T["input_bg"]}!important;
    border:1.5px solid {T["input_border"]}!important;border-radius:12px!important;
    color:{T["input_color"]}!important;font-size:.9rem!important;padding:10px 14px!important;}}

/* ─── FOOTER ────────────────────────────────────────────── */
.ftr{{
    text-align:center;padding:36px 0 10px;
    border-top:1px solid {T["footer_border"]};
    color:{T["text_very_dim"]};font-size:.75rem;line-height:2.2;
    margin-top:20px;}}
.ftr span{{opacity:.7;}}
</style>
""", unsafe_allow_html=True)


def do_login(username, password):
    if username in USERS and USERS[username] == password:
        st.session_state.update({"logged_in": True, "username": username,
                                  "page": "app", "login_error": ""})
    else:
        st.session_state["login_error"] = "Username atau password salah."

def do_logout():
    st.session_state.update({"logged_in": False, "username": "",
                               "page": "login", "pred_result": None})

def toggle_theme():
    st.session_state["theme"] = "light" if st.session_state["theme"] == "dark" else "dark"


def show_login():
    _, col_t = st.columns([9, 1], vertical_alignment="center")
    with col_t:
        if st.button(T["theme_icon"], key="theme_login", help=T["theme_label"]):
            toggle_theme(); st.rerun()

    st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
    _, c2, _ = st.columns([1, 1.8, 1])
    with c2:
        st.markdown(f"""
        <div class="login-card-wrap">
          <div class="login-logo">🎮</div>
          <div class="login-title">Selamat Datang</div>
          <div class="login-sub">Masuk untuk mengakses sistem klasifikasi sentimen</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        if st.session_state["login_error"]:
            st.markdown(f'<div class="err-box">❌ {st.session_state["login_error"]}</div>',
                        unsafe_allow_html=True)

        username = st.text_input("Username", placeholder="Masukkan username", key="inp_user")
        password = st.text_input("Password", placeholder="Masukkan password",
                                  type="password", key="inp_pass")

        if st.button("🔐  Masuk ke Sistem", key="btn_login"):
            do_login(username.strip(), password.strip())
            st.rerun()

        st.markdown(f"""
        <div style="text-align:center;margin-top:20px;font-size:.82rem;color:{T['text_muted']};">
            Lupa kata sandi Anda?
        </div>""", unsafe_allow_html=True)

        if st.button("🔑  Atur Ulang Kata Sandi", key="btn_goto_forgot"):
            st.session_state.update({"page": "forgot", "forgot_step": 1,
                                      "forgot_user": "", "forgot_success": False})
            st.rerun()


def show_forgot():
    _, col_t = st.columns([9, 1], vertical_alignment="center")
    with col_t:
        if st.button(T["theme_icon"], key="theme_forgot", help=T["theme_label"]):
            toggle_theme(); st.rerun()

    st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
    _, c2, _ = st.columns([1, 1.8, 1])
    with c2:
        if st.session_state["forgot_success"]:
            st.markdown("""
            <div style="text-align:center;font-size:2.5rem;margin-bottom:10px;">✅</div>
            """, unsafe_allow_html=True)
            st.markdown('<div class="success-box" style="text-align:center;">Kata sandi berhasil diperbarui!<br>Silakan login dengan kata sandi baru Anda.</div>',
                        unsafe_allow_html=True)
            if st.button("← Kembali ke Login", key="btn_back_success"):
                st.session_state.update({"page": "login", "forgot_success": False})
                st.rerun()
            return

        step = st.session_state["forgot_step"]

        st.markdown(f"""
        <div style="text-align:center;font-size:2.5rem;margin-bottom:8px;">🔑</div>
        <div class="forgot-title">Lupa Kata Sandi</div>
        <div class="forgot-sub">
          {"Langkah 1 dari 2 — Verifikasi akun" if step==1 else "Langkah 2 dari 2 — Buat kata sandi baru"}
        </div>""", unsafe_allow_html=True)

        # Progress indicator
        prog = "█████░░░░░" if step == 1 else "██████████"
        pct  = "50%" if step == 1 else "100%"
        st.markdown(f"""
        <div style="background:{T['border']};border-radius:50px;height:6px;margin-bottom:24px;overflow:hidden;">
          <div style="background:linear-gradient(90deg,#6366f1,#a78bfa);height:100%;width:{pct};border-radius:50px;transition:width .4s;"></div>
        </div>""", unsafe_allow_html=True)

        if step == 1:
            uname = st.text_input("Username", placeholder="Masukkan username akun Anda", key="frg_user")
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("← Batal", key="btn_frg_cancel"):
                    st.session_state["page"] = "login"; st.rerun()
            with col_b:
                if st.button("Lanjutkan →", key="btn_frg_next"):
                    u = uname.strip()
                    if not u:
                        st.warning("Masukkan username terlebih dahulu.")
                    elif u not in USERS:
                        st.markdown('<div class="err-box">❌ Username tidak ditemukan dalam sistem.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.session_state.update({"forgot_user": u, "forgot_step": 2})
                        st.rerun()

        elif step == 2:
            fu = st.session_state["forgot_user"]
            st.markdown(f'<div class="info-box">👤 Mengatur ulang kata sandi untuk akun: <b>{fu}</b></div>',
                        unsafe_allow_html=True)

            new_pass  = st.text_input("Kata Sandi Baru", type="password",
                                       placeholder="Minimal 4 karakter", key="frg_newpass")
            conf_pass = st.text_input("Konfirmasi Kata Sandi", type="password",
                                       placeholder="Ulangi kata sandi baru", key="frg_confpass")

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("← Kembali", key="btn_frg_back2"):
                    st.session_state["forgot_step"] = 1; st.rerun()
            with col_b:
                if st.button("💾  Simpan", key="btn_frg_save"):
                    np_val = new_pass.strip()
                    cp_val = conf_pass.strip()
                    if len(np_val) < 4:
                        st.markdown('<div class="err-box">❌ Kata sandi minimal 4 karakter.</div>',
                                    unsafe_allow_html=True)
                    elif np_val != cp_val:
                        st.markdown('<div class="err-box">❌ Konfirmasi kata sandi tidak cocok.</div>',
                                    unsafe_allow_html=True)
                    else:
                        USERS[fu] = np_val
                        st.session_state["forgot_success"] = True
                        st.rerun()


def show_app():
    if not st.session_state["db_initialized"]:
        ok, msg = init_db()
        st.session_state.update({"db_ok": ok, "db_msg": msg, "db_initialized": True})
    db_ok = st.session_state["db_ok"]

    # Top bar
    _, col_user, col_crud, col_logout, col_theme = st.columns([4.5, 1.7, 1.5, 1, 0.8], vertical_alignment="center", gap="small")
    with col_user:
        st.markdown(f'<span class="user-pill">👤 {st.session_state["username"]}</span>',
                    unsafe_allow_html=True)
    with col_crud:
        if st.button("⚙️ Kelola Data", key="btn_goto_crud"):
            st.session_state["page"] = "crud"; st.rerun()
    with col_logout:
        if st.button("🚪 Keluar", key="btn_logout"):
            do_logout(); st.rerun()
    with col_theme:
        if st.button(T["theme_icon"], key="theme_app", help=T["theme_label"]):
            toggle_theme(); st.rerun()

    TRAIN_PATH = os.path.join(BASE_DIR, "roblox_train_data.csv")
    TEST_PATH  = os.path.join(BASE_DIR, "roblox_test_data.csv")

    @st.cache_resource(show_spinner=False)
    def get_model():
        return load_model()

    model_obj, _ = get_model()
    model_ready  = model_obj is not None

    if not model_ready and not st.session_state["auto_trained"]:
        if os.path.exists(TRAIN_PATH) and os.path.exists(TEST_PATH):
            with st.spinner("⚙️ Melatih semua model (pertama kali)..."):
                lines = []
                placeholder = st.empty()
                def cb(msg):
                    lines.append(msg)
                    placeholder.code("\n".join(lines[-12:]), language="")
                try:
                    results = train_and_save_models(TRAIN_PATH, TEST_PATH, progress_callback=cb)
                    placeholder.empty()
                    st.session_state["training_results"] = results
                    st.session_state["auto_trained"] = True
                    if db_ok:
                        for k, v in results.items():
                            if k == "best_model_name" or not isinstance(v, dict):
                                continue
                            save_evaluation(k, v.get("accuracy",0), v.get("precision",0),
                                            v.get("recall",0), v.get("f1",0), v.get("auc",0))
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as e:
                    placeholder.empty()
                    st.error(f"❌ Error training: {e}")
        else:
            st.error("❌ File CSV data latih tidak ditemukan.")

    model_obj, _ = get_model()
    model_ready  = model_obj is not None

    # HERO
    st.markdown("""
    <div class="hero">
      <div class="hero-badge">🎓 Tugas Akhir &nbsp;·&nbsp; Klasifikasi Sentimen</div>
      <div class="hero-title">🎮 Klasifikasi Sentimen Ulasan Roblox</div>
      <div class="hero-sub">
        Komparasi <b>Logistic Regression · SVM · Random Forest</b> berbasis SMOTE dan PSO<br>
        <b>Universitas Muria Kudus</b> — Program Studi Sistem Informasi
      </div>
    </div>""", unsafe_allow_html=True)

    p1, p2, p3 = st.columns([1, 1.2, 3])
    with p1:
        st.markdown(f'<span class="{"pill-ok" if db_ok else "pill-err"}">{"🟢 Database OK" if db_ok else "🔴 DB Offline"}</span>', unsafe_allow_html=True)
    with p2:
        st.markdown(f'<span class="{"pill-ok" if model_ready else "pill-warn"}">{"✅ Model Siap" if model_ready else "⏳ Training..."}</span>', unsafe_allow_html=True)

    # INPUT
    st.markdown('<div class="slabel">✏️ Input Ulasan Roblox</div>', unsafe_allow_html=True)
    user_input = st.text_area(
        label="Paste komentar atau ulasan Roblox di sini", height=148,
        placeholder="Contoh: Game ini sering lag dan error terus, tapi grafisnya keren banget. Tolong perbaiki server-nya biar ga disconnect mulu...",
        key="rev_input")

    if st.button("🔮  Klasifikasi Sentimen", key="btn_pred"):
        txt = user_input.strip()
        if not txt:
            st.warning("⚠️  Masukkan ulasan terlebih dahulu.")
        elif not model_ready:
            st.error("❌  Model sedang dilatih. Tunggu beberapa saat lalu refresh.")
        else:
            with st.spinner("Memproses ulasan…"):
                steps = preprocess_step_by_step(txt)
                label, proba = predict_sentiment(steps["final"])
            if label is None:
                st.error("❌  Prediksi gagal.")
            else:
                st.session_state["pred_result"] = {"input": txt, "steps": steps, "label": label, "proba": proba}
                if db_ok:
                    save_prediction(txt, steps["final"], label,
                                    proba.get("Negatif",0), proba.get("Netral",0), proba.get("Positif",0))

    # HASIL
    pr = st.session_state["pred_result"]
    if pr:
        label = pr["label"]; proba = pr["proba"]; steps = pr["steps"]
        conf  = proba.get(label, 0) * 100
        st.markdown('<div class="slabel">🎯 Hasil Klasifikasi Sentimen</div>', unsafe_allow_html=True)
        col_s, col_p = st.columns([1, 1.65], gap="medium")
        with col_s:
            if label == "Positif":
                st.markdown(f'<div class="scard sc-pos"><div class="se">😊</div><div class="sl-pos">POSITIF</div><div class="sc-conf">Kepercayaan model: <b>{conf:.1f}%</b></div></div>', unsafe_allow_html=True)
            elif label == "Negatif":
                st.markdown(f'<div class="scard sc-neg"><div class="se">😠</div><div class="sl-neg">NEGATIF</div><div class="sc-conf">Kepercayaan model: <b>{conf:.1f}%</b></div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="scard sc-net"><div class="se">😐</div><div class="sl-net">NETRAL</div><div class="sc-conf">Kepercayaan model: <b>{conf:.1f}%</b></div></div>', unsafe_allow_html=True)
        with col_p:
            st.plotly_chart(plot_probability_bar(proba), width="stretch", config={"displayModeBar": False})

        st.markdown('<div class="slabel">🔬 Tahapan Preprocessing Teks</div>', unsafe_allow_html=True)
        st.markdown('<div class="pcard"><div class="pcard-ttl">🔬 Detail Setiap Tahap</div>', unsafe_allow_html=True)
        STEPS = [("original","📝 Teks Asli"),("cleaning","🧹 Cleaning"),("case_folding","🔡 Case Folding"),
                 ("normalisasi","📖 Normalisasi"),("stopword_removal","✂️ Stopword Removal"),
                 ("stemming","🌿 Stemming"),("final","✅ Teks Final → Model")]
        for key, lbl in STEPS:
            val = steps.get(key, "").strip()
            if key == "final":
                vhtml = f'<div class="pval-final">{val or "(kosong)"}</div>'
            elif val:
                vhtml = f'<div class="pval">{val}</div>'
            else:
                vhtml = '<div class="pval-empty">(kosong setelah proses)</div>'
            st.markdown(f'<div class="prow"><div class="pkey">{lbl}</div>{vhtml}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # RIWAYAT
    if db_ok:
        hist = get_prediction_history(limit=8)
        if hist:
            st.markdown('<div class="slabel">📋 Riwayat Klasifikasi Terakhir</div>', unsafe_allow_html=True)
            df_h = pd.DataFrame(hist)
            df_h.columns = ["Ulasan","Teks Terproses","Prediksi","Prob. Negatif","Prob. Netral","Prob. Positif","Waktu"]
            for c in ["Prob. Negatif","Prob. Netral","Prob. Positif"]:
                df_h[c] = df_h[c].apply(lambda x: f"{x*100:.1f}%")
            df_h["Ulasan"] = df_h["Ulasan"].apply(lambda x: x[:55]+"…" if len(x)>55 else x)
            df_h["Teks Terproses"] = df_h["Teks Terproses"].apply(lambda x: x[:45]+"…" if len(x)>45 else x)
            st.dataframe(df_h, width="stretch", hide_index=True)

    # EVALUASI
    st.markdown('<div class="slabel">📊 Evaluasi Model Terbaik</div>', unsafe_allow_html=True)
    best_name   = get_best_model()
    best_static = STATIC_RESULTS[best_name]
    a=best_static["accuracy"]; p=best_static["precision"]
    r=best_static["recall"];   f=best_static["f1"]; u=best_static["auc"]

    st.markdown(f'<p style="font-size:.8rem;color:{T["text_dim"]};margin-bottom:18px;">Model terbaik (F1 tertinggi): <code style="background:{T["bg_card2"]};color:#818cf8;padding:3px 10px;border-radius:6px;font-size:.78rem;">{best_name}</code></p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="mrow">
      <div class="mcard ma"><div class="mico">🎯</div><div class="mlbl">Accuracy</div><div class="mval">{a*100:.2f}</div><div class="munit">persen (%)</div></div>
      <div class="mcard mp"><div class="mico">🔍</div><div class="mlbl">Precision</div><div class="mval">{p:.4f}</div><div class="munit">macro avg</div></div>
      <div class="mcard mr"><div class="mico">📡</div><div class="mlbl">Recall</div><div class="mval">{r:.4f}</div><div class="munit">macro avg</div></div>
      <div class="mcard mf"><div class="mico">⚡</div><div class="mlbl">F1-Score</div><div class="mval">{f:.4f}</div><div class="munit">macro avg</div></div>
      <div class="mcard mu"><div class="mico">📈</div><div class="mlbl">AUC</div><div class="mval">{u:.4f}</div><div class="munit">macro OvR</div></div>
    </div>""", unsafe_allow_html=True)

    import plotly.graph_objects as go
    bp = T["bg_paper"]; bpl = T["bg_plot"]
    tc = T["txt_clr"]; gc = T["grid_clr"]

    col_r, col_c = st.columns(2, gap="medium")
    with col_r:
        st.markdown('<div class="ccrd">', unsafe_allow_html=True)
        roc_data = get_best_static_roc()
        fig_roc  = go.Figure()
        for cls, col_hex in zip(CLASSES, ['#ef4444','#f59e0b','#22c55e']):
            fpr, tpr, auc_val = roc_data[cls]
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                name=f'{cls} (AUC = {auc_val:.3f})', line=dict(color=col_hex, width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Garis Acak',
                line=dict(color='#64748b', width=1.5, dash='dash')))
        fig_roc.update_layout(
            title=dict(text="ROC Curve — Macro AUC: 0.7780", font=dict(size=18, color=tc), x=0.5),
            xaxis=dict(title=dict(text="False Positive Rate (FPR)", font=dict(color=tc)),
                       range=[0,1], tickfont=dict(color=tc), gridcolor=gc),
            yaxis=dict(title=dict(text="True Positive Rate (TPR)", font=dict(color=tc)),
                       range=[0,1.05], tickfont=dict(color=tc), gridcolor=gc),
            legend=dict(font=dict(color=tc), bgcolor='rgba(0,0,0,0.15)', bordercolor=gc),
            paper_bgcolor=bp, plot_bgcolor=bpl, font=dict(color=tc),
            margin=dict(l=60,r=20,t=60,b=60), height=420)
        st.plotly_chart(fig_roc, width="stretch", config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with col_c:
        st.markdown('<div class="ccrd">', unsafe_allow_html=True)
        cm, cm_norm = get_best_static_cm()
        text_ann = [[f"<b>{cm[i][j]}</b><br>({cm_norm[i][j]*100:.1f}%)" for j in range(3)] for i in range(3)]
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm_norm, x=CLASSES, y=CLASSES, text=text_ann, texttemplate="%{text}",
            textfont={"size":14,"color":"white"},
            colorscale=[[0.0,'#1e3a5f'],[0.4,'#1d4ed8'],[0.7,'#3b82f6'],[1.0,'#7dd3fc']],
            showscale=True, colorbar=dict(tickfont=dict(color=tc), title=dict(text="Proporsi", font=dict(color=tc)))))
        fig_cm.update_layout(
            title=dict(text="Confusion Matrix", font=dict(size=18, color=tc), x=0.5),
            xaxis=dict(title=dict(text="Prediksi", font=dict(color=tc)), tickfont=dict(color=tc, size=13)),
            yaxis=dict(title=dict(text="Aktual", font=dict(color=tc)), tickfont=dict(color=tc, size=13), autorange='reversed'),
            paper_bgcolor=bp, plot_bgcolor=bp, font=dict(color=tc),
            margin=dict(l=60,r=20,t=60,b=60), height=420)
        st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="slabel">📋 Perbandingan Semua Model</div>', unsafe_allow_html=True)
    rows = [{"Model":k,"Accuracy":round(v["accuracy"],4),"Precision":round(v["precision"],4),
             "Recall":round(v["recall"],4),"F1-Score":round(v["f1"],4),"AUC":round(v["auc"],4)}
            for k in MODEL_ORDER for v in [STATIC_RESULTS[k]]]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("""
    <div class="ftr">
      🎮 Roblox Sentiment Analysis &nbsp;·&nbsp; Tugas Akhir &nbsp;·&nbsp;
      Universitas Muria Kudus — Program Studi Sistem Informasi<br>
      <span style="font-size:.71rem">Komparasi LR · SVM · Random Forest + SMOTE + PSO &nbsp;·&nbsp; Streamlit · Scikit-learn · Plotly · MySQL</span>
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# PAGE: CRUD MANAJEMEN DATA
# ════════════════════════════════════════════════════════════════
def show_crud():
    from utils.database import (
        get_all_predictions, get_prediction_by_id,
        update_prediction, delete_prediction,
        delete_all_predictions, create_prediction_manual,
        get_prediction_stats
    )

    db_ok = st.session_state.get("db_ok", False)

    # Top bar
    _, col_user, col_back, col_logout, col_theme = st.columns([3.5, 1.7, 1.5, 1, 0.8], vertical_alignment="center", gap="small")
    with col_user:
        st.markdown(f'<span class="user-pill">👤 {st.session_state["username"]}</span>',
                    unsafe_allow_html=True)
    with col_back:
        if st.button("🏠 Dashboard", key="btn_crud_home"):
            st.session_state["page"] = "app"; st.rerun()
    with col_logout:
        if st.button("🚪 Keluar", key="btn_crud_logout"):
            do_logout(); st.rerun()
    with col_theme:
        if st.button(T["theme_icon"], key="theme_crud", help=T["theme_label"]):
            toggle_theme(); st.rerun()

    # Header
    st.markdown(f"""
    <div style="background:{T['bg_card2']};border:1px solid {T['border']};
         border-radius:20px;padding:36px 48px 28px;margin-bottom:24px;
         position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:0;right:0;height:2px;
           background:linear-gradient(90deg,transparent,#6366f1,#a78bfa,transparent);"></div>
      <div style="font-size:.72rem;font-weight:800;letter-spacing:.12em;
           text-transform:uppercase;color:#5b5ef4;margin-bottom:10px;">
           ⚙️ Manajemen Data
      </div>
      <div style="font-size:1.8rem;font-weight:900;color:{T['text_primary']};margin-bottom:6px;">
           📋 CRUD Riwayat Klasifikasi
      </div>
      <div style="font-size:.85rem;color:{T['text_muted']};">
           Kelola data riwayat klasifikasi: tambah, lihat, edit, dan hapus.
      </div>
    </div>
    """, unsafe_allow_html=True)

    if not db_ok:
        st.markdown('<div class="err-box">❌ Database tidak terhubung. Pastikan MySQL/XAMPP aktif.</div>',
                    unsafe_allow_html=True)
        return

    # ── STATISTIK RINGKAS ──
    stats = get_prediction_stats()
    total   = stats.get("total", 0) or 0
    positif = stats.get("positif", 0) or 0
    negatif = stats.get("negatif", 0) or 0
    netral  = stats.get("netral", 0) or 0

    st.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:28px;">
      <div class="mcard" style="background:{T['mcard_bg']};">
        <div style="position:absolute;top:0;left:0;right:0;height:2px;
             background:linear-gradient(90deg,#6366f1,#818cf8);"></div>
        <div class="mico">📊</div>
        <div class="mlbl">Total Data</div>
        <div class="mval" style="color:#818cf8;">{total}</div>
        <div class="munit">entri</div>
      </div>
      <div class="mcard" style="background:{T['mcard_bg']};">
        <div style="position:absolute;top:0;left:0;right:0;height:2px;
             background:linear-gradient(90deg,#10b981,#34d399);"></div>
        <div class="mico">😊</div>
        <div class="mlbl">Positif</div>
        <div class="mval" style="color:#34d399;">{positif}</div>
        <div class="munit">ulasan</div>
      </div>
      <div class="mcard" style="background:{T['mcard_bg']};">
        <div style="position:absolute;top:0;left:0;right:0;height:2px;
             background:linear-gradient(90deg,#ef4444,#f87171);"></div>
        <div class="mico">😠</div>
        <div class="mlbl">Negatif</div>
        <div class="mval" style="color:#f87171;">{negatif}</div>
        <div class="munit">ulasan</div>
      </div>
      <div class="mcard" style="background:{T['mcard_bg']};">
        <div style="position:absolute;top:0;left:0;right:0;height:2px;
             background:linear-gradient(90deg,#f59e0b,#fbbf24);"></div>
        <div class="mico">😐</div>
        <div class="mlbl">Netral</div>
        <div class="mval" style="color:#fbbf24;">{netral}</div>
        <div class="munit">ulasan</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── SUB-MENU TAB ──
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋  Lihat & Hapus Data",
        "➕  Tambah Data",
        "✏️  Edit Data",
        "🗑️  Hapus Semua",
    ])

    # ══════════════════════════════════════════════════════
    # TAB 1 — READ + DELETE per baris
    # ══════════════════════════════════════════════════════
    with tab1:
        st.markdown(f'<div class="slabel">📋 Daftar Riwayat Klasifikasi</div>', unsafe_allow_html=True)

        col_s, col_f, col_lim = st.columns([3, 1.5, 1])
        with col_s:
            search = st.text_input("🔍 Cari teks ulasan", placeholder="Ketik kata kunci...", key="crud_search")
        with col_f:
            lbl_opt = st.selectbox("Filter Sentimen", ["Semua", "Positif", "Negatif", "Netral"], key="crud_filter")
        with col_lim:
            limit = st.number_input("Maks. baris", min_value=10, max_value=500, value=50, step=10, key="crud_limit")

        label_q = "" if lbl_opt == "Semua" else lbl_opt
        rows = get_all_predictions(limit=int(limit), search=search.strip(), label_filter=label_q)

        if not rows:
            st.info("Belum ada data yang cocok.")
        else:
            st.markdown(f'<div style="font-size:.78rem;color:{T["text_muted"]};margin-bottom:10px;">'
                        f'Menampilkan <b>{len(rows)}</b> data</div>', unsafe_allow_html=True)

            # Tabel
            df_show = pd.DataFrame(rows)
            df_show = df_show.rename(columns={
                "id": "ID", "input_text": "Ulasan",
                "predicted_label": "Prediksi",
                "probability_negatif": "P.Neg", "probability_netral": "P.Net",
                "probability_positif": "P.Pos", "model_used": "Model",
                "created_at": "Waktu"
            })
            df_show["Ulasan"] = df_show["Ulasan"].apply(lambda x: x[:60]+"…" if len(str(x))>60 else x)
            df_show["P.Neg"]  = df_show["P.Neg"].apply(lambda x: f"{x*100:.1f}%")
            df_show["P.Net"]  = df_show["P.Net"].apply(lambda x: f"{x*100:.1f}%")
            df_show["P.Pos"]  = df_show["P.Pos"].apply(lambda x: f"{x*100:.1f}%")
            df_show = df_show.drop(columns=["processed_text"], errors="ignore")
            st.dataframe(df_show, width="stretch", hide_index=True)

            # Hapus per ID
            st.markdown(f'<div class="slabel">🗑️ Hapus Data per ID</div>', unsafe_allow_html=True)
            col_del_id, col_del_btn = st.columns([2, 1])
            with col_del_id:
                del_id = st.number_input("Masukkan ID yang ingin dihapus",
                                          min_value=1, step=1, key="del_id_input")
            with col_del_btn:
                st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                if st.button("🗑️ Hapus ID Ini", key="btn_del_one"):
                    ok, msg = delete_prediction(int(del_id))
                    if ok:
                        st.markdown(f'<div class="success-box">✅ {msg}</div>', unsafe_allow_html=True)
                        st.rerun()
                    else:
                        st.markdown(f'<div class="err-box">❌ {msg}</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════
    # TAB 2 — CREATE (Tambah Manual)
    # ══════════════════════════════════════════════════════
    with tab2:
        st.markdown(f'<div class="slabel">➕ Tambah Data Klasifikasi Manual</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:.82rem;color:{T["text_muted"]};margin-bottom:20px;">'
                    f'Tambahkan data prediksi secara manual tanpa melalui model ML.</div>',
                    unsafe_allow_html=True)

        new_text  = st.text_area("Teks Ulasan", placeholder="Masukkan teks ulasan...",
                                  height=120, key="create_text")
        new_label = st.selectbox("Label Sentimen", ["Positif", "Negatif", "Netral"], key="create_label")

        st.markdown(f'<div style="font-size:.72rem;font-weight:700;color:{T["text_label"]};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px;">'
                    f'Probabilitas (total harus ≈ 1.0)</div>', unsafe_allow_html=True)
        col_pn, col_pnt, col_pp = st.columns(3)
        with col_pn:
            p_neg = st.number_input("Prob. Negatif", 0.0, 1.0, 0.1, 0.01, key="c_pneg", format="%.2f")
        with col_pnt:
            p_net = st.number_input("Prob. Netral",  0.0, 1.0, 0.1, 0.01, key="c_pnet", format="%.2f")
        with col_pp:
            p_pos = st.number_input("Prob. Positif", 0.0, 1.0, 0.8, 0.01, key="c_ppos", format="%.2f")

        total_prob = p_neg + p_net + p_pos
        if abs(total_prob - 1.0) > 0.01:
            st.markdown(f'<div style="color:#f59e0b;font-size:.8rem;margin-bottom:8px;">'
                        f'⚠️ Total probabilitas = {total_prob:.2f} (sebaiknya = 1.00)</div>',
                        unsafe_allow_html=True)

        if st.button("➕  Tambahkan Data", key="btn_create"):
            if not new_text.strip():
                st.markdown('<div class="err-box">❌ Teks ulasan tidak boleh kosong.</div>',
                            unsafe_allow_html=True)
            else:
                ok, msg = create_prediction_manual(
                    new_text.strip(), new_label, p_neg, p_net, p_pos)
                if ok:
                    st.markdown(f'<div class="success-box">✅ {msg}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="err-box">❌ {msg}</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════
    # TAB 3 — UPDATE
    # ══════════════════════════════════════════════════════
    with tab3:
        st.markdown(f'<div class="slabel">✏️ Edit Data Klasifikasi</div>', unsafe_allow_html=True)

        edit_id = st.number_input("Masukkan ID data yang ingin diedit",
                                   min_value=1, step=1, key="edit_id_input")

        col_fetch, _ = st.columns([1, 3])
        with col_fetch:
            fetch_btn = st.button("🔍 Muat Data", key="btn_fetch_edit")

        if fetch_btn:
            rec = get_prediction_by_id(int(edit_id))
            if rec:
                st.session_state["edit_record"] = rec
            else:
                st.markdown(f'<div class="err-box">❌ ID {int(edit_id)} tidak ditemukan.</div>',
                            unsafe_allow_html=True)
                st.session_state["edit_record"] = None

        rec = st.session_state.get("edit_record")
        if rec:
            st.markdown(f"""
            <div style="background:{T['bg_card2']};border:1px solid rgba(99,102,241,.2);
                 border-radius:14px;padding:16px 20px;margin:16px 0;font-size:.82rem;
                 color:{T['text_secondary']};">
              📌 Mengedit ID <b style="color:#818cf8;">{rec['id']}</b> &nbsp;·&nbsp;
              Dibuat: {rec['created_at']}
            </div>""", unsafe_allow_html=True)

            up_text  = st.text_area("Teks Ulasan", value=rec.get("input_text",""),
                                     height=120, key="edit_text")
            label_idx = ["Positif","Negatif","Netral"].index(rec.get("predicted_label","Positif")) \
                        if rec.get("predicted_label") in ["Positif","Negatif","Netral"] else 0
            up_label = st.selectbox("Label Sentimen", ["Positif","Negatif","Netral"],
                                     index=label_idx, key="edit_label")

            st.markdown(f'<div style="font-size:.72rem;font-weight:700;color:{T["text_label"]};'
                        f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px;">'
                        f'Probabilitas</div>', unsafe_allow_html=True)
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                up_pneg = st.number_input("Prob. Negatif", 0.0, 1.0,
                                           float(rec.get("probability_negatif",0)), 0.01,
                                           key="e_pneg", format="%.2f")
            with ec2:
                up_pnet = st.number_input("Prob. Netral", 0.0, 1.0,
                                           float(rec.get("probability_netral",0)), 0.01,
                                           key="e_pnet", format="%.2f")
            with ec3:
                up_ppos = st.number_input("Prob. Positif", 0.0, 1.0,
                                           float(rec.get("probability_positif",0)), 0.01,
                                           key="e_ppos", format="%.2f")

            if st.button("💾  Simpan Perubahan", key="btn_save_edit"):
                if not up_text.strip():
                    st.markdown('<div class="err-box">❌ Teks tidak boleh kosong.</div>',
                                unsafe_allow_html=True)
                else:
                    ok, msg = update_prediction(
                        rec["id"], up_text.strip(), up_label,
                        up_pneg, up_pnet, up_ppos)
                    if ok:
                        st.markdown(f'<div class="success-box">✅ {msg}</div>', unsafe_allow_html=True)
                        st.session_state["edit_record"] = None
                        st.rerun()
                    else:
                        st.markdown(f'<div class="err-box">❌ {msg}</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════
    # TAB 4 — DELETE ALL
    # ══════════════════════════════════════════════════════
    with tab4:
        st.markdown(f'<div class="slabel">🗑️ Hapus Semua Data</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:rgba(239,68,68,.08);border:1px solid rgba(239,68,68,.3);
             border-radius:14px;padding:20px 24px;margin-bottom:20px;">
          <div style="font-size:1rem;font-weight:800;color:#ef4444;margin-bottom:6px;">
            ⚠️ Zona Berbahaya
          </div>
          <div style="font-size:.84rem;color:{T['text_muted']};line-height:1.7;">
            Tindakan ini akan menghapus <b>seluruh</b> riwayat Klasifikasi secara permanen
            dan <b>tidak dapat dibatalkan</b>. Pastikan Anda sudah membuat cadangan data
            sebelum melanjutkan.
          </div>
        </div>""", unsafe_allow_html=True)

        confirm_txt = st.text_input(
            'Ketik "HAPUS SEMUA" untuk konfirmasi',
            placeholder="HAPUS SEMUA",
            key="confirm_delete_all")

        if st.button("🗑️  Hapus Seluruh Data Riwayat", key="btn_del_all"):
            if confirm_txt.strip() != "HAPUS SEMUA":
                st.markdown('<div class="err-box">❌ Konfirmasi tidak cocok. Ketik persis: HAPUS SEMUA</div>',
                            unsafe_allow_html=True)
            else:
                ok, msg = delete_all_predictions()
                if ok:
                    st.markdown(f'<div class="success-box">✅ {msg}</div>', unsafe_allow_html=True)
                    st.rerun()
                else:
                    st.markdown(f'<div class="err-box">❌ {msg}</div>', unsafe_allow_html=True)


# ROUTER
page = st.session_state["page"]
if page == "login":
    show_login()
elif page == "forgot":
    show_forgot()
elif page == "app":
    if st.session_state["logged_in"]:
        show_app()
    else:
        st.session_state["page"] = "login"; st.rerun()
elif page == "crud":
    if st.session_state["logged_in"]:
        show_crud()
    else:
        st.session_state["page"] = "login"; st.rerun()
