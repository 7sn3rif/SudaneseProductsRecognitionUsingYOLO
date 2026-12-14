import io
import os
import base64
import tempfile
import threading
import time
from datetime import datetime

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration, VideoProcessorBase

from prices_counter import (
    load_price_catalog,
    count_detected_products,
    draw_price_overlay,
    build_invoice_dataframe,
)



#webapp of the project: Sudanese Products Recognition Using YOLOv8 and Streamlit



# ---------------------------------------------------------
# 1. File Paths
# ---------------------------------------------------------
LOGO_PATH = "/home/mo/Desktop/SudaneseProductsRecognitionUsingYOLO/app/aws_logo/AWS_uofk_logo.png"
DUKANSCAN_LOGO_PATH = "/home/mo/Desktop/SudaneseProductsRecognitionUsingYOLO/app/dukan_scan_logo/DukanScan_2nd_ver.png"
PRICES_PATH = "/home/mo/Desktop/SudaneseProductsRecognitionUsingYOLO/prices_data/prices.xlsx"
ONNX_MODEL_PATH = "/home/mo/Desktop/SudaneseProductsRecognitionUsingYOLO/model/yolo26s_sudanese_product_recognition.onnx"
PT_MODEL_PATH = "/home/mo/Desktop/SudaneseProductsRecognitionUsingYOLO/model/best(1).pt"

# ---------------------------------------------------------
# 2. Page Config & AWS Community Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="DukanScan | AWS Community",
    page_icon="🛒",
    layout="wide",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600;700&display=swap');

        :root {
            /* Console surfaces -- a deep, desaturated navy stack rather than flat black */
            --ink-950: #080F17;
            --ink-900: #0C1722;
            --ink-850: #11202E;
            --ink-800: #172B3C;
            --line-700: #24405A;
            --line-600: #2F5270;

            /* Single disciplined accent, pulled straight from the AWS mark */
            --amber-500: #FF9900;
            --amber-400: #FFB84D;
            --amber-dim: rgba(255, 153, 0, 0.14);

            /* Cooler teal reserved only for "live" state -- keeps amber meaning one thing: act here */
            --mint-500: #2ED8A7;
            --mint-dim: rgba(46, 216, 167, 0.14);

            --text-100: #EAF0F6;
            --text-300: #B7C5D6;
            --text-500: #7E92A8;
            --text-700: #425A72;

            /* The one bright surface in the room -- the printed receipt */
            --paper: #FFFFFF;
            --paper-ink: #16222F;
            --paper-line: #E1E7ED;
        }

        html, body, .stApp {
            background:
                radial-gradient(ellipse 900px 420px at 18% -10%, rgba(255,153,0,0.07), transparent 60%),
                radial-gradient(ellipse 700px 500px at 100% 0%, rgba(46,216,167,0.05), transparent 55%),
                var(--ink-950);
            color: var(--text-100);
            font-family: 'IBM Plex Sans', -apple-system, sans-serif;
        }
        #MainMenu, footer { visibility: hidden; }

        h1, h2, h3, p, label, span, div { color: var(--text-100); }
        .stCaption, [data-testid="stCaptionContainer"] p { color: var(--text-500) !important; }

        /* ---------- Header ---------- */
        .aws-header {
            background: linear-gradient(135deg, var(--ink-900) 0%, var(--ink-850) 55%, var(--ink-800) 100%);
            padding: 18px 28px;
            border-radius: 14px;
            border: 1px solid var(--line-700);
            border-bottom: 1px solid var(--amber-500);
            margin-bottom: 18px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.03);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .aws-title {
            color: var(--text-100); font-size: 2.05rem; font-weight: 700; margin: 0;
            letter-spacing: 0.2px;
        }
        .aws-subtitle { color: var(--text-500); font-size: 0.88rem; font-weight: 500; margin-top: 3px; }

        /* ---------- Live status pill ---------- */
        .status-pill {
            display: inline-flex; align-items: center; gap: 9px;
            padding: 8px 16px; border-radius: 999px;
            font-size: 0.8rem; font-weight: 600;
            font-family: 'IBM Plex Mono', monospace;
        }
        .status-live {
            background: var(--mint-dim); color: var(--mint-500);
            border: 1px solid rgba(46, 216, 167, 0.45);
            box-shadow: 0 0 18px rgba(46, 216, 167, 0.18);
        }
        .status-idle {
            background: rgba(126, 146, 168, 0.08); color: var(--text-500);
            border: 1px solid var(--line-700);
        }
        .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--mint-500); }
        .status-live .dot { animation: pulse 1.4s infinite; }
        .status-idle .dot { background: var(--text-700); }
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(46,216,167,0.55); }
            70% { box-shadow: 0 0 0 9px rgba(46,216,167,0); }
            100% { box-shadow: 0 0 0 0 rgba(46,216,167,0); }
        }
        

        /* ---------- KPI readout strip ---------- */
        .kpi-row {
            display: flex; margin: 10px 0 16px 0; flex-wrap: wrap;
            background: var(--ink-900);
            border: 1px solid var(--line-700);
            border-radius: 12px;
            overflow: hidden;
        }
        .kpi-chip {
            flex: 1; min-width: 130px; padding: 12px 18px;
            border-right: 1px solid var(--line-700);
        }
        .kpi-chip:last-child { border-right: none; }
        .kpi-label {
            font-size: 0.74rem; color: var(--text-500); font-weight: 500;
            letter-spacing: 0.1px;
        }
        .kpi-value {
            font-size: 1.3rem; color: var(--text-100); font-weight: 600;
            font-family: 'IBM Plex Mono', monospace; margin-top: 2px;
        }

        /* ---------- Invoice card -- the one paper-white surface in the room ---------- */
        .invoice-card {
            background-color: var(--paper);
            border: 1px solid var(--paper-line);
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 20px 45px rgba(0,0,0,0.35), 0 2px 8px rgba(0,0,0,0.12);
        }
        .invoice-card, .invoice-card p, .invoice-card span, .invoice-card label,
        .invoice-card div:not(.total-banner) { color: var(--paper-ink); }
        .invoice-header {
            color: var(--paper-ink); font-size: 1.22rem; font-weight: 700;
            border-bottom: 2px solid var(--amber-500);
            padding-bottom: 10px; margin-bottom: 14px;
            display: flex; align-items: center; gap: 8px;
        }
        .invoice-card .stCaption, .invoice-card [data-testid="stCaptionContainer"] p {
            color: #6B7A8A !important;
        }
        .total-banner {
            background-color: var(--ink-950); color: var(--mint-500);
            padding: 14px 18px; border-radius: 10px;
            font-size: 1.3rem; font-weight: 700; text-align: right;
            font-family: 'IBM Plex Mono', monospace;
            margin-top: 12px; border: 1px solid var(--line-700);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--paper-line); border-radius: 10px; overflow: hidden;
        }

        /* ---------- Buttons ---------- */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(180deg, var(--amber-400) 0%, var(--amber-500) 100%);
            color: #1A1200; font-weight: 700; border: none; border-radius: 8px;
            padding: 0.6rem 1.1rem;
            box-shadow: 0 6px 16px rgba(255,153,0,0.28);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(255,153,0,0.4);
        }
        div.stButton > button[kind="secondary"] {
            background: var(--ink-850); color: var(--text-100);
            font-weight: 600; border: 1px solid var(--line-600); border-radius: 8px;
            padding: 0.6rem 1.1rem;
            transition: border-color 0.15s ease, color 0.15s ease;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: var(--amber-500); color: var(--amber-400);
        }

        /* Buttons rendered inside the white invoice card need dark-on-light contrast */
        .invoice-card div.stButton > button[kind="secondary"] {
            background: #F3F5F7; color: var(--paper-ink); border: 1px solid var(--paper-line);
        }
        .invoice-card div.stButton > button[kind="secondary"]:hover {
            border-color: var(--amber-500); color: #B36A00;
        }

        /* ---------- Inputs / selects / slider (dark surfaces) ---------- */
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-baseweb="input"] {
            background-color: var(--ink-850) !important;
            border-color: var(--line-700) !important;
            color: var(--text-100) !important;
        }
        div[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: var(--line-700); }
        div[data-testid="stSlider"] [role="slider"] { background-color: var(--amber-500) !important; }

        .invoice-card div[data-testid="stNumberInput"] input {
            background-color: #FFFFFF; color: var(--paper-ink); border-color: var(--paper-line);
        }

        /* ---------- Live camera video element (rendered by streamlit-webrtc) ---------- */
        video {
            border-radius: 14px !important;
            border: 1px solid var(--line-700) !important;
            box-shadow: 0 20px 45px rgba(0,0,0,0.5) !important;
        }

        /* =====================================================
           DUKANSCAN — PREMIUM INTERACTION LAYER
           Presentation only: no detection, billing, or state logic
           ===================================================== */

        /* App canvas */
        .stApp {
            background-attachment: fixed;
        }
        .main .block-container {
            max-width: 1600px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }
        .main .block-container > div {
            animation: pageEnter .55s cubic-bezier(.2,.75,.25,1) both;
        }
        @keyframes pageEnter {
            from { opacity: 0; transform: translateY(9px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        /* Refined typography and hierarchy */
        h1, h2, h3 { letter-spacing: -0.035em !important; }
        [data-testid="stMarkdownContainer"] p {
            line-height: 1.55;
        }
        .aws-title {
            font-size: clamp(2rem, 3vw, 2.55rem) !important;
            letter-spacing: -0.055em !important;
            line-height: 1.05;
        }
        .aws-brand {
            display: flex;
            align-items: center;
            min-height: 54px;
            margin-bottom: 3px;
        }
        .aws-brand img {
            display: block;
            width: auto;
            max-width: min(280px, 42vw);
            max-height: 62px;
            object-fit: contain;
            object-position: left center;
            filter: drop-shadow(0 5px 12px rgba(0,0,0,.22));
        }
        /* Keep DukanScan in its original header position. */
        .header-brand-group {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            justify-content: center;
            gap: 8px;
            min-width: 0;
        }
        .header-primary-brand {
            display: flex;
            align-items: center;
            justify-content: flex-start;
        }
        .aws-corner-brand {
            display: flex;
            align-items: center;
            justify-content: flex-start;
            margin: 0 0 14px 0;
            min-height: 150px;
        }
        .aws-corner-brand .aws-community-logo {
            height: 150px;
            max-width: 360px;
            width: auto;
            padding: 0;
        }
        .dukanscan-logo {
            display: block;
            width: auto;
            max-width: min(430px, 50vw);
            height: 100px;
            object-fit: contain;
            object-position: left center;
            filter: drop-shadow(0 4px 10px rgba(0,0,0,.25));
        }
        .header-brand-divider {
            width: 1px;
            height: 48px;
            background: rgba(183,197,214,.28);
        }
        .header-partner-brand {
            gap: 10px;
            min-height: 54px;
        }
        .aws-community-logo {
            display: block;
            width: auto;
            height: 150px;
            max-width: 360px;
            object-fit: contain;
            background: transparent;
            padding: 0;
            border-radius: 0;
            box-shadow: none;
        }
        .partner-label {
            color: var(--text-300) !important;
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .10em;
            white-space: nowrap;
        }
        .aws-logo-fallback {
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            width: 82px;
            height: 48px;
            border-radius: 8px;
            background: #FFFFFF;
            color: #232F3E !important;
            font-weight: 800;
            line-height: 1;
        }
        .aws-logo-fallback small { color: #232F3E !important; font-size: 8px; letter-spacing: .08em; }
        .header-brand-group .aws-subtitle { margin: 0; }
        .aws-subtitle {
            letter-spacing: .035em;
            text-transform: uppercase;
            font-size: .72rem !important;
        }
        .aws-header {
            position: relative;
            overflow: hidden;
            min-height: 104px;
            padding: 23px 28px;
            border-radius: 18px;
            background:
                radial-gradient(circle at 82% 0%, rgba(255,153,0,.15), transparent 34%),
                linear-gradient(120deg, #101E2C 0%, #14283A 58%, #1A3042 100%);
            border: 1px solid rgba(117,151,181,.22);
            border-bottom: 2px solid var(--amber-500);
            box-shadow: 0 18px 48px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.055);
        }
        .aws-header:after {
            content: "";
            position: absolute;
            width: 230px;
            height: 230px;
            right: 13%;
            top: -175px;
            border: 1px solid rgba(255,153,0,.18);
            border-radius: 50%;
            box-shadow: 0 0 0 22px rgba(255,153,0,.025), 0 0 0 46px rgba(255,153,0,.018);
            pointer-events: none;
        }
        .status-pill {
            position: relative;
            z-index: 1;
            backdrop-filter: blur(12px);
            padding: 9px 15px;
            letter-spacing: .055em;
        }

        /* Camera / invoice columns */
        [data-testid="stHorizontalBlock"] {
            gap: 1.35rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: rgba(83,116,145,.28) !important;
        }
        .camera-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin: 2px 0 14px;
        }
        .camera-heading-title {
            color: var(--text-100);
            font-size: .83rem;
            font-weight: 700;
            letter-spacing: .13em;
            text-transform: uppercase;
        }
        .camera-heading-sub {
            color: var(--text-500);
            font-family: 'IBM Plex Mono', monospace;
            font-size: .68rem;
            letter-spacing: .06em;
        }
        .camera-heading-mark {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            color: var(--mint-500);
            font: 600 .68rem 'IBM Plex Mono', monospace;
            letter-spacing: .08em;
            text-transform: uppercase;
        }
        .camera-heading-mark:before {
            content: "";
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--mint-500);
            box-shadow: 0 0 12px rgba(46,216,167,.65);
        }

        /* Streamlit controls */
        [data-testid="stSelectbox"] label,
        [data-testid="stSlider"] label,
        [data-testid="stNumberInput"] label {
            color: var(--text-300) !important;
            font-size: .76rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-baseweb="input"] {
            min-height: 43px;
            border-radius: 10px !important;
            background: rgba(18,35,50,.96) !important;
            border: 1px solid rgba(76,112,143,.48) !important;
            transition: border-color .2s ease, box-shadow .2s ease, transform .2s ease;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"]:focus-within {
            border-color: rgba(255,153,0,.8) !important;
            box-shadow: 0 0 0 3px rgba(255,153,0,.10) !important;
        }
        div[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
            box-shadow: 0 0 0 4px rgba(255,153,0,.14);
            border: 2px solid #FFF1D9 !important;
        }
        div[data-testid="stSlider"] [data-testid="stTickBar"] {
            background: rgba(255,255,255,.12);
        }

        /* Live video frame */
        video {
            display: block;
            width: 100%;
            max-height: 620px;
            object-fit: cover;
            background: #050B11;
            border-radius: 17px !important;
            border: 1px solid rgba(111,147,177,.35) !important;
            box-shadow: 0 22px 55px rgba(0,0,0,.38), 0 0 0 1px rgba(255,255,255,.025) !important;
            transition: border-color .25s ease, box-shadow .25s ease;
        }
        video:hover {
            border-color: rgba(255,153,0,.45) !important;
            box-shadow: 0 24px 60px rgba(0,0,0,.42), 0 0 28px rgba(255,153,0,.07) !important;
        }

        /* KPI strip — individual instrument readouts */
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            background: transparent;
            border: 0;
            overflow: visible;
            margin: 15px 0 14px;
        }
        .kpi-chip {
            position: relative;
            min-width: 0;
            padding: 15px 17px 16px;
            border: 1px solid rgba(80,117,149,.34);
            border-radius: 13px;
            background: linear-gradient(145deg, rgba(19,38,54,.98), rgba(12,25,37,.98));
            box-shadow: inset 0 1px 0 rgba(255,255,255,.035), 0 8px 22px rgba(0,0,0,.13);
            transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
        }
        .kpi-chip:hover {
            transform: translateY(-3px);
            border-color: rgba(255,153,0,.5);
            box-shadow: 0 12px 28px rgba(0,0,0,.22), 0 0 18px rgba(255,153,0,.055);
        }
        .kpi-chip:before {
            content: "";
            position: absolute;
            left: 17px;
            top: 0;
            width: 30px;
            height: 2px;
            background: var(--amber-500);
            border-radius: 0 0 3px 3px;
        }
        .kpi-chip:nth-child(2):before { background: var(--mint-500); }
        .kpi-chip:nth-child(3):before { background: #78A9FF; }
        .kpi-label {
            font-size: .68rem;
            font-weight: 600;
            letter-spacing: .12em;
            text-transform: uppercase;
        }
        .kpi-value {
            font-size: clamp(1.05rem, 1.6vw, 1.45rem);
            margin-top: 7px;
            letter-spacing: -.035em;
            white-space: nowrap;
        }

        /* Invoice panel: crisp, premium receipt surface */
        .invoice-card {
            position: relative;
            overflow: hidden;
            border-radius: 18px;
            padding: 23px;
            background:
                radial-gradient(circle at 100% 0%, rgba(255,153,0,.07), transparent 30%),
                linear-gradient(160deg, #FFFFFF 0%, #F8FAFC 100%);
            box-shadow: 0 22px 55px rgba(0,0,0,.28), inset 0 1px 0 #FFFFFF;
        }
        .invoice-header {
            font-size: 1.25rem;
            letter-spacing: -.035em;
            padding-bottom: 14px;
            border-bottom: 1px solid #E5EAF0;
        }
        .total-banner {
            position: relative;
            overflow: hidden;
            border-radius: 12px;
            padding: 17px 18px;
            background: linear-gradient(120deg, #0B1722, #172C3D);
            border: 1px solid rgba(46,216,167,.28);
            box-shadow: 0 9px 22px rgba(8,15,23,.14);
            letter-spacing: -.025em;
        }
        .total-banner:before {
            content: "";
            position: absolute;
            top: -38px;
            right: -24px;
            width: 110px;
            height: 110px;
            border: 1px solid rgba(46,216,167,.18);
            border-radius: 50%;
            box-shadow: 0 0 0 13px rgba(46,216,167,.035);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #E5EAF0;
            border-radius: 12px;
            box-shadow: 0 5px 16px rgba(18,34,47,.045);
        }
        .invoice-card [data-testid="stMarkdownContainer"] strong {
            color: #172B3C;
        }

        /* Buttons — clear hierarchy and tactile feedback */
        div.stButton > button,
        div.stDownloadButton > button {
            min-height: 43px;
            border-radius: 10px !important;
            font-size: .82rem;
            letter-spacing: .01em;
            transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease, filter .18s ease;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #FFB84D 0%, #FF9900 100%);
            box-shadow: 0 7px 20px rgba(255,153,0,.20), inset 0 1px 0 rgba(255,255,255,.35);
        }
        div.stButton > button[kind="primary"]:hover,
        div.stDownloadButton > button:hover {
            transform: translateY(-2px);
            filter: brightness(1.04);
            box-shadow: 0 11px 26px rgba(255,153,0,.30);
        }
        div.stButton > button[kind="secondary"] {
            background: linear-gradient(180deg, #1A3042, #122536);
            border: 1px solid #34536D;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
        }
        div.stButton > button[kind="secondary"]:hover {
            transform: translateY(-2px);
            border-color: var(--amber-500);
            box-shadow: 0 8px 20px rgba(0,0,0,.2);
        }
        div.stDownloadButton > button {
            color: #172B3C !important;
            background: linear-gradient(135deg, #FFE0B0, #FFB84D) !important;
            border: 0 !important;
            font-weight: 700 !important;
        }

        /* Success / empty states */
        [data-testid="stAlert"] {
            border-radius: 11px;
            border: 1px solid rgba(46,216,167,.25);
        }
        [data-testid="stCaptionContainer"] {
            margin-top: 4px;
        }
        [data-testid="stWebRtc"] {
            border-radius: 17px;
        }

        /* Smaller screens */
        @media (max-width: 900px) {
            .main .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .aws-header {
                padding: 19px;
                gap: 12px;
            }
            .aws-brand img {
                max-width: min(220px, 58vw);
                max-height: 52px;
            }
            .header-brand-group { gap: 7px; }
            .dukanscan-logo { height: 70px; max-width: 55vw; }
            .aws-corner-brand { min-height: 110px; }
            .aws-corner-brand .aws-community-logo { height: 110px; max-width: min(260px, 85vw); }
            .status-pill {
                padding: 7px 10px;
                font-size: .68rem;
            }
            .kpi-row {
                grid-template-columns: 1fr;
                gap: 8px;
            }
            .kpi-chip {
                padding: 12px 15px;
            }
            .invoice-card {
                padding: 17px;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: .01ms !important;
                animation-iteration-count: 1 !important;
                scroll-behavior: auto !important;
                transition-duration: .01ms !important;
            }
        }

    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 3. Cached Resource Loaders
# ---------------------------------------------------------
@st.cache_resource
def load_yolo_model(model_path: str):
    return YOLO(model_path, task="detect")


@st.cache_data
def get_catalog(excel_path: str):
    return load_price_catalog(excel_path)


catalog = get_catalog(PRICES_PATH)

RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


# Give each product class a consistent, easy-to-distinguish box color.
def get_class_color(class_id: int, total_classes: int = 20):
    import colorsys
    hue = (class_id * 0.618033988749895) % 1.0  # golden-ratio spacing for max contrast
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))  # BGR for OpenCV


# Process camera frames separately so detection does not interrupt the UI.
# The page reads the latest results from this processor at regular intervals.
class DetectionProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = None
        self.catalog = catalog
        self.conf = 0.45
        self.lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.last_inference_at = 0.0
        self.inference_interval = 0.2
        self.latest_boxes = []
        self.item_counts = {}
        self.total_price = 0.0
        self.inference_ms = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if self.model is None:
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        # Limit inference frequency while continuing to return camera frames.
        now = time.monotonic()
        if (
            now - self.last_inference_at >= self.inference_interval
            and self.inference_lock.acquire(blocking=False)
        ):
            try:
                now = time.monotonic()
                if now - self.last_inference_at >= self.inference_interval:
                    self.last_inference_at = now
                    t0 = time.monotonic()
                    results = self.model.predict(
                        source=img, imgsz=320, conf=self.conf, verbose=False
                    )
                    inference_ms = int((time.monotonic() - t0) * 1000)

                    result = results[0]
                    detected_ids = [int(class_id) for class_id in result.boxes.cls.tolist()]
                    item_counts, total_price = count_detected_products(
                        detected_ids, self.catalog
                    )
                    boxes = result.boxes
                    latest_boxes = [
                        (int(class_id), float(confidence), tuple(map(int, xyxy)))
                        for class_id, confidence, xyxy in zip(
                            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
                        )
                    ]

                    with self.lock:
                        self.item_counts = item_counts
                        self.total_price = total_price
                        self.inference_ms = inference_ms
                        self.latest_boxes = latest_boxes
            finally:
                self.inference_lock.release()

        # Reuse the latest detections to keep the camera preview responsive.
        with self.lock:
            latest_boxes = list(self.latest_boxes)
            total_price = self.total_price
            item_count = sum(self.item_counts.values())

        for class_id, confidence, (x1, y1, x2, y2) in latest_boxes:
            box_color = get_class_color(class_id)
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)
            label = f"{self.model.names.get(class_id, class_id)} {confidence:.2f}"
            cv2.putText(
                img, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, box_color, 2, cv2.LINE_AA,
            )
        annotated_bgr = draw_price_overlay(img, total_price, item_count)

        return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")


# ---------------------------------------------------------
# 4b. Uploaded image / video detection helpers
# ---------------------------------------------------------
def run_detection(model, img_bgr, conf):
    result = model.predict(source=img_bgr, imgsz=320, conf=conf, verbose=False)[0]
    boxes = result.boxes
    detected_ids = [int(c) for c in boxes.cls.tolist()]
    item_counts, total_price = count_detected_products(detected_ids, catalog)
    box_list = [
        (int(c), float(p), tuple(map(int, xyxy)))
        for c, p, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
    ]
    return box_list, item_counts, total_price


def annotate(img_bgr, model, box_list, total_price, item_count):
    for class_id, confidence, (x1, y1, x2, y2) in box_list:
        color = get_class_color(class_id)
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        label = f"{model.names.get(class_id, class_id)} {confidence:.2f}"
        cv2.putText(
            img_bgr, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA,
        )
    return draw_price_overlay(img_bgr, total_price, item_count)


def process_uploaded_image(model, file_bytes, conf):
    pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    box_list, item_counts, total = run_detection(model, img_bgr, conf)
    annotated = annotate(img_bgr, model, box_list, total, sum(item_counts.values()))
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), item_counts


def process_uploaded_video(model, file_bytes, suffix, conf, preview_slot, on_update):
    """Annotate a video. Final counts = the highest per-product count seen in any one frame,
    so the same item visible in many frames is not counted many times."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        in_path = tmp.name

    cap = cv2.VideoCapture(in_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2

    out_path, container, stream = None, None, None
    try:
        out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        container = av.open(out_path, "w")
        stream = container.add_stream("libx264", rate=max(1, int(round(fps))))
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    except Exception:
        container, stream, out_path = None, None, None  # fall back to preview-only

    stride = max(1, int(round(fps / 8)))  # run the model ~8 times per second of video
    progress = st.progress(0.0, text="Analysing video…")
    peak, box_list, item_counts, total = {}, [], {}, 0.0
    last_annotated, idx = None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = np.ascontiguousarray(cv2.resize(frame, (w, h)))
        if idx % stride == 0:
            box_list, item_counts, total = run_detection(model, frame, conf)
            for pid, q in item_counts.items():
                peak[pid] = max(peak.get(pid, 0), q)
        annotated = annotate(frame, model, box_list, total, sum(item_counts.values()))
        last_annotated = annotated

        if stream is not None:
            for packet in stream.encode(av.VideoFrame.from_ndarray(annotated, format="bgr24")):
                container.mux(packet)

        if idx % (stride * 2) == 0:
            preview_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            on_update(dict(peak))
            if n_frames:
                progress.progress(min(idx / n_frames, 1.0), text="Analysing video…")
        idx += 1

    cap.release()
    if container is not None:
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    progress.empty()
    os.remove(in_path)

    last_rgb = cv2.cvtColor(last_annotated, cv2.COLOR_BGR2RGB) if last_annotated is not None else None
    return out_path, last_rgb, peak


# ---------------------------------------------------------
# 5. Session State Initialization
# ---------------------------------------------------------
defaults = {
    "detected_counts": {},
    "invoice_counts": {},
    "mode": "scanning",            # "scanning" | "checkout" | "editing" | "accepted"
    "last_inference_ms": 0,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ---------------------------------------------------------
# 6. Header
# ---------------------------------------------------------
header_slot = st.empty()

# Embed BOTH brand marks as base64 so they render reliably in the browser.
# The AWS logo is intentionally displayed in the top header, not hidden in the page.
def _load_logo_data(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as logo_file:
        return base64.b64encode(logo_file.read()).decode("utf-8")


DUKANSCAN_LOGO_DATA = _load_logo_data(DUKANSCAN_LOGO_PATH)
AWS_LOGO_DATA = _load_logo_data(LOGO_PATH)


def render_header(is_live: bool):
    pill_class = "status-live" if is_live else "status-idle"
    pill_text = "LIVE SCANNING" if is_live else "CAMERA IDLE"
    aws_logo_html = (
        f'<img class="aws-community-logo" src="data:image/png;base64,{AWS_LOGO_DATA}" alt="AWS Community Logo" style="height: 150px; max-width: 360px; width: auto; object-fit: contain; background: transparent;" />'
        if AWS_LOGO_DATA else '<div class="aws-logo-fallback">AWS<br><small>COMMUNITY</small></div>'
    )
    dukanscan_logo_html = (
        f'<img class="dukanscan-logo" src="data:image/png;base64,{DUKANSCAN_LOGO_DATA}" alt="DukanScan Logo" />'
        if DUKANSCAN_LOGO_DATA else '<div class="aws-title">DukanScan</div>'
    )
    header_slot.markdown(
        f"""
        <div class="aws-corner-brand">{aws_logo_html}</div>
        <div class="aws-header">
            <div class="header-brand-group">
                <div class="header-primary-brand">{dukanscan_logo_html}</div>
                <div class="aws-subtitle">AI-POWERED SMART CHECKOUT&nbsp; • &nbsp;AWS UofK</div>
            </div>
            <div class="status-pill {pill_class}"><span class="dot"></span>{pill_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


render_header(is_live=False)  # updated again below once we know webrtc_ctx state

# ---------------------------------------------------------
# 7. Main Split Layout
# ---------------------------------------------------------
cam_col, inv_col = st.columns([1.65, 1.0], gap="large")

with inv_col:
    st.markdown('<div class="invoice-card">', unsafe_allow_html=True)
    st.markdown('<div class="invoice-header">🧾 DukanScan Invoice</div>', unsafe_allow_html=True)
    invoice_slot = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)


def render_invoice_panel(container):
    with container.container():
        if st.session_state.mode == "editing":
            st.caption("Adjust quantities or add any of the 10 products before accepting:")
            edited_counts = {}

            for pid in sorted(catalog.keys()):
                prod_name = catalog[pid]["name"]
                unit_price = catalog[pid]["price"]
                current_qty = int(st.session_state.invoice_counts.get(pid, 0))

                row_c1, row_c2 = st.columns([2.2, 1.0], vertical_alignment="center")
                with row_c1:
                    st.markdown(f"**{pid}. {prod_name}**  \n`{unit_price:,.0f} SDG`")
                with row_c2:
                    new_qty = st.number_input(
                        label=f"qty_{pid}", min_value=0, max_value=100,
                        value=current_qty, step=1,
                        key=f"input_qty_{pid}", label_visibility="collapsed",
                    )
                if new_qty > 0:
                    edited_counts[pid] = int(new_qty)

            _, preview_total = count_detected_products(
                [pid for pid, q in edited_counts.items() for _ in range(q)], catalog
            )
            st.markdown(f'<div class="total-banner">Total: {preview_total:,.0f} SDG</div>', unsafe_allow_html=True)
            st.write("")

            save_c1, save_c2 = st.columns(2)
            with save_c1:
                if st.button("✅ Accept Invoice", key="accept_edited_btn", type="primary", use_container_width=True):
                    st.session_state.invoice_counts = edited_counts
                    st.session_state.mode = "accepted"
                    st.rerun()
            with save_c2:
                if st.button("↩ Cancel", key="cancel_edit_btn", type="secondary", use_container_width=True):
                    st.session_state.mode = "checkout"
                    st.rerun()

        else:
            invoice_df, grand_total = build_invoice_dataframe(st.session_state.invoice_counts, catalog)

            if invoice_df.empty:
                st.write("No items detected yet.")
                if st.button("➕ Manual Entry (10 Products)", key="manual_entry_btn", type="secondary", use_container_width=True):
                    st.session_state.mode = "editing"
                    st.rerun()
            else:
                st.dataframe(
                    invoice_df[["Product", "Qty", "Subtotal (SDG)"]],
                    hide_index=True, use_container_width=True,
                )
                st.markdown(f'<div class="total-banner">Total: {grand_total:,.0f} SDG</div>', unsafe_allow_html=True)
                st.write("")

                if st.session_state.mode == "checkout":
                    acc_c1, acc_c2 = st.columns(2)
                    with acc_c1:
                        if st.button("✅ Accept & Finalize", key="accept_checkout_btn", type="primary", use_container_width=True):
                            st.session_state.mode = "accepted"
                            st.rerun()
                    with acc_c2:
                        if st.button("✏️ Edit Items", key="edit_from_checkout_btn", type="secondary", use_container_width=True):
                            st.session_state.mode = "editing"
                            st.rerun()

                elif st.session_state.mode == "accepted":
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.success(f"Invoice Accepted • {timestamp}")

                    receipt_lines = [
                        "====================================",
                        "       DUKANSCAN - AWS COMMUNITY    ",
                        f"       Date: {timestamp}    ",
                        "====================================",
                    ]
                    for _, r in invoice_df.iterrows():
                        receipt_lines.append(f"{r['Product']} x{r['Qty']}  ->  {r['Subtotal (SDG)']} SDG")
                    receipt_lines.append("------------------------------------")
                    receipt_lines.append(f"GRAND TOTAL: {grand_total:,.0f} SDG")
                    receipt_lines.append("====================================")
                    receipt_str = "\n".join(receipt_lines)

                    st.download_button(
                        label="📥 Download Receipt (.txt)", data=receipt_str,
                        file_name=f"dukanscan_invoice_{datetime.now().strftime('%H%M%S')}.txt",
                        mime="text/plain", key="download_receipt_btn", use_container_width=True,
                    )

                    if st.button("🔄 New Scan / Reset", key="reset_scan_btn", type="secondary", use_container_width=True):
                        st.session_state.detected_counts = {}
                        st.session_state.invoice_counts = {}
                        st.session_state.mode = "scanning"
                        st.rerun()


render_invoice_panel(invoice_slot)

# ---------------------------------------------------------
# 8. Left-Side Camera: WebRTC Stream + Controls + Polling Fragment
# ---------------------------------------------------------
with cam_col:
    st.markdown(
        """
        <div class="camera-heading">
            <div>
                <div class="camera-heading-title">Live product detection</div>
                <div class="camera-heading-sub">AI VISION SYSTEM &nbsp;·&nbsp; REAL-TIME ANALYSIS</div>
            </div>
            <div class="camera-heading-mark">Camera module</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ctrl_c3, ctrl_c4 = st.columns([1.3, 1.3])
    with ctrl_c3:
        model_choice = st.selectbox(
            "Model Format", options=["ONNX (Fast CPU)", "PyTorch (.pt)"], label_visibility="collapsed",
        )
    with ctrl_c4:
        conf_threshold = st.slider(
            "Confidence", min_value=0.20, max_value=0.90, value=0.45, step=0.05,
            label_visibility="collapsed", help="Detection Confidence Threshold",
        )

    selected_model_path = ONNX_MODEL_PATH if model_choice.startswith("ONNX") else PT_MODEL_PATH
    model = load_yolo_model(selected_model_path)

    # NEW: input source selector (live camera / uploaded image / uploaded video)
    source_mode = st.radio(
        "Input source",
        ["📷 Live Camera", "🖼️ Upload Image", "🎞️ Upload Video"],
        horizontal=True, label_visibility="collapsed", key="source_mode",
    )

    webrtc_ctx = None
    uploaded = None

    if source_mode == "📷 Live Camera":
        st.caption("Use the player's own Start/Stop control below to open or release the camera.")

        webrtc_ctx = webrtc_streamer(
            key="dukanscan-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=DetectionProcessor,
            media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
            async_processing=True,
        )

        # Keep the running processor up to date with the selected model and threshold.
        if webrtc_ctx.video_processor:
            webrtc_ctx.video_processor.model = model
            webrtc_ctx.video_processor.conf = conf_threshold

    elif source_mode == "🖼️ Upload Image":
        st.caption("Upload a photo of the products to detect and price them.")
        uploaded = st.file_uploader(
            "Upload image", type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed", key="upload_image",
        )
    else:
        st.caption("Upload a video; products are detected frame by frame and the invoice uses the highest count seen.")
        uploaded = st.file_uploader(
            "Upload video", type=["mp4", "mov", "avi", "mkv", "webm"],
            label_visibility="collapsed", key="upload_video",
        )

    render_header(is_live=bool(webrtc_ctx and webrtc_ctx.state.playing))

    media_slot = st.empty()  # annotated image / video appears here
    kpi_slot = st.empty()
    action_buttons_placeholder = st.empty()

    def render_kpis():
        items = sum(st.session_state.detected_counts.values()) if st.session_state.detected_counts else 0
        _, total = count_detected_products(
            [pid for pid, q in st.session_state.detected_counts.items() for _ in range(q)], catalog
        ) if st.session_state.detected_counts else ({}, 0)
        kpi_slot.markdown(
            f"""
            <div class="kpi-row">
                <div class="kpi-chip"><div class="kpi-label">Items Seen</div><div class="kpi-value">{items}</div></div>
                <div class="kpi-chip"><div class="kpi-label">Live Total</div><div class="kpi-value">{total:,.0f} SDG</div></div>
                <div class="kpi-chip"><div class="kpi-label">Inference</div><div class="kpi-value">{st.session_state.last_inference_ms} ms</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    def render_action_buttons():
        if st.session_state.detected_counts or st.session_state.invoice_counts:
            with action_buttons_placeholder.container():
                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("🧾 Check Out", key="btn_checkout_main", type="primary", use_container_width=True):
                        if not st.session_state.invoice_counts:
                            st.session_state.invoice_counts = st.session_state.detected_counts.copy()
                        st.session_state.mode = "checkout"
                        st.rerun()
                with btn_col2:
                    if st.button("✏️ Edit", key="btn_edit_main", type="secondary", use_container_width=True):
                        if not st.session_state.invoice_counts:
                            st.session_state.invoice_counts = st.session_state.detected_counts.copy()
                        st.session_state.mode = "editing"
                        st.rerun()
        else:
            action_buttons_placeholder.empty()

    # Run detection on an uploaded file (cached, so Accept/Edit clicks don't re-run it)
    def apply_counts(counts):
        st.session_state.detected_counts = dict(counts)
        if st.session_state.mode == "scanning":
            st.session_state.invoice_counts = dict(counts)

    if source_mode != "📷 Live Camera":
        if uploaded is not None:
            cache_key = f"{source_mode}|{uploaded.name}|{uploaded.size}|{model_choice}|{conf_threshold}"
            cached = st.session_state.get("upload_result")

            if cached is None or cached["key"] != cache_key:
                data = uploaded.getvalue()
                t0 = time.monotonic()
                if source_mode == "🖼️ Upload Image":
                    with st.spinner("Detecting products…"):
                        img_rgb, counts = process_uploaded_image(model, data, conf_threshold)
                    cached = {
                        "key": cache_key, "kind": "image", "image": img_rgb,
                        "counts": counts, "ms": int((time.monotonic() - t0) * 1000),
                    }
                else:
                    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
                    out_path, last_rgb, counts = process_uploaded_video(
                        model, data, suffix, conf_threshold, media_slot,
                        on_update=lambda c: (apply_counts(c), render_kpis()),
                    )
                    cached = {
                        "key": cache_key, "kind": "video", "video": out_path,
                        "image": last_rgb, "counts": counts,
                        "ms": int((time.monotonic() - t0) * 1000),
                    }
                st.session_state.upload_result = cached
                st.session_state.last_inference_ms = cached["ms"]

            apply_counts(cached["counts"])
            if cached["kind"] == "video" and cached["video"]:
                media_slot.video(cached["video"])
            elif cached["image"] is not None:
                media_slot.image(cached["image"], use_container_width=True)
            if not cached["counts"]:
                st.info("No products detected. Try a clearer photo or lower the confidence slider.")
        elif st.session_state.get("upload_result") is not None:
            # File removed: clear its results
            st.session_state.upload_result = None
            apply_counts({})

    # This fragment refreshes the displayed results; camera processing
    # continues in the video processor.
    @st.fragment(run_every=0.3)
    def poll_detection_state():
        if webrtc_ctx is not None and webrtc_ctx.video_processor:
            with webrtc_ctx.video_processor.lock:
                item_counts = dict(webrtc_ctx.video_processor.item_counts)
                inference_ms = webrtc_ctx.video_processor.inference_ms

            st.session_state.detected_counts = item_counts
            if st.session_state.mode == "scanning":
                st.session_state.invoice_counts = item_counts.copy()
            st.session_state.last_inference_ms = inference_ms

        render_kpis()
        render_action_buttons()

    poll_detection_state()