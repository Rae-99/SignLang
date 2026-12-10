"""
=============================================================================
ASL TO SPEECH TRANSLATION — BENTO STUDIO EDITION (STREAMLIT WEB APP)
=============================================================================
A Bento Studio Edition Streamlit dashboard for real-time American Sign
Language (ASL) detection, dynamic J/Z stroke tracking, and text-to-speech
translation, paired with a Welcome & Sign In gateway.

Reuses core classification, motion tracking, audio dispatch, and visual HUD
rendering directly from `inference_tts.py`.
=============================================================================
"""

import html
import os
import pickle
import sys
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image

import inference_tts
from inference_tts import (
    DynamicGestureTracker,
    draw_corner_bbox,
    draw_hand_skeleton,
    draw_hud,
    draw_title_bar,
    normalize_landmarks,
    print_result_callback,
    speak_async,
)


# =============================================================================
# 1. PAGE CONFIG & KEYBOARD SHORTCUT GUARD
# =============================================================================
st.set_page_config(
    page_title="SignLang — Bento Studio Edition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Prevent Streamlit's "C" clear-cache shortcut outside text inputs
st.markdown(
    """<script>
window.addEventListener("keydown", function(event) {
    const target = event.target;
    const isTextInput = target instanceof HTMLElement &&
        (target.closest("input, textarea") || target.isContentEditable);
    const isClearCacheShortcut = event.key &&
        event.key.toLowerCase() === "c" &&
        !event.ctrlKey && !event.metaKey && !event.altKey;
    if (isClearCacheShortcut && !isTextInput) {
        event.stopImmediatePropagation();
        event.preventDefault();
    }
}, true);
</script>""",
    unsafe_allow_html=True,
)


# =============================================================================
# 2. INLINE SVG ICONS & CSS INJECTION HELPERS
# =============================================================================
ICONS_SVG = {
    "sign_language": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v0"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v6"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>',
    "videocam": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5"/><rect x="2" y="6" width="14" height="12" rx="2"/></svg>',
    "videocam_off": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.66 6H14a2 2 0 0 1 2 2v2.5l5.248-3.062A.5.5 0 0 1 22 7.87v8.196"/><path d="M16 16a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h2"/><path d="m2 2 20 20"/></svg>',
    "tune": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="4" x2="14" y1="6" y2="6"/><line x1="18" x2="20" y1="6" y2="6"/><circle cx="16" cy="6" r="2"/><line x1="4" x2="6" y1="12" y2="12"/><line x1="10" x2="20" y1="12" y2="12"/><circle cx="8" cy="12" r="2"/><line x1="4" x2="14" y1="18" y2="18"/><line x1="18" x2="20" y1="18" y2="18"/><circle cx="16" cy="18" r="2"/></svg>',
    "layers": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/></svg>',
    "record_voice_over": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="23"/><line x1="8" x2="16" y1="23" y2="23"/></svg>',
    "format_quote": '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M10 7H6a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h2v2a2 2 0 0 1-2 2H5v2h1a4 4 0 0 0 4-4V7zm10 0h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h2v2a2 2 0 0 1-2 2h-1v2h1a4 4 0 0 0 4-4V7z"/></svg>',
    "verified": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "back_hand": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 11V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v0"/><path d="M14 10V4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>',
    "subtitles": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="4" width="20" height="16" rx="2"/><path d="M7 15h4"/><path d="M15 15h2"/><path d="M7 11h2"/><path d="M13 11h4"/></svg>',
    "bolt": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "add_a_photo": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg>',
}


def svg_icon(name: str, color: str = "currentColor", size: Optional[int] = None) -> str:
    svg = ICONS_SVG[name]
    if size is not None:
        svg = svg.replace('width="20"', f'width="{size}"').replace('height="20"', f'height="{size}"')
        svg = svg.replace('width="18"', f'width="{size}"').replace('height="18"', f'height="{size}"')
        svg = svg.replace('width="16"', f'width="{size}"').replace('height="16"', f'height="{size}"')
    return f'<span style="display:inline-flex;align-items:center;justify-content:center;color:{color};line-height:0;">{svg}</span>'


def inject_css(css_block: str) -> None:
    """Strip blank lines so CommonMark never splits <style> blocks into <p> tags."""
    compact = "\n".join(line.strip() for line in css_block.splitlines() if line.strip())
    st.markdown(f"<style>\n{compact}\n</style>", unsafe_allow_html=True)


BENTO_BASE_CSS = """
:root {
    --rail: #151618;
    --rail-card: #1F2124;
    --rail-border: #2C2E33;
    --rail-text: #F4F5F7;
    --rail-muted: #9CA3AF;
    --canvas: #EAECEF;
    --card: #FFFFFF;
    --card-subtle: #F4F5F7;
    --card-dark: #18191C;
    --ink: #151618;
    --ink-muted: #5A5F6B;
    --lime-accent: #D6F16E;
    --lime-hover: #C8E656;
    --lavender-accent: #B8B5FF;
    --line: #E2E4E9;
}
html, body, .stApp {
    background-color: #EAECEF !important;
    color: #151618 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stAppDeployButton"] {
    display: none !important;
}
.font-headline {
    font-family: 'Outfit', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.font-mono {
    font-family: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', ui-monospace, monospace !important;
}
/* ---------- Sidebar: Obsidian Settings Rail ---------- */
section[data-testid="stSidebar"] {
    background-color: #151618 !important;
    border-right: 1px solid #2C2E33 !important;
    color: #F4F5F7 !important;
    min-width: 296px !important;
    max-width: 320px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    background-color: #151618 !important;
    padding-top: 1.15rem !important;
    padding-left: 0.95rem !important;
    padding-right: 0.95rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
    color: #9CA3AF !important;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #F4F5F7;
}
.st-key-rail_card_system,
.st-key-rail_card_detection,
.st-key-rail_card_hud,
.st-key-rail_card_session {
    background-color: #1F2124 !important;
    border: 1px solid #2C2E33 !important;
    border-radius: 16px !important;
    padding: 14px 16px !important;
    margin-bottom: 10px !important;
}
.st-key-rail_card_tts {
    background-color: #D6F16E !important;
    border: 1px solid #C8E656 !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-top: 6px !important;
    margin-bottom: 10px !important;
    color: #151618 !important;
}
.st-key-rail_card_tts p,
.st-key-rail_card_tts label,
.st-key-rail_card_tts span:not(.tts-ready-badge) {
    color: #151618 !important;
}
.st-key-rail_card_tts .tts-ready-badge {
    background-color: #151618 !important;
    color: #D6F16E !important;
}
.st-key-rail_card_tts button {
    background-color: #151618 !important;
    color: #F4F5F7 !important;
    border: none !important;
    border-radius: 9999px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1rem !important;
}
.st-key-rail_card_tts button span,
.st-key-rail_card_tts button p {
    color: #F4F5F7 !important;
}
.st-key-rail_card_tts button:hover {
    background-color: #1F2124 !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #151618 !important;
    border: 1px solid #2C2E33 !important;
    border-radius: 12px !important;
    color: #F4F5F7 !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #9CA3AF !important;
}
.st-key-rail_card_detection [data-baseweb="slider"] > div > div {
    background-color: #3A3D45 !important;
    background-image: none !important;
    height: 5px !important;
    border-radius: 9999px !important;
}
.st-key-rail_card_detection [data-baseweb="slider"] > div > div > div:first-child {
    background-color: #D6F16E !important;
    background-image: none !important;
}
.st-key-rail_card_detection [role="slider"] {
    background-color: #D6F16E !important;
    background-image: none !important;
    border: 2px solid #151618 !important;
    box-shadow: 0 0 0 1.5px #D6F16E !important;
}
.st-key-rail_card_detection [data-baseweb="slider"] div {
    color: #D6F16E !important;
}
section[data-testid="stSidebar"] [data-baseweb="checkbox"] input:checked + div,
section[data-testid="stSidebar"] [data-baseweb="checkbox"] [aria-checked="true"] > div:first-child {
    background-color: #D6F16E !important;
    border-color: #D6F16E !important;
}
.st-key-rail_card_tts [data-baseweb="checkbox"] [aria-checked="true"] > div:first-child {
    background-color: #151618 !important;
    border-color: #151618 !important;
}
.st-key-btn_sign_out button {
    background-color: transparent !important;
    border: 1px solid #2C2E33 !important;
    color: #9CA3AF !important;
    border-radius: 9999px !important;
}
.st-key-btn_sign_out button p,
.st-key-btn_sign_out button span {
    color: #9CA3AF !important;
}
.st-key-btn_sign_out button:hover {
    border-color: #D6F16E !important;
    color: #F4F5F7 !important;
}
.st-key-btn_sign_out button:hover p,
.st-key-btn_sign_out button:hover span {
    color: #F4F5F7 !important;
}
/* ---------- Main Bento Workspace ---------- */
[data-testid="stMainBlockContainer"],
.main .block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1420px !important;
}
.bento-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 18px;
}
.bento-title {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 28px;
    line-height: 34px;
    letter-spacing: -0.4px;
    font-weight: 700;
    color: #151618;
    margin: 0;
}
.bento-subtitle {
    font-size: 14px;
    line-height: 20px;
    color: #5A5F6B;
    margin: 4px 0 0 0;
}
.status-pills-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 13px;
    border-radius: 9999px;
    background: #FFFFFF;
    color: #151618;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    font-weight: 500;
    box-shadow: 0 1px 2px rgba(21, 22, 24, 0.05);
}
.dot-lime {
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    background: #D6F16E;
    border: 1px solid #151618;
    display: inline-block;
}
.dot-lavender {
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    background: #B8B5FF;
    border: 1px solid #151618;
    display: inline-block;
}
/* Pill Navigation Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #FFFFFF !important;
    padding: 6px !important;
    border-radius: 9999px !important;
    gap: 6px !important;
    width: fit-content !important;
    max-width: 100% !important;
    flex-wrap: wrap !important;
    border: none !important;
    margin-bottom: 18px !important;
    box-shadow: 0 1px 3px rgba(21, 22, 24, 0.05) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
    background-color: transparent !important;
}
.stTabs button[role="tab"] {
    border-radius: 9999px !important;
    padding: 8px 16px !important;
    height: auto !important;
    background: transparent !important;
    color: #5A5F6B !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    border: none !important;
    white-space: nowrap !important;
}
.stTabs button[role="tab"]:hover {
    color: #151618 !important;
    background: #F4F5F7 !important;
}
.stTabs button[role="tab"][aria-selected="true"] {
    background-color: #151618 !important;
    color: #F4F5F7 !important;
}
.stTabs button[role="tab"][aria-selected="true"] p,
.stTabs button[role="tab"][aria-selected="true"] span {
    color: #F4F5F7 !important;
}
/* White & Dark Bento Containers */
.st-key-stream_bar_card,
.st-key-quick_actions_card,
.st-key-snapshot_input_card,
.st-key-desktop_hud_card,
.st-key-ref_guide_card,
.st-key-ref_tips_card {
    background-color: #FFFFFF !important;
    border-radius: 18px !important;
    padding: 18px 20px !important;
    box-shadow: 0 1px 3px rgba(21, 22, 24, 0.05) !important;
}
.st-key-stream_bar_card {
    padding: 12px 18px !important;
    margin-bottom: 14px !important;
}
.st-key-stream_bar_card label p {
    white-space: nowrap !important;
    font-weight: 600 !important;
    color: #151618 !important;
}
.st-key-snapshot_result_card {
    background-color: #18191C !important;
    color: #F4F5F7 !important;
    border-radius: 18px !important;
    padding: 20px 22px !important;
}
.st-key-snapshot_result_card p,
.st-key-snapshot_result_card span,
.st-key-snapshot_result_card h3 {
    color: #F4F5F7 !important;
}
/* Quick Action Pill Buttons */
.st-key-quick_actions_card button,
.st-key-snapshot_result_card button,
.st-key-desktop_hud_card button {
    border-radius: 9999px !important;
    font-weight: 600 !important;
    font-size: 12px !important;
    padding: 0.45rem 0.5rem !important;
    white-space: nowrap !important;
}
.st-key-btn_speak_word_wrap button,
.st-key-btn_launch_desktop_wrap button {
    background-color: #151618 !important;
    color: #F4F5F7 !important;
    border: none !important;
}
.st-key-btn_speak_word_wrap button span,
.st-key-btn_speak_word_wrap button p,
.st-key-btn_launch_desktop_wrap button span,
.st-key-btn_launch_desktop_wrap button p {
    color: #F4F5F7 !important;
}
.st-key-btn_speak_snap_wrap button {
    background-color: #D6F16E !important;
    color: #151618 !important;
    border: none !important;
}
.st-key-btn_speak_snap_wrap button span,
.st-key-btn_speak_snap_wrap button p {
    color: #151618 !important;
}
.st-key-btn_backspace_wrap button,
.st-key-btn_speak_sentence_wrap button,
.st-key-btn_clear_word_wrap button {
    background-color: #F4F5F7 !important;
    color: #151618 !important;
    border: 1px solid #E2E4E9 !important;
}
.st-key-btn_backspace_wrap button span,
.st-key-btn_backspace_wrap button p,
.st-key-btn_speak_sentence_wrap button span,
.st-key-btn_speak_sentence_wrap button p,
.st-key-btn_clear_word_wrap button span,
.st-key-btn_clear_word_wrap button p {
    color: #151618 !important;
}
.st-key-btn_backspace_wrap button:hover,
.st-key-btn_speak_sentence_wrap button:hover,
.st-key-btn_clear_word_wrap button:hover {
    background-color: #E2E4E9 !important;
}
.st-key-btn_outline_wrap button {
    background-color: transparent !important;
    color: #5A5F6B !important;
    border: 1px solid #E2E4E9 !important;
}
.st-key-btn_outline_wrap button span,
.st-key-btn_outline_wrap button p {
    color: #5A5F6B !important;
}
.st-key-btn_outline_wrap button:hover {
    color: #151618 !important;
    background-color: #F4F5F7 !important;
}
/* Custom Bento HTML Cards */
.bento-dark-telemetry {
    background: #18191C;
    color: #F4F5F7;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 14px;
}
.bento-white-card {
    background: #FFFFFF;
    color: #151618;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(21, 22, 24, 0.05);
}
.bento-idle-camera {
    background: #FFFFFF;
    border-radius: 18px;
    padding: 56px 28px;
    min-height: 410px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 12px;
    box-shadow: 0 1px 3px rgba(21, 22, 24, 0.05);
}
.bento-subcard {
    background: #F4F5F7;
    border-radius: 12px;
    padding: 13px 15px;
}
.card-hdr-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 14px;
}
.card-hdr-left {
    display: flex;
    align-items: center;
    gap: 9px;
}
.icon-circle-dark {
    width: 30px;
    height: 30px;
    border-radius: 9999px;
    background: #1F2124;
    color: #D6F16E;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.icon-circle-light {
    width: 30px;
    height: 30px;
    border-radius: 9999px;
    background: #F4F5F7;
    color: #151618;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.lime-pill {
    padding: 3px 10px;
    border-radius: 9999px;
    background: #D6F16E;
    color: #151618;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 600;
}
.lavender-pill {
    padding: 3px 10px;
    border-radius: 9999px;
    background: #B8B5FF;
    color: #151618;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 600;
}
.progress-track-dark {
    width: 100%;
    height: 10px;
    border-radius: 9999px;
    background: #1F2124;
    overflow: hidden;
    margin-bottom: 8px;
}
.progress-fill-lime {
    height: 100%;
    background: #D6F16E;
    border-radius: 9999px;
    transition: width 0.08s linear;
}
/* Expander styled as Bento card */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: none !important;
    border-radius: 18px !important;
    box-shadow: 0 1px 3px rgba(21, 22, 24, 0.05) !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] details summary {
    padding: 14px 18px !important;
    font-weight: 600 !important;
    color: #151618 !important;
}
/* Reference Cards */
.ref-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    gap: 12px;
    margin-top: 12px;
    margin-bottom: 18px;
}
.ref-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    box-shadow: 0 1px 3px rgba(21, 22, 24, 0.05);
}
.ref-card-dark {
    background: #18191C;
    color: #F4F5F7;
    border-radius: 16px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
}
.ref-card-lime {
    background: #D6F16E;
    color: #151618;
    border-radius: 16px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    grid-column: span 2;
}
[data-testid="stImage"] img {
    border-radius: 18px !important;
}

@media (max-width: 900px) {
    [data-testid="stMainBlockContainer"],
    .main .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        width: 100% !important;
    }
    .bento-header {
        align-items: flex-start !important;
    }
    .status-pills-row {
        width: 100% !important;
    }
}
"""

LOGIN_PAGE_CSS = """
section[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}
[data-testid="stMainBlockContainer"],
.main .block-container {
    padding: 0 !important;
    max-width: 100% !important;
}
.st-key-login_shell {
    padding: 1.5rem 2rem !important;
    background-color: #EAECEF !important;
    min-height: 100vh !important;
}
.st-key-login_obsidian_col {
    background-color: #151618 !important;
    color: #F4F5F7 !important;
    border-radius: 24px !important;
    padding: 2.25rem 2.25rem !important;
    min-height: calc(100vh - 3rem) !important;
    box-shadow: 0 12px 32px rgba(21, 22, 24, 0.14) !important;
}
.st-key-login_obsidian_col h1,
.st-key-login_obsidian_col p,
.st-key-login_obsidian_col span {
    color: #F4F5F7;
}
.st-key-login_quote_card {
    background-color: #1F2124 !important;
    border: 1px solid #2C2E33 !important;
    border-radius: 18px !important;
    padding: 22px !important;
    margin-top: 16px !important;
    margin-bottom: 14px !important;
}
.st-key-login_quote_card p,
.st-key-login_quote_card span {
    color: #F4F5F7 !important;
}
.st-key-next_quote_btn_wrap button {
    background: transparent !important;
    border: 1px solid #2C2E33 !important;
    color: #D6F16E !important;
    border-radius: 9999px !important;
    padding: 4px 12px !important;
    font-size: 12px !important;
}
.st-key-next_quote_btn_wrap button span,
.st-key-next_quote_btn_wrap button p {
    color: #D6F16E !important;
}
.st-key-next_quote_btn_wrap button:hover {
    border-color: #D6F16E !important;
    background: rgba(214, 241, 110, 0.08) !important;
}
.st-key-login_card_box {
    background-color: #FFFFFF !important;
    border-radius: 20px !important;
    padding: 32px !important;
    max-width: 460px !important;
    width: 100% !important;
    margin: auto !important;
    box-shadow: 0 12px 32px rgba(21, 22, 24, 0.08) !important;
}
.st-key-login_card_box label,
.st-key-login_card_box label p,
.st-key-login_card_box label span {
    color: #151618 !important;
}
.st-key-login_card_box [data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
}
.st-key-login_card_box input {
    background-color: #F4F5F7 !important;
    border-radius: 12px !important;
    color: #151618 !important;
}
.st-key-login_card_box [data-testid="stFormSubmitButton"] button {
    background-color: #151618 !important;
    color: #F4F5F7 !important;
    border: none !important;
    border-radius: 9999px !important;
    padding: 0.65rem 1.25rem !important;
    font-weight: 600 !important;
}
.st-key-login_card_box [data-testid="stFormSubmitButton"] button span,
.st-key-login_card_box [data-testid="stFormSubmitButton"] button p {
    color: #F4F5F7 !important;
}
.st-key-login_card_box [data-testid="stFormSubmitButton"] button:hover {
    background-color: #1F2124 !important;
}
.st-key-btn_demo_wrap button {
    background-color: #F4F5F7 !important;
    color: #151618 !important;
    border: 1px solid #E2E4E9 !important;
    border-radius: 9999px !important;
    padding: 0.6rem 1.25rem !important;
    font-weight: 600 !important;
}
.st-key-btn_demo_wrap button span,
.st-key-btn_demo_wrap button p {
    color: #151618 !important;
}
.st-key-btn_demo_wrap button:hover {
    background-color: #E2E4E9 !important;
}

@media (max-width: 900px) {
    .st-key-login_shell {
        padding: 1rem !important;
    }
    .st-key-login_obsidian_col {
        min-height: auto !important;
        padding: 1.5rem !important;
    }
    .st-key-login_card_box {
        padding: 1.5rem !important;
    }
    [data-testid="stMainBlockContainer"],
    .main .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        width: 100% !important;
    }
}
"""

inject_css(BENTO_BASE_CSS)


# =============================================================================
# 3. CACHED MODELS, CAMERA & HELPERS
# =============================================================================
@st.cache_resource(show_spinner="Loading ASL Classifier Model...")
def load_classifier(model_path: str = "asl_model.p"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found in project directory.")
    with open(model_path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner="Initializing MediaPipe Hand Landmarker Task...")
def get_task_path(task_path: str = "hand_landmarker.task"):
    if not os.path.exists(task_path):
        raise FileNotFoundError(f"MediaPipe task asset '{task_path}' not found.")
    return task_path


def open_robust_camera(selected_choice):
    """Open the webcam using platform-appropriate OpenCV backends with warmup frames."""
    if sys.platform == "win32":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]

    if selected_choice == "Auto Detect":
        candidates = [0, 1, 2] if sys.platform != "win32" else [1, 0, 2]
    else:
        preferred = int(selected_choice)
        candidates = [preferred] + [i for i in [1, 0, 2] if i != preferred]

    for idx in candidates:
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                for _ in range(5):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        return cap, idx
                cap.release()
            except Exception:
                pass
    return None, None


def estimate_confidence(classifier, features: np.ndarray) -> Optional[int]:
    """Compute a smooth 0-100 confidence estimate from SVC decision scores."""
    try:
        if hasattr(classifier, "predict_proba"):
            return int(round(float(np.max(classifier.predict_proba(features)[0])) * 100))
        if hasattr(classifier, "decision_function"):
            scores = classifier.decision_function(features)[0]
            exps = np.exp((scores - np.max(scores)) * 0.65)
            probs = exps / np.sum(exps)
            return int(round(float(np.max(probs)) * 100))
    except Exception:
        pass
    return None


def describe_sign_type(label: str) -> str:
    if label in ("J", "Z"):
        return "Dynamic motion stroke"
    if label == "space":
        return "Word commit gesture"
    if label:
        return "Static handshape"
    return "Waiting for hand"


def render_telemetry_html(
    detected_char: str,
    progress_ratio: float,
    confidence: Optional[int],
    hand_tracked: bool,
    flash_label: Optional[str] = None,
    flash_ratio: float = 0.0,
) -> str:
    """Build the dark telemetry Bento card HTML."""
    pct = int(round(min(1.0, max(0.0, progress_ratio)) * 100))
    is_flashing = flash_label is not None and flash_ratio > 0.0
    shown_char = flash_label if is_flashing else (detected_char or "–")
    shown_char_safe = html.escape("␣" if shown_char == "space" else shown_char)

    if is_flashing:
        badge_text = "MOTION COMMIT"
        sub_label = "Dynamic J/Z stroke"
        status_line = f"Committed '{html.escape(flash_label)}' via motion stroke"
        bar_pct = 100
        pct_display = "100%"
    elif hand_tracked and detected_char:
        badge_text = f"{confidence}% CONF" if confidence is not None else "TRACKING"
        sub_label = describe_sign_type(detected_char)
        label_pretty = "space" if detected_char == "space" else detected_char
        status_line = (
            f"Registered '{html.escape(label_pretty)}'"
            if pct >= 100
            else f"Registering '{html.escape(label_pretty)}' ({pct}%)…"
        )
        bar_pct = pct
        pct_display = f"{pct}%"
    elif hand_tracked:
        badge_text = "HAND TRACKED"
        sub_label = "Analyzing motion / pose"
        status_line = "Hold static handshape steady…"
        bar_pct = 0
        pct_display = "0%"
    else:
        badge_text = "IDLE"
        sub_label = "Waiting for hand"
        status_line = "Ready for hand sign…"
        bar_pct = 0
        pct_display = "0%"

    return f"""<div class="bento-dark-telemetry">
<div class="card-hdr-row">
<div class="card-hdr-left">
<div class="icon-circle-dark">{svg_icon("back_hand", "#D6F16E", 16)}</div>
<span style="font-size:14px;font-weight:600;color:#F4F5F7;">Current Detected Sign</span>
</div>
<span class="lime-pill">{badge_text}</span>
</div>
<div style="display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:14px;">
<div style="display:flex;align-items:center;gap:14px;">
<span class="font-headline" style="font-size:48px;line-height:52px;font-weight:700;color:#D6F16E;">{shown_char_safe}</span>
<div style="display:flex;flex-direction:column;">
<span style="font-size:14px;font-weight:500;color:#F4F5F7;">{sub_label}</span>
<span style="font-size:12px;color:#9CA3AF;">MediaPipe 21-pt</span>
</div>
</div>
<div style="text-align:right;">
<span class="font-mono" style="font-size:20px;line-height:28px;font-weight:600;color:#B8B5FF;">{pct_display}</span>
<span style="display:block;font-size:12px;color:#9CA3AF;">Hold progress</span>
</div>
</div>
<div>
<div class="progress-track-dark">
<div class="progress-fill-lime" style="width:{bar_pct}%;"></div>
</div>
<p class="font-mono" style="font-size:12px;color:#9CA3AF;margin:0;">{status_line}</p>
</div>
</div>"""


def render_buffer_html(current_word: str, full_sentence: list) -> str:
    """Build the white Translation Buffer Bento card HTML."""
    word_safe = html.escape(current_word) if current_word else "…"
    sentence_joined = " ".join(full_sentence)
    sentence_safe = html.escape(sentence_joined) if sentence_joined else "…"

    return f"""<div class="bento-white-card">
<div class="card-hdr-row">
<div class="card-hdr-left">
<div class="icon-circle-light">{svg_icon("subtitles", "#151618", 16)}</div>
<span style="font-size:14px;font-weight:600;color:#151618;">Translation Buffer</span>
</div>
<span class="font-mono" style="font-size:12px;color:#5A5F6B;">LIVE BUFFER</span>
</div>
<div class="bento-subcard" style="margin-bottom:10px;">
<span style="display:block;font-size:11px;font-weight:600;letter-spacing:0.4px;text-transform:uppercase;color:#5A5F6B;margin-bottom:4px;">Current Word</span>
<p class="font-mono" style="font-size:20px;line-height:28px;font-weight:600;letter-spacing:1.2px;color:#151618;margin:0;word-break:break-word;">{word_safe}</p>
</div>
<div class="bento-subcard">
<span style="display:block;font-size:11px;font-weight:600;letter-spacing:0.4px;text-transform:uppercase;color:#5A5F6B;margin-bottom:4px;">Full Sentence</span>
<p style="font-size:14px;line-height:20px;font-weight:500;color:#151618;margin:0;word-break:break-word;">{sentence_safe}</p>
</div>
</div>"""


# =============================================================================
# 4. SESSION STATE INITIALIZATION
# =============================================================================
DEFAULTS = {
    "authenticated": False,
    "auth_user": "",
    "auth_mode": "account",
    "quote_idx": 0,
    "login_error": "",
    "current_char": "",
    "current_word": "",
    "full_sentence": [],
    "transcript_history": [],
    "tts_feedback": "",
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

WELCOME_QUOTES = [
    {
        "text": "“Kindness is a language which the deaf can hear and the blind can see.”",
        "author": "— Mark Twain",
    },
    {
        "text": "“Hands speak with a clarity that bridges every silence into shared understanding.”",
        "author": "— SignLang Studio",
    },
    {
        "text": "“The most important thing in communication is hearing what isn’t said.”",
        "author": "— Peter Drucker",
    },
]


# =============================================================================
# 5. LOAD CORE ASSETS
# =============================================================================
try:
    classifier = load_classifier("asl_model.p")
    task_asset = get_task_path("hand_landmarker.task")
    system_ready = True
    load_err = ""
except Exception as exc:
    classifier = None
    task_asset = None
    system_ready = False
    load_err = str(exc)


# =============================================================================
# 6. WELCOME & SIGN-IN PAGE
# =============================================================================
def render_login_screen():
    inject_css(LOGIN_PAGE_CSS)

    with st.container(key="login_shell"):
        col_left, col_right = st.columns([5, 7], gap="large", vertical_alignment="center")

        with col_left:
            with st.container(key="login_obsidian_col"):
                st.markdown(
                    f"""<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:24px;">
<div style="display:flex;align-items:center;gap:12px;">
<div style="width:40px;height:40px;border-radius:12px;background:#D6F16E;color:#151618;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
{svg_icon("sign_language", "#151618", 22)}
</div>
<div>
<span class="font-headline" style="font-size:18px;font-weight:600;color:#F4F5F7;display:block;line-height:1.1;">SignLang</span>
<span class="font-mono" style="font-size:12px;color:#9CA3AF;">ASL Fingerspelling</span>
</div>
</div>
<span class="font-mono" style="padding:4px 12px;border-radius:9999px;background:#1F2124;border:1px solid #2C2E33;font-size:12px;color:#D6F16E;">v2.0</span>
</div>
<div style="margin-bottom:8px;">
<span class="font-mono" style="display:inline-flex;align-items:center;gap:8px;padding:5px 12px;border-radius:9999px;background:#1F2124;border:1px solid #2C2E33;font-size:12px;color:#B8B5FF;margin-bottom:14px;">
<span style="width:8px;height:8px;border-radius:9999px;background:#D6F16E;display:inline-block;"></span>
Real-Time ASL → Audio
</span>
<h1 class="font-headline" style="font-size:42px;line-height:46px;letter-spacing:-0.6px;font-weight:700;color:#F4F5F7;margin:0 0 12px 0;">
Welcome to SignLang
</h1>
<p style="font-size:14px;line-height:22px;color:#9CA3AF;max-width:430px;margin:0;">
Every handshape carries meaning. Turn live ASL fingerspelling into clear text and natural spoken audio in real time.
</p>
</div>""",
                    unsafe_allow_html=True,
                )

                q = WELCOME_QUOTES[st.session_state.quote_idx % len(WELCOME_QUOTES)]
                with st.container(key="login_quote_card"):
                    st.markdown(
                        f"""<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:12px;">
<span style="width:32px;height:32px;border-radius:9999px;background:rgba(214,241,110,0.14);color:#D6F16E;display:inline-flex;align-items:center;justify-content:center;">
{svg_icon("format_quote", "#D6F16E", 16)}
</span>
<span class="font-mono" style="font-size:12px;color:#B8B5FF;">FINGERSPELLING STUDIO</span>
</div>
<p class="font-headline" style="font-size:18px;line-height:28px;font-weight:500;color:#F4F5F7;margin:0 0 14px 0;">
{html.escape(q["text"])}
</p>""",
                        unsafe_allow_html=True,
                    )
                    q_c1, q_c2 = st.columns([1.4, 1], vertical_alignment="center")
                    with q_c1:
                        st.markdown(
                            f'<span style="font-size:12px;color:#9CA3AF;">{html.escape(q["author"])}</span>',
                            unsafe_allow_html=True,
                        )
                    with q_c2:
                        with st.container(key="next_quote_btn_wrap"):
                            if st.button(
                                "Next quote",
                                key="btn_next_quote",
                                icon=":material/refresh:",
                                use_container_width=True,
                            ):
                                st.session_state.quote_idx = (st.session_state.quote_idx + 1) % len(WELCOME_QUOTES)
                                st.rerun()

                status_bg = "#D6F16E" if system_ready else "#FBBF24"
                status_label = "Local Models Ready" if system_ready else "Model Assets Missing"
                st.markdown(
                    f"""<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:20px;">
<div style="background:#1F2124;border:1px solid #2C2E33;border-radius:12px;padding:12px;">
<span class="font-mono" style="display:block;font-size:12px;color:#D6F16E;margin-bottom:2px;">A–I, K–Y</span>
<span style="font-size:12px;color:#9CA3AF;">Static signs</span>
</div>
<div style="background:#1F2124;border:1px solid #2C2E33;border-radius:12px;padding:12px;">
<span class="font-mono" style="display:block;font-size:12px;color:#B8B5FF;margin-bottom:2px;">J &amp; Z</span>
<span style="font-size:12px;color:#9CA3AF;">Motion strokes</span>
</div>
<div style="background:#1F2124;border:1px solid #2C2E33;border-radius:12px;padding:12px;">
<span class="font-mono" style="display:block;font-size:12px;color:#F4F5F7;margin-bottom:2px;">Space</span>
<span style="font-size:12px;color:#9CA3AF;">Speak aloud</span>
</div>
</div>
<div style="background:{status_bg};color:#151618;border-radius:16px;padding:12px 16px;display:flex;align-items:center;justify-content:space-between;gap:12px;">
<div style="display:flex;align-items:center;gap:8px;">
{svg_icon("verified", "#151618", 18)}
<span style="font-size:12px;font-weight:600;color:#151618;">{status_label}</span>
</div>
<span class="font-mono" style="font-size:12px;color:#151618;">asl_model.p · hand_landmarker.task</span>
</div>""",
                    unsafe_allow_html=True,
                )

        with col_right:
            with st.container(key="login_card_box"):
                st.markdown(
                    """<div style="margin-bottom:16px;">
<h2 class="font-headline" style="font-size:26px;line-height:32px;letter-spacing:-0.3px;font-weight:600;color:#151618;margin:0 0 6px 0;">
Sign in to Studio
</h2>
<p style="font-size:14px;line-height:20px;color:#5A5F6B;margin:0;">
Enter your account details to open your ASL translation workspace.
</p>
</div>""",
                    unsafe_allow_html=True,
                )

                with st.form("login_form", border=False):
                    email_val = st.text_input(
                        "Email address",
                        placeholder="you@example.com",
                    )
                    password_val = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                    )
                    submitted = st.form_submit_button(
                        "Launch SignLang Studio",
                        type="primary",
                        use_container_width=True,
                        icon=":material/arrow_forward:",
                    )

                if submitted:
                    clean_email = email_val.strip()
                    if not clean_email or "@" not in clean_email:
                        st.session_state.login_error = "Please enter a valid email address."
                    elif not password_val.strip():
                        st.session_state.login_error = "Please enter your password."
                    else:
                        st.session_state.login_error = ""
                        st.session_state.authenticated = True
                        st.session_state.auth_user = clean_email
                        st.session_state.auth_mode = "account"
                        st.rerun()

                if st.session_state.login_error:
                    st.error(st.session_state.login_error, icon="⚠️")

                st.markdown(
                    """<div style="display:flex;align-items:center;gap:12px;margin:14px 0;">
<div style="flex:1;height:1px;background:#E2E4E9;"></div>
<span style="font-size:12px;color:#5A5F6B;">or run locally</span>
<div style="flex:1;height:1px;background:#E2E4E9;"></div>
</div>""",
                    unsafe_allow_html=True,
                )

                with st.container(key="btn_demo_wrap"):
                    if st.button(
                        "Continue in Local Demo Mode",
                        key="btn_demo_login",
                        use_container_width=True,
                        icon=":material/videocam:",
                    ):
                        st.session_state.login_error = ""
                        st.session_state.authenticated = True
                        st.session_state.auth_user = "Local Demo Mode"
                        st.session_state.auth_mode = "demo"
                        st.rerun()

                st.markdown(
                    '<p style="font-size:12px;color:#5A5F6B;margin:12px 0 0 0;text-align:center;">Local workstation access · Use any email or Local Demo Mode</p>',
                    unsafe_allow_html=True,
                )


# =============================================================================
# 7. MAIN BENTO STUDIO WORKSPACE
# =============================================================================
ASL_STATIC_DESCRIPTIONS = {
    "A": "Closed fist, thumb at side",
    "B": "4 fingers up, thumb tucked",
    "C": "Curved C handshape",
    "D": "Index up, thumb & fingers O",
    "E": "Fingers curled onto thumb",
    "F": "Thumb & index circle, 3 up",
    "G": "Index & thumb horizontal",
    "H": "Index & middle horizontal",
    "I": "Pinky extended straight up",
    "K": "Index & middle V, thumb mid",
    "L": "Index up, thumb out (L)",
    "M": "Thumb under 3 fingers",
    "N": "Thumb under 2 fingers",
    "O": "All fingertips touch thumb",
    "P": "K shape angled downward",
    "Q": "G shape angled downward",
    "R": "Index & middle crossed",
    "S": "Closed fist, thumb over front",
    "T": "Thumb tucked under index",
    "U": "Index & middle together up",
    "V": "Index & middle spread (V)",
    "W": "3 fingers spread up (W)",
    "X": "Index bent into hook",
    "Y": "Thumb & pinky extended",
}


def render_studio_screen():
    # -------------------------------------------------------------------------
    # A. LEFT OBSIDIAN SETTINGS RAIL
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            f"""<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding:2px 2px 14px 2px;">
<div style="display:flex;align-items:center;gap:10px;">
<div style="width:36px;height:36px;border-radius:12px;background:#D6F16E;color:#151618;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
{svg_icon("sign_language", "#151618", 20)}
</div>
<div>
<span class="font-headline" style="font-size:18px;font-weight:600;color:#F4F5F7;display:block;line-height:1.1;">SignLang</span>
<span class="font-mono" style="font-size:11px;color:#9CA3AF;">ASL Fingerspelling</span>
</div>
</div>
<span class="font-mono" style="padding:2px 10px;border-radius:9999px;background:#1F2124;border:1px solid #2C2E33;font-size:11px;color:#D6F16E;">v2.0</span>
</div>""",
            unsafe_allow_html=True,
        )

        # Section 1: System Configuration
        with st.container(key="rail_card_system"):
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
{svg_icon("videocam", "#D6F16E", 18)}
<span style="font-size:14px;font-weight:600;color:#F4F5F7;">System Configuration</span>
</div>""",
                unsafe_allow_html=True,
            )
            camera_options = ["Auto Detect", "Camera 0", "Camera 1", "Camera 2"]
            camera_choice = st.selectbox(
                "Video Source",
                options=camera_options,
                index=0,
                help="Select camera index. Auto Detect probes available devices automatically.",
            )
            cam_idx_map = {
                "Auto Detect": "Auto Detect",
                "Camera 0": 0,
                "Camera 1": 1,
                "Camera 2": 2,
            }
            selected_camera_val = cam_idx_map[camera_choice]

        # Section 2: Detection & Timing
        with st.container(key="rail_card_detection"):
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
{svg_icon("tune", "#B8B5FF", 18)}
<span style="font-size:14px;font-weight:600;color:#F4F5F7;">Detection &amp; Timing</span>
</div>""",
                unsafe_allow_html=True,
            )
            hold_duration = st.slider(
                "Sign Hold Duration (s)",
                min_value=0.30,
                max_value=2.50,
                value=1.00,
                step=0.05,
                help="Time needed to hold a static gesture steadily before registering.",
            )
            min_detection_conf = st.slider(
                "Min Hand Detection",
                min_value=0.10,
                max_value=0.95,
                value=0.40,
                step=0.05,
            )
            min_tracking_conf = st.slider(
                "Min Hand Tracking",
                min_value=0.10,
                max_value=0.95,
                value=0.40,
                step=0.05,
            )
            dynamic_cooldown = st.slider(
                "Dynamic Cooldown (s)",
                min_value=0.40,
                max_value=3.00,
                value=1.20,
                step=0.10,
                help="Minimum delay between successive 'J' or 'Z' dynamic strokes.",
            )

        # Section 3: Visual HUD Overlays
        with st.container(key="rail_card_hud"):
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
{svg_icon("layers", "#D6F16E", 18)}
<span style="font-size:14px;font-weight:600;color:#F4F5F7;">Visual HUD Overlays</span>
</div>""",
                unsafe_allow_html=True,
            )
            show_skeleton = st.checkbox("Hand Skeleton (Neon)", value=True)
            show_bbox = st.checkbox("AR Corner Box", value=True)
            show_hud_panel = st.checkbox("In-Feed HUD Banner", value=True)
            mirror_camera = st.checkbox("Mirror Camera", value=True)

        # Section 4: Text-To-Speech Lime Card
        with st.container(key="rail_card_tts"):
            st.markdown(
                f"""<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">
<div style="display:flex;align-items:center;gap:8px;">
{svg_icon("record_voice_over", "#151618", 18)}
<span class="font-headline" style="font-size:14px;font-weight:600;color:#151618;">Text-To-Speech</span>
</div>
<span class="font-mono tts-ready-badge" style="padding:2px 8px;border-radius:9999px;background:#151618;color:#D6F16E;font-size:11px;font-weight:600;">READY</span>
</div>""",
                unsafe_allow_html=True,
            )
            voice_enabled = st.checkbox("Audio Speech Output", value=True)
            speak_letters = st.checkbox("Vocalize Letters", value=True)
            if st.button(
                "Test TTS Voice",
                key="btn_test_tts",
                use_container_width=True,
                icon=":material/graphic_eq:",
            ):
                speak_async("American Sign Language Audio Engine Active")
                st.session_state.tts_feedback = "Voice check complete"
                st.toast("Playing test audio sample...", icon="🔊")

            if st.session_state.tts_feedback:
                st.markdown(
                    f'<p class="font-mono" style="font-size:11px;text-align:center;margin:6px 0 0 0;color:#151618;">{html.escape(st.session_state.tts_feedback)}</p>',
                    unsafe_allow_html=True,
                )

        # User Session Footer Card
        with st.container(key="rail_card_session"):
            user_label = html.escape(st.session_state.auth_user or "Studio User")
            mode_badge = "DEMO" if st.session_state.auth_mode == "demo" else "SIGNED IN"
            st.markdown(
                f"""<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">
<span style="font-size:12px;color:#F4F5F7;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{user_label}</span>
<span class="font-mono" style="font-size:10px;color:#D6F16E;background:#151618;padding:2px 8px;border-radius:9999px;">{mode_badge}</span>
</div>""",
                unsafe_allow_html=True,
            )
            with st.container(key="btn_sign_out"):
                if st.button("Sign Out", key="do_sign_out", use_container_width=True, icon=":material/logout:"):
                    st.session_state.authenticated = False
                    st.session_state.tts_feedback = ""
                    st.rerun()

    # -------------------------------------------------------------------------
    # B. MAIN LIGHT BENTO WORKSPACE HEADER
    # -------------------------------------------------------------------------
    st.markdown(
        """<div class="bento-header">
<div>
<h1 class="bento-title">ASL → Audio Real-Time Translator</h1>
<p class="bento-subtitle">American Sign Language fingerspelling recognition with dynamic J/Z stroke tracking and local voice synthesis.</p>
</div>
<div class="status-pills-row" aria-label="System pipeline status">
<span class="status-pill"><span class="dot-lime"></span>SVC Active</span>
<span class="status-pill"><span class="dot-lavender"></span>MediaPipe Loaded</span>
<span class="status-pill"><span class="dot-lime"></span>J / Z Strokes</span>
</div>
</div>""",
        unsafe_allow_html=True,
    )

    if not system_ready:
        st.error(f"Failed to load project models or assets: {load_err}")
        st.stop()

    # -------------------------------------------------------------------------
    # C. PILL MODE NAVIGATION TABS
    # -------------------------------------------------------------------------
    tab_live, tab_snapshot, tab_desktop, tab_guide = st.tabs(
        [
            ":material/videocam: Live Video Translator",
            ":material/photo_camera: Snapshot Detector",
            ":material/desktop_windows: Standalone Desktop HUD",
            ":material/menu_book: ASL Gesture Reference",
        ],
        key="studio_tabs",
    )

    # =========================================================================
    # TAB 1: LIVE VIDEO TRANSLATOR
    # =========================================================================
    with tab_live:
        col_video, col_telemetry = st.columns([1.22, 1.0], gap="large")

        with col_telemetry:
            telemetry_placeholder = st.empty()
            telemetry_placeholder.markdown(
                render_telemetry_html(
                    detected_char=st.session_state.current_char,
                    progress_ratio=0.0,
                    confidence=None,
                    hand_tracked=False,
                ),
                unsafe_allow_html=True,
            )

            buffer_placeholder = st.empty()
            buffer_placeholder.markdown(
                render_buffer_html(
                    st.session_state.current_word,
                    st.session_state.full_sentence,
                ),
                unsafe_allow_html=True,
            )

            with st.container(key="quick_actions_card"):
                st.markdown(
                    f"""<div class="card-hdr-row">
<div class="card-hdr-left">
<div class="icon-circle-light">{svg_icon("bolt", "#151618", 16)}</div>
<span style="font-size:14px;font-weight:600;color:#151618;">Quick Actions</span>
</div>
</div>""",
                    unsafe_allow_html=True,
                )

                act_c1, act_c2 = st.columns(2, gap="small")
                with act_c1:
                    with st.container(key="btn_speak_word_wrap"):
                        if st.button("Speak Word", key="btn_speak_word", use_container_width=True, icon=":material/volume_up:"):
                            if st.session_state.current_word:
                                speak_async(st.session_state.current_word)
                                st.toast(f"Speaking: {st.session_state.current_word}", icon="🔊")
                            else:
                                st.toast("Current word buffer is empty.", icon="ℹ️")

                    with st.container(key="btn_backspace_wrap"):
                        if st.button("Backspace", key="btn_backspace", use_container_width=True, icon=":material/backspace:"):
                            if st.session_state.current_word:
                                st.session_state.current_word = st.session_state.current_word[:-1]
                            elif st.session_state.full_sentence:
                                last_w = st.session_state.full_sentence.pop()
                                if len(last_w) > 1:
                                    st.session_state.full_sentence.append(last_w[:-1])
                            st.rerun()

                with act_c2:
                    with st.container(key="btn_speak_sentence_wrap"):
                        if st.button("Speak Sentence", key="btn_speak_sentence", use_container_width=True, icon=":material/campaign:"):
                            if st.session_state.full_sentence:
                                full_txt = " ".join(st.session_state.full_sentence)
                                speak_async(full_txt)
                                st.toast(f"Speaking sentence: {full_txt}", icon="🔊")
                            else:
                                st.toast("Sentence buffer is empty.", icon="ℹ️")

                    with st.container(key="btn_clear_word_wrap"):
                        if st.button("Clear Word", key="btn_clear_word", use_container_width=True, icon=":material/ink_eraser:"):
                            st.session_state.current_word = ""
                            st.rerun()

                with st.container(key="btn_outline_wrap"):
                    if st.button("Clear All (Word & Sentence)", key="btn_clear_all", use_container_width=True, icon=":material/delete_sweep:"):
                        st.session_state.current_word = ""
                        st.session_state.full_sentence.clear()
                        st.rerun()

            with st.expander("Translation Transcript History", expanded=False, icon=":material/history:"):
                if st.session_state.transcript_history:
                    for item in reversed(st.session_state.transcript_history[-12:]):
                        st.markdown(
                            f"""<div style="display:flex;align-items:center;justify-content:space-between;padding:6px 0;border-bottom:1px solid #E2E4E9;font-size:12px;">
<div>
<span class="font-mono" style="background:#F4F5F7;color:#151618;padding:2px 7px;border-radius:9999px;font-size:10px;margin-right:6px;">{html.escape(item['type'])}</span>
<span style="font-weight:500;color:#151618;">{html.escape(item['content'])}</span>
</div>
<span class="font-mono" style="color:#5A5F6B;">{html.escape(item['time'])}</span>
</div>""",
                            unsafe_allow_html=True,
                        )
                    if st.button("Clear History", key="btn_clear_history", use_container_width=True):
                        st.session_state.transcript_history.clear()
                        st.rerun()
                else:
                    st.caption("No spoken or committed events yet.")

        with col_video:
            with st.container(key="stream_bar_card"):
                bar_c1, bar_c2 = st.columns([1.5, 1.0], vertical_alignment="center")
                with bar_c1:
                    live_active = st.toggle("Start Live Camera Stream", value=False, key="live_stream_toggle")
                with bar_c2:
                    st.markdown(
                        f'<p style="text-align:right;font-size:11.5px;color:#5A5F6B;margin:0;white-space:nowrap;">Hold {hold_duration:.2f}s · \'space\' commits</p>',
                        unsafe_allow_html=True,
                    )

            video_frame_placeholder = st.empty()

            if live_active:
                with st.spinner("Connecting to webcam device..."):
                    cap, _active_idx = open_robust_camera(selected_camera_val)

                if cap is None:
                    st.error(
                        f"⚠️ Could not access camera ({camera_choice}).\n\n"
                        "**Quick Fixes:**\n"
                        "1. Make sure no other browser tab or application (Zoom, Teams, Camera app) is using the webcam.\n"
                        "2. In **Snapshot Detector**, ensure the browser webcam snapshot is closed.\n"
                        "3. In the left settings rail, switch **Video Source** to **Camera 0** or **Auto Detect**."
                    )
                else:
                    base_options = python.BaseOptions(model_asset_path=task_asset)
                    options = vision.HandLandmarkerOptions(
                        base_options=base_options,
                        running_mode=vision.RunningMode.LIVE_STREAM,
                        num_hands=1,
                        min_hand_detection_confidence=min_detection_conf,
                        min_tracking_confidence=min_tracking_conf,
                        result_callback=print_result_callback,
                    )

                    gesture_tracker = DynamicGestureTracker()
                    prev_index_pt = None
                    prev_pinky_pt = None

                    current_char = ""
                    char_hold_start = 0.0
                    registered_flag = False
                    last_dynamic_commit_time = 0.0
                    flash_label = None
                    flash_started_at = 0.0
                    FLASH_DURATION = 0.45
                    consecutive_fails = 0

                    try:
                        with vision.HandLandmarker.create_from_options(options) as landmarker:
                            while live_active:
                                ret, frame = cap.read()
                                if not ret or frame is None or frame.size == 0:
                                    consecutive_fails += 1
                                    if consecutive_fails > 8:
                                        st.warning("Camera stream disconnected or frame grab failed after several attempts.")
                                        break
                                    time.sleep(0.04)
                                    continue
                                consecutive_fails = 0

                                if mirror_camera:
                                    frame = cv2.flip(frame, 1)

                                h, w, _ = frame.shape
                                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                                landmarker.detect_async(mp_image, int(time.time() * 1000))

                                detected_label = None
                                live_conf = None
                                x_coords, y_coords = [], []
                                dynamic_committed_this_frame = False

                                if inference_tts.latest_result and inference_tts.latest_result.hand_landmarks:
                                    hand_landmarks = inference_tts.latest_result.hand_landmarks[0]
                                    index_pt = (hand_landmarks[8].x, hand_landmarks[8].y)
                                    pinky_pt = (hand_landmarks[20].x, hand_landmarks[20].y)

                                    norm_features = normalize_landmarks(hand_landmarks)
                                    features = np.array(norm_features).reshape(1, -1)
                                    predicted_label = classifier.predict(features)[0]
                                    live_conf = estimate_confidence(classifier, features)

                                    dyn_label = gesture_tracker.update(index_pt, pinky_pt, prev_index_pt, prev_pinky_pt)
                                    now_ts = time.time()

                                    if dyn_label and (now_ts - last_dynamic_commit_time) > dynamic_cooldown:
                                        detected_label = dyn_label
                                        dynamic_committed_this_frame = True
                                        last_dynamic_commit_time = now_ts
                                    elif gesture_tracker.active:
                                        detected_label = None
                                    else:
                                        detected_label = predicted_label

                                    prev_index_pt = index_pt
                                    prev_pinky_pt = pinky_pt

                                    for lm in hand_landmarks:
                                        x_coords.append(int(lm.x * w))
                                        y_coords.append(int(lm.y * h))
                                else:
                                    gesture_tracker.reset()
                                    prev_index_pt = None
                                    prev_pinky_pt = None

                                now = time.time()

                                if dynamic_committed_this_frame:
                                    st.session_state.current_word += detected_label
                                    if voice_enabled and speak_letters:
                                        speak_async(detected_label)
                                    st.session_state.transcript_history.append(
                                        {
                                            "time": time.strftime("%H:%M:%S"),
                                            "type": "DYNAMIC_CHAR",
                                            "content": detected_label,
                                        }
                                    )
                                    current_char = ""
                                    registered_flag = False
                                    flash_label = detected_label
                                    flash_started_at = now
                                elif detected_label:
                                    if detected_label == current_char:
                                        if not registered_flag and (now - char_hold_start) >= hold_duration:
                                            registered_flag = True

                                            if detected_label == "space":
                                                if st.session_state.current_word:
                                                    word_committed = st.session_state.current_word
                                                    if voice_enabled:
                                                        speak_async(word_committed)
                                                    st.session_state.full_sentence.append(word_committed)
                                                    st.session_state.transcript_history.append(
                                                        {
                                                            "time": time.strftime("%H:%M:%S"),
                                                            "type": "WORD",
                                                            "content": word_committed,
                                                        }
                                                    )
                                                    st.session_state.current_word = ""
                                                else:
                                                    if st.session_state.full_sentence:
                                                        completed_sentence = " ".join(st.session_state.full_sentence)
                                                        if voice_enabled:
                                                            speak_async(completed_sentence)
                                                        st.session_state.transcript_history.append(
                                                            {
                                                                "time": time.strftime("%H:%M:%S"),
                                                                "type": "SENTENCE",
                                                                "content": completed_sentence,
                                                            }
                                                        )
                                                        st.session_state.full_sentence.clear()
                                            else:
                                                st.session_state.current_word += detected_label
                                                if voice_enabled and speak_letters:
                                                    speak_async(detected_label)
                                                st.session_state.transcript_history.append(
                                                    {
                                                        "time": time.strftime("%H:%M:%S"),
                                                        "type": "CHAR",
                                                        "content": detected_label,
                                                    }
                                                )
                                    else:
                                        current_char = detected_label
                                        char_hold_start = now
                                        registered_flag = False
                                else:
                                    current_char = ""
                                    registered_flag = False

                                st.session_state.current_char = current_char

                                progress_ratio = 0.0
                                if detected_label and registered_flag:
                                    progress_ratio = 1.0
                                elif detected_label and not registered_flag:
                                    progress_ratio = min(1.0, (now - char_hold_start) / hold_duration)

                                flash_ratio = (
                                    max(0.0, 1.0 - (now - flash_started_at) / FLASH_DURATION)
                                    if flash_label
                                    else 0.0
                                )

                                if show_hud_panel:
                                    draw_title_bar(frame, w)

                                if x_coords and y_coords:
                                    if show_skeleton:
                                        draw_hand_skeleton(frame, x_coords, y_coords)
                                    if show_bbox:
                                        pad = 25
                                        draw_corner_bbox(
                                            frame,
                                            max(0, min(x_coords) - pad),
                                            max(0, min(y_coords) - pad),
                                            min(w, max(x_coords) + pad),
                                            min(h, max(y_coords) + pad),
                                        )

                                if show_hud_panel:
                                    draw_hud(
                                        frame,
                                        w,
                                        h,
                                        current_char,
                                        st.session_state.current_word,
                                        st.session_state.full_sentence,
                                        progress_ratio,
                                        hand_tracked=bool(x_coords),
                                        flash_label=flash_label,
                                        flash_ratio=flash_ratio,
                                    )

                                display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                video_frame_placeholder.image(
                                    display_rgb,
                                    channels="RGB",
                                    use_container_width=True,
                                )

                                telemetry_placeholder.markdown(
                                    render_telemetry_html(
                                        detected_char=current_char,
                                        progress_ratio=progress_ratio,
                                        confidence=live_conf,
                                        hand_tracked=bool(x_coords),
                                        flash_label=flash_label,
                                        flash_ratio=flash_ratio,
                                    ),
                                    unsafe_allow_html=True,
                                )

                                buffer_placeholder.markdown(
                                    render_buffer_html(
                                        st.session_state.current_word,
                                        st.session_state.full_sentence,
                                    ),
                                    unsafe_allow_html=True,
                                )

                                time.sleep(0.01)
                    finally:
                        cap.release()
            else:
                video_frame_placeholder.markdown(
                    f"""<div class="bento-idle-camera">
<div style="width:52px;height:52px;border-radius:9999px;background:#F4F5F7;display:flex;align-items:center;justify-content:center;color:#151618;">
{svg_icon("videocam_off", "#151618", 24)}
</div>
<p class="font-headline" style="font-size:18px;font-weight:600;color:#151618;margin:0;">Camera stream paused</p>
<p style="font-size:13px;color:#5A5F6B;max-width:380px;margin:0;">
Toggle 'Start Live Camera Stream' above to activate real-time ASL sign detection.
</p>
</div>""",
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # TAB 2: SNAPSHOT DETECTOR
    # =========================================================================
    with tab_snapshot:
        snap_left, snap_right = st.columns([7, 5], gap="large")

        with snap_left:
            with st.container(key="snapshot_input_card"):
                st.markdown(
                    f"""<div style="display:flex;align-items:center;gap:12px;margin-bottom:12px;">
<div style="width:42px;height:42px;border-radius:9999px;background:#D6F16E;color:#151618;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
{svg_icon("add_a_photo", "#151618", 20)}
</div>
<div>
<h2 class="font-headline" style="font-size:18px;font-weight:600;color:#151618;margin:0;">Single-Frame ASL Snapshot Detector</h2>
<p style="font-size:13px;color:#5A5F6B;margin:2px 0 0 0;">Capture a still webcam frame or upload an image to run MediaPipe landmark extraction and SVC letter classification.</p>
</div>
</div>""",
                    unsafe_allow_html=True,
                )
                snap_mode = st.radio(
                    "Input Method",
                    ["Upload File", "Webcam Snapshot"],
                    horizontal=True,
                    index=0,
                    key="snap_input_mode",
                )

                img_input = None
                if snap_mode == "Webcam Snapshot":
                    st.info("Note: Browser requests direct camera access. Turn off the live stream in Tab 1 if both use the same camera.")
                    img_input = st.camera_input("Take a sign photo", key="snap_camera_input")
                else:
                    img_input = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png"], key="snap_file_uploader")

                snap_detected = None
                snap_conf = None
                snap_has_image = img_input is not None

                if img_input is not None:
                    pil_img = Image.open(img_input).convert("RGB")
                    raw_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                    base_options = python.BaseOptions(model_asset_path=task_asset)
                    img_options = vision.HandLandmarkerOptions(
                        base_options=base_options,
                        running_mode=vision.RunningMode.IMAGE,
                        num_hands=1,
                        min_hand_detection_confidence=min_detection_conf,
                        min_tracking_confidence=min_tracking_conf,
                    )

                    with vision.HandLandmarker.create_from_options(img_options) as img_landmarker:
                        rgb_snap = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
                        mp_snap = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_snap)
                        result = img_landmarker.detect(mp_snap)

                        if result and result.hand_landmarks:
                            landmarks = result.hand_landmarks[0]
                            features = np.array(normalize_landmarks(landmarks)).reshape(1, -1)
                            snap_detected = classifier.predict(features)[0]
                            snap_conf = estimate_confidence(classifier, features)

                            h_img, w_img, _ = raw_bgr.shape
                            x_pts = [int(lm.x * w_img) for lm in landmarks]
                            y_pts = [int(lm.y * h_img) for lm in landmarks]

                            draw_hand_skeleton(raw_bgr, x_pts, y_pts)
                            pad = 20
                            draw_corner_bbox(
                                raw_bgr,
                                max(0, min(x_pts) - pad),
                                max(0, min(y_pts) - pad),
                                min(w_img, max(x_pts) + pad),
                                min(h_img, max(y_pts) + pad),
                            )

                            display_snap = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
                            st.image(display_snap, caption="Detected Hand Skeleton & Boundaries", use_container_width=True)
                        else:
                            st.image(pil_img, caption="Original Image", use_container_width=True)

        with snap_right:
            with st.container(key="snapshot_result_card"):
                st.markdown(
                    '<span class="font-mono" style="font-size:11px;font-weight:600;letter-spacing:0.5px;color:#D6F16E;text-transform:uppercase;">Snapshot Classification</span>',
                    unsafe_allow_html=True,
                )

                if not snap_has_image:
                    st.markdown(
                        """<p style="font-size:14px;color:#9CA3AF;margin:12px 0 0 0;line-height:1.55;">
Static signs (A–I, K–Y) are classified in a single frame. For moving signs (J, Z), use Live Video Translator.
</p>""",
                        unsafe_allow_html=True,
                    )
                elif snap_detected is not None:
                    conf_badge = f"{snap_conf}% CONF" if snap_conf is not None else "MATCH"
                    shown_snap = html.escape("␣ SPACE" if snap_detected == "space" else snap_detected)
                    st.markdown(
                        f"""<div style="display:flex;align-items:center;justify-content:space-between;margin:14px 0;">
<div>
<span class="font-headline" style="font-size:48px;line-height:52px;font-weight:700;color:#D6F16E;">{shown_snap}</span>
<span style="display:block;font-size:13px;color:#9CA3AF;margin-top:4px;">Normalized 63-feature vector extracted</span>
</div>
<span class="lime-pill">{conf_badge}</span>
</div>""",
                        unsafe_allow_html=True,
                    )
                    with st.container(key="btn_speak_snap_wrap"):
                        if st.button("Vocalize Sign", key="btn_speak_snap", use_container_width=True, icon=":material/volume_up:"):
                            speak_async(snap_detected if snap_detected != "space" else "space")
                            st.toast(f"Spoke: {snap_detected}", icon="🔊")

                    if st.button("Append to Current Word Buffer", key="btn_add_snap", use_container_width=True, icon=":material/add:"):
                        if snap_detected != "space":
                            st.session_state.current_word += snap_detected
                        elif st.session_state.current_word:
                            st.session_state.full_sentence.append(st.session_state.current_word)
                            st.session_state.current_word = ""
                        st.toast(f"Updated buffer with '{snap_detected}'!", icon="✅")
                else:
                    st.markdown(
                        """<p style="font-size:14px;color:#FBBF24;margin:12px 0 0 0;line-height:1.55;">
No hand landmarks detected in this image. Ensure good lighting and keep your entire hand visible inside the frame.
</p>""",
                        unsafe_allow_html=True,
                    )

    # =========================================================================
    # TAB 3: STANDALONE DESKTOP HUD
    # =========================================================================
    with tab_desktop:
        with st.container(key="desktop_hud_card"):
            st.markdown(
                """<div style="margin-bottom:16px;">
<h2 class="font-headline" style="font-size:20px;font-weight:600;color:#151618;margin:0 0 4px 0;">Standalone OpenCV Desktop HUD</h2>
<p style="font-size:14px;color:#5A5F6B;margin:0;">Run the native desktop window for lowest-latency webcam capture and keyboard-driven editing.</p>
</div>
<div style="background:#18191C;color:#D6F16E;border-radius:14px;padding:14px 18px;display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;">
<code class="font-mono" style="font-size:13px;color:#D6F16E;background:transparent;">python inference_tts.py</code>
<span style="font-size:12px;color:#9CA3AF;">OpenCV + TTS</span>
</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:18px;">
<div class="bento-subcard">
<span class="font-mono" style="display:block;font-size:13px;font-weight:600;color:#151618;margin-bottom:2px;">C</span>
<span style="font-size:12px;color:#5A5F6B;">Remove last character</span>
</div>
<div class="bento-subcard">
<span class="font-mono" style="display:block;font-size:13px;font-weight:600;color:#151618;margin-bottom:2px;">Shift + C</span>
<span style="font-size:12px;color:#5A5F6B;">Clear word &amp; sentence</span>
</div>
<div class="bento-subcard">
<span class="font-mono" style="display:block;font-size:13px;font-weight:600;color:#151618;margin-bottom:2px;">Q</span>
<span style="font-size:12px;color:#5A5F6B;">Quit camera window</span>
</div>
</div>""",
                unsafe_allow_html=True,
            )

            launch_c1, launch_c2 = st.columns([1, 1.5], vertical_alignment="center")
            with launch_c1:
                st.code("python inference_tts.py", language="bash")
            with launch_c2:
                st.info(
                    "Open a terminal in the project folder, run the command above, "
                    "and keep the desktop window focused. This avoids running "
                    "OpenCV inside the Streamlit server process."
                )
                st.caption("Press Q to quit. Turn off the browser live stream first so the webcam is free.")

    # =========================================================================
    # TAB 4: ASL GESTURE REFERENCE
    # =========================================================================
    with tab_guide:
        st.markdown(
            f"""<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px;">
<div>
<h2 class="font-headline" style="font-size:20px;font-weight:600;color:#151618;margin:0 0 2px 0;">ASL Fingerspelling Reference</h2>
<p style="font-size:13px;color:#5A5F6B;margin:0;">Hold static letters steady for {hold_duration:.2f}s. Trace motion strokes for J and Z. Use space sign to commit a word.</p>
</div>
<span class="status-pill">24 Static · 2 Dynamic · Space</span>
</div>""",
            unsafe_allow_html=True,
        )

        cards_html = ['<div class="ref-grid">']
        for letter, desc in ASL_STATIC_DESCRIPTIONS.items():
            if letter == "B":
                cards_html.append(
                    f'<div class="ref-card-dark"><div style="display:flex;align-items:center;justify-content:space-between;"><span class="font-headline" style="font-size:20px;font-weight:700;color:#D6F16E;">{letter}</span><span style="font-size:11px;font-weight:600;color:#D6F16E;">Static</span></div><span style="font-size:12px;color:#9CA3AF;">{html.escape(desc)}</span></div>'
                )
            else:
                cards_html.append(
                    f'<div class="ref-card"><div style="display:flex;align-items:center;justify-content:space-between;"><span class="font-headline" style="font-size:20px;font-weight:700;color:#151618;">{letter}</span><span style="font-size:11px;font-weight:600;color:#5A5F6B;">Static</span></div><span style="font-size:12px;color:#5A5F6B;">{html.escape(desc)}</span></div>'
                )

        cards_html.append(
            '<div class="ref-card"><div style="display:flex;align-items:center;justify-content:space-between;"><span class="font-headline" style="font-size:20px;font-weight:700;color:#151618;">J</span><span class="lavender-pill">Dynamic</span></div><span style="font-size:12px;color:#5A5F6B;">Trace J hook with pinky</span></div>'
        )
        cards_html.append(
            '<div class="ref-card"><div style="display:flex;align-items:center;justify-content:space-between;"><span class="font-headline" style="font-size:20px;font-weight:700;color:#151618;">Z</span><span class="lavender-pill">Dynamic</span></div><span style="font-size:12px;color:#5A5F6B;">Trace Z zig-zag with index</span></div>'
        )
        cards_html.append(
            '<div class="ref-card-lime"><div style="display:flex;align-items:center;justify-content:space-between;"><span class="font-headline" style="font-size:20px;font-weight:700;color:#151618;">SPACE</span><span style="font-size:12px;font-weight:600;color:#151618;">Commit</span></div><span style="font-size:12px;color:#151618;">Finishes current word &amp; speaks aloud (sign again to speak sentence)</span></div>'
        )
        cards_html.append("</div>")
        st.markdown("".join(cards_html), unsafe_allow_html=True)

        g_c1, g_c2 = st.columns(2, gap="large")
        with g_c1:
            with st.container(key="ref_guide_card"):
                st.markdown(
                    """<h3 class="font-headline" style="font-size:16px;font-weight:600;color:#151618;margin:0 0 12px 0;">Finger Skeleton Color Guide</h3>
<div style="display:flex;flex-direction:column;gap:8px;font-size:13px;">
<div style="display:flex;align-items:center;gap:10px;"><span style="width:12px;height:12px;border-radius:9999px;background:#f5f5f5;border:1px solid #151618;display:inline-block;"></span><strong style="color:#151618;">Wrist</strong> <span style="color:#5A5F6B;">— Anchor coordinate (landmark 0)</span></div>
<div style="display:flex;align-items:center;gap:10px;"><span style="width:12px;height:12px;border-radius:9999px;background:#3c96eb;display:inline-block;"></span><strong style="color:#151618;">Thumb</strong> <span style="color:#5A5F6B;">— Joints 1 to 4</span></div>
<div style="display:flex;align-items:center;gap:10px;"><span style="width:12px;height:12px;border-radius:9999px;background:#28bee1;display:inline-block;"></span><strong style="color:#151618;">Index Finger</strong> <span style="color:#5A5F6B;">— Joints 5 to 8 (Tracks 'Z' motion)</span></div>
<div style="display:flex;align-items:center;gap:10px;"><span style="width:12px;height:12px;border-radius:9999px;background:#5ad28c;display:inline-block;"></span><strong style="color:#151618;">Middle Finger</strong> <span style="color:#5A5F6B;">— Joints 9 to 12</span></div>
<div style="display:flex;align-items:center;gap:10px;"><span style="width:12px;height:12px;border-radius:9999px;background:#eba046;display:inline-block;"></span><strong style="color:#151618;">Ring Finger</strong> <span style="color:#5A5F6B;">— Joints 13 to 16</span></div>
<div style="display:flex;align-items:center;gap:10px;"><span style="width:12px;height:12px;border-radius:9999px;background:#eb5aaf;display:inline-block;"></span><strong style="color:#151618;">Pinky Finger</strong> <span style="color:#5A5F6B;">— Joints 17 to 20 (Tracks 'J' motion)</span></div>
</div>""",
                    unsafe_allow_html=True,
                )
        with g_c2:
            with st.container(key="ref_tips_card"):
                st.markdown(
                    f"""<h3 class="font-headline" style="font-size:16px;font-weight:600;color:#151618;margin:0 0 12px 0;">Tips for Best Recognition</h3>
<ul style="margin:0;padding-left:18px;font-size:13px;color:#5A5F6B;line-height:1.7;">
<li>Ensure even ambient lighting and avoid strong backlighting.</li>
<li>Keep your entire hand and wrist visible inside the camera frame.</li>
<li>Hold static signs steadily for <strong style="color:#151618;">{hold_duration:.2f}s</strong> until the progress bar completes.</li>
<li>Trace crisp, continuous motion strokes for <strong style="color:#151618;">J</strong> and <strong style="color:#151618;">Z</strong>.</li>
<li>Sign <strong style="color:#151618;">space</strong> to finish and speak a word; sign <strong style="color:#151618;">space</strong> again to speak the sentence.</li>
</ul>""",
                    unsafe_allow_html=True,
                )


# =============================================================================
# 8. APPLICATION ROUTER
# =============================================================================
if not st.session_state.authenticated:
    render_login_screen()
else:
    render_studio_screen()
