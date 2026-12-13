"""
app.py
ARIA 7.0 PRO MAX — Production Streamlit AI & Video Studio.
- Lazy-loaded heavy modules + @st.cache_resource / @st.cache_data
- Environment-aware execution (Streamlit Cloud vs Windows Desktop)
- Rerun-safe prompt & task deduplication
- Multi-brain Cloudflare routing + streaming + fallback
- Video Studio with Economy / Balanced / High Quality presets & concurrency guard
- Live Task Monitor & Real-Time Automatic Diagnostics
"""

import hashlib
import io
import os
import tempfile
import time
import uuid
import zipfile

import streamlit as st

from utils.env_mode import get_runtime_profile

st.set_page_config(
    page_title="ARIA 7.0 PRO MAX — AI & Video Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1160px;
    }
    .aria-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
        padding: 14px 20px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(0, 180, 255, 0.13), rgba(37, 99, 235, 0.08));
        border: 1px solid rgba(0, 180, 255, 0.25);
        margin-bottom: 18px;
    }
    .aria-topbar-title {
        font-size: 1.32rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .aria-topbar-sub {
        font-size: 0.84rem;
        color: #94a3b8;
        margin: 2px 0 0 0;
    }
    .aria-badges {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .aria-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        white-space: nowrap;
    }
    .aria-pill-env {
        background: rgba(59, 130, 246, 0.14);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .aria-pill-warn {
        background: rgba(245, 158, 11, 0.14);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00b4ff, #2563eb);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.52rem 1.05rem;
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


@st.cache_resource
def init_core_services():
    from ai.gemini_client import GeminiClient
    from core.agent_core import AriaBrain
    from core.memory_manager import MemoryManager
    from core.multitask_scheduler import MultitaskScheduler
    from storage.conversation_store import ConversationStore
    from storage.database import Database
    from storage.settings_manager import SettingsManager

    os.makedirs("data/videos", exist_ok=True)
    db = Database(db_path="data/aria_streamlit.db")
    settings = SettingsManager(
        db=db,
        legacy_config_path="",
        legacy_v5_db="",
        legacy_v4_db="",
        legacy_v3_db="",
        legacy_v2_db="",
    )
    cf_url = _get_secret("CLOUDFLARE_API_URL") or settings.get("secondary_llm_url", "")
    cf_key = _get_secret("ARIA_API_KEY") or settings.get("secondary_llm_key", "")
    gem_key = _get_secret("GEMINI_API_KEY") or settings.get("gemini_api_key", "")

    updates = {}
    if cf_url:
        updates["secondary_llm_url"] = cf_url
    if cf_key:
        updates["secondary_llm_key"] = cf_key
    if gem_key:
        updates["gemini_api_key"] = gem_key
    if updates:
        settings.update_many(updates)

    os.environ["ARIA_API_TIMEOUT"] = str(settings.get("api_timeout_sec", "90") or "90")
    convs = ConversationStore(db=db)
    memory = MemoryManager(db=db)
    client = GeminiClient(settings_manager=settings)
    brain = AriaBrain(settings_manager=settings, memory_manager=memory, conversation_store=convs, gemini_client=client)
    scheduler = MultitaskScheduler()
    return {
        "db": db,
        "settings": settings,
        "convs": convs,
        "memory": memory,
        "client": client,
        "brain": brain,
        "scheduler": scheduler,
    }


@st.cache_resource
def get_research_agent():
    from research.web_research_agent import WebResearchAgent

    svc = init_core_services()
    return WebResearchAgent(db=svc["db"], gemini_client=svc["client"])


@st.cache_resource
def get_dev_assistant():
    from dev_assistant.dev_assistant import DevAssistant

    svc = init_core_services()
    return DevAssistant(gemini_client=svc["client"])


@st.cache_resource
def get_video_studio():
    from video_studio.studio_engine import VideoStudioEngine

    svc = init_core_services()
    return VideoStudioEngine(
        db=svc["db"],
        settings_manager=svc["settings"],
        gemini_client=svc["client"],
        research_agent=get_research_agent(),
    )


@st.cache_data(ttl=25, show_spinner=False)
def get_cached_cloudflare_status(cf_url: str, cf_key: str) -> dict:
    if not cf_url:
        return {"reachable": False, "auth_ok": False, "models_count": 0, "latency_ms": 0}
    from ai.multi_provider import OpenAICompatibleProvider

    return OpenAICompatibleProvider().check_health(cf_url, cf_key, timeout_sec=3.5)


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_projects(limit: int = 8) -> list:
    return get_video_studio().list_projects(limit=limit)


svc = init_core_services()
settings = svc["settings"]
client = svc["client"]
brain = svc["brain"]
scheduler = svc["scheduler"]
profile = get_runtime_profile(str(settings.get("aria_env_mode", "") or ""))
active_label = client.get_active_backend_label()

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
_user_vid_dir = os.path.join("data", "videos", st.session_state.session_id)
os.makedirs(_user_vid_dir, exist_ok=True)
settings.set("video_output_dir", _user_vid_dir)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "Assalam-o-Alaikum Boss! Main **ARIA 7.0 PRO MAX** hoon — Roman Urdu chat, coding, research, ya HD video banane ke liye neeche likhein.",
        }
    ]
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = ""
if "pending_video_brief" not in st.session_state:
    st.session_state.pending_video_brief = None
if "last_prompt_sig" not in st.session_state:
    st.session_state.last_prompt_sig = ("", 0.0)
if "video_cancel_flag" not in st.session_state:
    st.session_state.video_cancel_flag = False

cf_url_cfg = (settings.get("secondary_llm_url") or "").strip()
cf_key_cfg = (settings.get("secondary_llm_key") or "").strip()
cf_status = get_cached_cloudflare_status(cf_url_cfg, cf_key_cfg) if cf_url_cfg else {"reachable": False, "auth_ok": False}

# ------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎬 ARIA 7.0 PRO MAX")
    st.caption(f"Brain: **{active_label}**")
    st.caption(f"Env: **{'☁️ Streamlit Cloud' if profile.is_cloud else '🖥️ Windows Desktop'}**")
    st.divider()

    nav_page = st.radio(
        "Workspace",
        options=[
            "💬 AI Chat",
            "🎬 Video Studio",
            "✂️ Auto-Editor",
            "💻 Coder & Tools",
            "📋 Task Monitor",
            "⚙️ Brain & Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    task_stats = scheduler.get_stats()
    st.caption(f"Tasks: **{task_stats['active']}** active • **{task_stats['queued']}** queued • **{task_stats['completed']}** done")

    if nav_page == "💬 AI Chat":
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "content": "Chat clear ho gayi Boss! Naya sawal ya video prompt likhein.",
                }
            ]
            st.session_state.last_prompt_sig = ("", 0.0)
            st.rerun()

# ------------------------------------------------------------------
# TOP BAR
# ------------------------------------------------------------------
env_pill = "☁️ Cloud Mode (Resource-Safe)" if profile.is_cloud else "🖥️ Desktop Mode (Full Power)"
if cf_url_cfg and cf_status.get("reachable") and cf_status.get("auth_ok"):
    cf_pill_cls = "aria-pill"
    cf_pill_txt = f"● Cloudflare Live ({cf_status.get('latency_ms', 0)}ms)"
elif cf_url_cfg and cf_status.get("reachable"):
    cf_pill_cls = "aria-pill aria-pill-warn"
    cf_pill_txt = "● Cloudflare Auth Issue"
elif cf_url_cfg:
    cf_pill_cls = "aria-pill aria-pill-warn"
    cf_pill_txt = "● Cloudflare Unreachable"
else:
    cf_pill_cls = "aria-pill aria-pill-warn"
    cf_pill_txt = "● Cloudflare Not Configured"

st.markdown(
    f"""
    <div class="aria-topbar">
        <div>
            <div class="aria-topbar-title">{nav_page}</div>
            <div class="aria-topbar-sub">ARIA 7.0 PRO MAX • Multi-Brain Cloudflare AI & Video Studio</div>
        </div>
        <div class="aria-badges">
            <span class="aria-pill aria-pill-env">{env_pill}</span>
            <span class="{cf_pill_cls}">{cf_pill_txt}</span>
            <span class="aria-pill">🧠 {active_label}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _is_vague_video_request(text: str) -> bool:
    low = (text or "").lower().strip()
    if any(k in low for k in ("khud", "direct", "auto decide", "apni marzi", "khud hi")):
        return False
    has_format = any(k in low for k in ("9:16", "16:9", "reel", "short", "youtube", "landscape", "vertical"))
    has_voice = any(k in low for k in ("urdu", "english", "asad", "uzma", "andrew", "ava", "male", "female"))
    words = [w for w in low.split() if len(w) > 2]
    return not (len(words) >= 8 and (has_format or has_voice))


def _parse_voice_and_format(text: str):
    low = (text or "").lower()
    if "uzma" in low or ("urdu" in low and "female" in low):
        voice = "ur-PK-UzmaNeural"
    elif "urdu" in low or "asad" in low or "pakistani" in low:
        voice = "ur-PK-AsadNeural"
    elif "ava" in low or "female" in low:
        voice = "en-US-AvaMultilingualNeural"
    else:
        voice = "en-US-AndrewMultilingualNeural"

    if "16:9" in low or "youtube" in low or "landscape" in low:
        fmt = "long_16_9"
    elif "9:16" in low or "reel" in low or "short" in low or "tiktok" in low:
        fmt = "short_9_16"
    else:
        fmt = "auto"
    return voice, fmt


def _is_duplicate_prompt(prompt_text: str) -> bool:
    sig = hashlib.sha256(prompt_text.strip().encode("utf-8")).hexdigest()[:16]
    prev_sig, prev_ts = st.session_state.last_prompt_sig
    now = time.monotonic()
    if sig == prev_sig and (now - prev_ts) < 3.0:
        return True
    st.session_state.last_prompt_sig = (sig, now)
    return False


def _run_chat_turn(prompt_text: str):
    if _is_duplicate_prompt(prompt_text):
        return

    st.session_state.chat_history.append({"role": "user", "content": prompt_text})
    svc["convs"].add_turn("user", prompt_text, source="streamlit")
    with st.chat_message("user"):
        st.markdown(prompt_text)

    with st.chat_message("assistant"):
        low_p = prompt_text.lower()
        extra_video = ""

        # Case 1: User is answering ARIA's video briefing questions
        if st.session_state.pending_video_brief is not None:
            if any(c in low_p for c in ("cancel", "chor do", "rehne do", "mat banao")):
                st.session_state.pending_video_brief = None
                reply = "Theek hai Boss, video banana cancel kar diya hai. Jab chahien naya hukam dein!"
                st.markdown(reply)
                svc["convs"].add_turn("model", reply, source="aria")
                st.session_state.chat_history.append({"role": "assistant", "content": reply, "video_path": ""})
                return

            orig_p = st.session_state.pending_video_brief.get("raw_prompt", "")
            combined_prompt = f"{orig_p} — Details: {prompt_text}".strip()
            v_voice, v_fmt = _parse_voice_and_format(combined_prompt)
            st.session_state.pending_video_brief = None
            default_preset = settings.get("video_quality_preset", profile.default_video_preset)

            reply = "Zabardast Boss! Aap ki details ke mutabiq video render shuru kar rahi hoon:"
            st.markdown(reply)
            with st.status(f"🎬 Video ban rahi hai: {prompt_text[:55]}...", expanded=True) as status:
                vres = get_video_studio().create_or_run_project(
                    prompt=combined_prompt,
                    on_progress=lambda m: st.write(f"• {m}"),
                    burn_captions=True,
                    include_music=True,
                    fetch_web_media=False,
                    voice_override=v_voice,
                    quality_preset=default_preset,
                    format_override=v_fmt,
                    render_mode="html_studio",
                )
                if vres.get("ok") and vres.get("mp4_path"):
                    status.update(label="✅ Video Ready!", state="complete")
                    extra_video = vres["mp4_path"]
                    get_cached_projects.clear()
                    st.video(extra_video)
                    with open(extra_video, "rb") as vf:
                        st.download_button(
                            "⬇️ Download MP4",
                            data=vf.read(),
                            file_name=os.path.basename(extra_video),
                            mime="video/mp4",
                        )
                else:
                    status.update(label="❌ Video Render Failed", state="error")
                    st.error(vres.get("message", "Unknown video error"))

            svc["convs"].add_turn("model", reply, source="aria")
            st.session_state.chat_history.append({"role": "assistant", "content": reply, "video_path": extra_video})
            return

        needs_tools = any(k in low_p for k in ("video", "reel", "short", "mausam", "weather", "research", "search", "news"))
        can_stream = (not needs_tools) and bool(cf_url_cfg) and settings.get("ai_brain_mode", "auto") in ("auto", "cloudflare")

        reply = ""
        steps = []
        model_used = active_label

        if can_stream:
            try:
                from ai.brain_router import infer_task_type
                from ai.multi_provider import OpenAICompatibleProvider

                stream_cli = OpenAICompatibleProvider()
                task_type = infer_task_type(prompt_text)
                hist_msgs = [
                    {"role": "system", "content": "You are ARIA 7.0 PRO MAX, a smart, helpful Pakistani AI assistant. Reply in the user's language (natural Pakistani Roman Urdu if they use Roman Urdu)."}
                ]
                for m in st.session_state.chat_history[-8:]:
                    hist_msgs.append({"role": m["role"], "content": m["content"]})
                streamed = st.write_stream(
                    stream_cli.stream_chat_completion(
                        base_url=cf_url_cfg,
                        api_key=cf_key_cfg,
                        model_name=settings.get("secondary_llm_model", "auto") or "auto",
                        messages=hist_msgs,
                        task_type=task_type,
                    )
                )
                reply = str(streamed or "").strip()
                if not reply:
                    can_stream = False
                else:
                    model_used = f"Cloudflare Stream ({task_type})"
            except Exception as stream_exc:
                can_stream = False
                if "401" in str(stream_exc) or "Unauthorized" in str(stream_exc):
                    reply = f"Boss, Cloudflare API key authentication fail hui: {stream_exc}"
                    st.error(reply)
                    can_stream = True
                    model_used = "auth_error"

        if not can_stream:
            with st.spinner(f"ARIA soch rahi hai ({active_label})..."):
                try:
                    res = brain.think(user_message=prompt_text)
                    reply = res.get("reply", "Ji Boss!")
                    steps = res.get("steps") or []
                    model_used = res.get("model_used", active_label)
                except Exception as exc:
                    reply = f"Boss, AI error aaya: {exc}"
                    steps = []
                    model_used = "error"

            has_video_step = any(str(s.get("type", "")).lower() in ("ai_code_video", "create_video") for s in steps)
            if has_video_step and _is_vague_video_request(prompt_text):
                st.session_state.pending_video_brief = {"raw_prompt": prompt_text}
                reply = (
                    "Bilkul Boss! Video shuru karne se pehle mujhe bas **4 choti baatein** bata dein:\n\n"
                    "1. **Topic / Idea:** Video kis topic ya kahani par banani hai?\n"
                    "2. **Title:** Koi khaas title rakhna hai ya main khud creative title likhoon?\n"
                    "3. **Format:** **Shorts / Reel (9:16)** chahiye ya **YouTube Landscape (16:9)**?\n"
                    "4. **Voice:** **Pakistani Urdu** (Asad / Uzma) ya **English** (Andrew / Ava)?\n\n"
                    "_Ya likh dein: **'khud hi sab decide kar ke bana do'**_"
                )
                steps = []

            st.markdown(reply)

        st.caption(f"Engine: `{model_used}`")

        for step in steps:
            stype = str(step.get("type", "")).lower()
            if stype in ("ai_code_video", "create_video"):
                vprompt = step.get("prompt") or prompt_text
                v_voice, v_fmt = _parse_voice_and_format(vprompt)
                if step.get("format") and step.get("format") != "auto":
                    v_fmt = step["format"]
                vqual = step.get("quality") or settings.get("video_quality_preset", "balanced")
                with st.status(f"🎬 Video ban rahi hai: {vprompt[:55]}...", expanded=True) as status:
                    vres = get_video_studio().create_or_run_project(
                        prompt=vprompt,
                        on_progress=lambda m: st.write(f"• {m}"),
                        burn_captions=bool(step.get("burn_captions", True)),
                        include_music=True,
                        fetch_web_media=False,
                        voice_override=v_voice,
                        quality_preset=vqual,
                        format_override=v_fmt,
                        render_mode="html_studio",
                    )
                    if vres.get("ok") and vres.get("mp4_path"):
                        status.update(label="✅ Video Ready!", state="complete")
                        extra_video = vres["mp4_path"]
                        get_cached_projects.clear()
                        st.video(extra_video)
                        with open(extra_video, "rb") as vf:
                            st.download_button(
                                "⬇️ Download MP4",
                                data=vf.read(),
                                file_name=os.path.basename(extra_video),
                                mime="video/mp4",
                            )
                    else:
                        status.update(label="❌ Video Render Failed", state="error")
                        st.error(vres.get("message", "Unknown video error"))
            elif stype == "get_weather":
                from research.weather_tool import get_weather as fetch_weather

                city = step.get("city") or "Taunsa, Pakistan"
                w = fetch_weather(city)
                st.info(f"🌤️ {w.get('summary', w)}")
            elif stype in ("deep_research", "web_research", "web_search"):
                q = step.get("query") or prompt_text
                with st.spinner(f"🔍 Researching: {q}"):
                    rr = get_research_agent().research(q, max_results=4)
                    st.markdown(rr.get("summary", ""))

        svc["convs"].add_turn("model", reply, source="aria")
        st.session_state.chat_history.append(
            {"role": "assistant", "content": reply, "video_path": extra_video}
        )


# ==================================================================
# PAGE 1: AI CHAT
# ==================================================================
if nav_page == "💬 AI Chat":
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("video_path") and os.path.exists(msg["video_path"]):
                st.video(msg["video_path"])
                with open(msg["video_path"], "rb") as vf:
                    st.download_button(
                        "⬇️ Download MP4",
                        data=vf.read(),
                        file_name=os.path.basename(msg["video_path"]),
                        mime="video/mp4",
                        key=f"dl_{msg['video_path']}_{id(msg)}",
                    )

    if len(st.session_state.chat_history) <= 1:
        st.caption("Quick Starters:")
        q1, q2, q3, q4 = st.columns(4)
        if q1.button("🎬 AI Facts Reel", use_container_width=True):
            st.session_state.queued_prompt = "AI ke 5 amazing facts par ak 9:16 short video banao"
        if q2.button("🐍 Python Script", use_container_width=True):
            st.session_state.queued_prompt = "Python mein bulk image resize karne ka clean script likho"
        if q3.button("🌤️ Taunsa Weather", use_container_width=True):
            st.session_state.queued_prompt = "Taunsa Pakistan ka aaj ka mausam batao"
        if q4.button("🔍 AI Trends 2026", use_container_width=True):
            st.session_state.queued_prompt = "2026 ke top AI video tools research karo"

    if st.session_state.pending_video_brief is not None:
        b1, b2 = st.columns(2)
        if b1.button("✨ Khud hi sab best decide kar ke bana do", type="primary", use_container_width=True):
            st.session_state.queued_prompt = "Khud hi best topic, title, 9:16 Reel aur Urdu voice choose kar ke video bana do"
        if b2.button("❌ Cancel Video", use_container_width=True):
            st.session_state.queued_prompt = "cancel"

    typed_msg = st.chat_input("Boss, kuch poochein ya likhein: 'ak video bnani hy'...")
    active_prompt = typed_msg or st.session_state.queued_prompt
    if active_prompt:
        st.session_state.queued_prompt = ""
        _run_chat_turn(active_prompt)


# ==================================================================
# PAGE 2: PRO VIDEO STUDIO
# ==================================================================
elif nav_page == "🎬 Video Studio":
    PRESETS = {
        "📱 Shorts / Reel (9:16)": {"format": "short_9_16", "mode": "html_studio", "quality": "balanced", "web_media": False},
        "📺 YouTube Video (16:9)": {"format": "long_16_9", "mode": "html_studio", "quality": "balanced", "web_media": False},
        "📰 News / Explainer": {"format": "long_16_9", "mode": "hybrid_pro", "quality": "balanced", "web_media": True},
        "⚡ Economy Draft (480p)": {"format": "short_9_16", "mode": "html_studio", "quality": "economy", "web_media": False},
    }

    st.markdown("#### 1. Video Topic likhein")
    v_prompt = st.text_area(
        "Topic / Script Prompt",
        value="",
        height=95,
        label_visibility="collapsed",
        placeholder="Example: 5 mind-blowing AI facts in 2026, ya apna koi bhi topic Urdu/English mein likhein...",
    )

    st.markdown("#### 2. Format, Quality Preset aur Studio Voice")
    p_col, q_col, v_col = st.columns([2, 1, 1])
    with p_col:
        preset_choice = st.radio("Preset", options=list(PRESETS.keys()), horizontal=True, label_visibility="collapsed")

    QUALITY_LABELS = {
        "economy": "Economy (480p Fast)",
        "balanced": "Balanced (720p HD)",
        "high_quality": "High Quality (1080p)",
    }
    p_cfg = PRESETS[preset_choice]
    with q_col:
        v_quality = st.selectbox(
            "Quality Tier",
            options=list(QUALITY_LABELS.keys()),
            format_func=lambda k: QUALITY_LABELS[k],
            index=list(QUALITY_LABELS.keys()).index(p_cfg["quality"]),
        )

    VOICE_CHOICES = {
        "en-US-AndrewMultilingualNeural": "🇺🇸 Andrew (Male EN)",
        "en-US-AvaMultilingualNeural": "🇺🇸 Ava (Female EN)",
        "ur-PK-AsadNeural": "🇵🇰 Asad (Male UR)",
        "ur-PK-UzmaNeural": "🇵🇰 Uzma (Female UR)",
    }
    with v_col:
        v_voice = st.selectbox("Voice", options=list(VOICE_CHOICES.keys()), format_func=lambda k: VOICE_CHOICES[k], index=0)

    v_format = p_cfg["format"]
    v_mode = p_cfg["mode"]
    web_media = p_cfg["web_media"]
    v_title = ""
    v_ref_url = ""
    v_fps = 20 if v_quality == "economy" else (30 if v_quality == "high_quality" and profile.is_desktop else 24)
    burn_caps = True
    inc_music = True

    with st.expander("⚙️ Advanced Options (Title, Render Engine, FPS, Reference URL)"):
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            v_title = st.text_input("Custom Title (Optional)", placeholder="e.g. AI Revolution 2026")
        with ac2:
            v_mode = st.selectbox("Render Engine", ["html_studio", "hybrid_pro", "ai_codex", "procedural_hd"], index=["html_studio", "hybrid_pro", "ai_codex", "procedural_hd"].index(v_mode))
        with ac3:
            burn_caps = st.checkbox("Burn Subtitles (.ASS)", value=True)
            inc_music = st.checkbox("Ambient Music + Ducking", value=True)
            web_media = st.checkbox("Fetch Web Media", value=web_media)
        rc1, rc2 = st.columns([3, 1])
        v_ref_url = rc1.text_input("Reference Inspiration URL (Optional)", placeholder="https://...")
        v_fps = rc2.selectbox("Frame Rate", [20, 24, 30], index=[20, 24, 30].index(v_fps) if v_fps in (20, 24, 30) else 1, format_func=lambda x: f"{x} FPS")

    if profile.is_cloud and v_quality == "high_quality":
        st.info("☁️ Cloud Mode: Concurrency 1 aur FFmpeg threads capped to 2 taake CPU throttle na ho.")

    c_gen, c_can = st.columns([4, 1])
    if c_can.button("🛑 Cancel", use_container_width=True):
        st.session_state.video_cancel_flag = True
        st.warning("Cancel signal set.")

    if c_gen.button("🚀 Generate HD Video", type="primary", use_container_width=True):
        if not v_prompt.strip():
            st.warning("Pehle video ka topic ya script prompt likhein.")
            st.stop()
        st.session_state.video_cancel_flag = False
        prog_bar = st.progress(0)
        log_box = st.empty()
        logs = []

        def _on_vid_prog(msg: str):
            logs.append(f"• {msg}")
            log_box.markdown("\n".join(logs[-6:]))
            low = msg.lower()
            if "research" in low:
                prog_bar.progress(15)
            elif "script" in low or "codex" in low:
                prog_bar.progress(35)
            elif "voice" in low or "audio" in low:
                prog_bar.progress(55)
            elif "render" in low or "ffmpeg" in low:
                prog_bar.progress(80)
            elif "verify" in low:
                prog_bar.progress(95)

        res = get_video_studio().create_or_run_project(
            prompt=v_prompt,
            on_progress=_on_vid_prog,
            burn_captions=burn_caps,
            include_music=inc_music,
            fetch_web_media=web_media,
            voice_override=v_voice,
            quality_preset=v_quality,
            custom_title=v_title,
            format_override=v_format,
            render_mode=v_mode,
            fps=v_fps,
            reference_url=v_ref_url,
            cancel_check=lambda: bool(st.session_state.video_cancel_flag),
        )
        prog_bar.progress(100 if res.get("ok") else 0)

        if res.get("ok") and res.get("mp4_path"):
            get_cached_projects.clear()
            st.success(f"Video Ready! ({res.get('status')})")
            vc1, vc2 = st.columns([3, 2])
            with vc1:
                st.video(res["mp4_path"])
                with open(res["mp4_path"], "rb") as vf:
                    st.download_button(
                        "⬇️ Download Final MP4",
                        data=vf.read(),
                        file_name=os.path.basename(res["mp4_path"]),
                        mime="video/mp4",
                        use_container_width=True,
                    )
            with vc2:
                if res.get("thumbnail_path") and os.path.exists(res["thumbnail_path"]):
                    st.image(res["thumbnail_path"], caption="Auto Thumbnail", use_container_width=True)
                if res.get("publish_pack_path") and os.path.exists(res["publish_pack_path"]):
                    with open(res["publish_pack_path"], "r", encoding="utf-8", errors="replace") as pf:
                        st.text_area("YouTube SEO Pack", value=pf.read(), height=180)
        else:
            st.error(res.get("message", "Video generation failed."))

    st.divider()
    st.markdown("#### 📁 Recent Videos")
    projects = get_cached_projects(limit=8)
    if not projects:
        st.info("Abhi koi video render nahi hui — upar se apni pehli video banayein!")
    else:
        cols = st.columns(2)
        for idx, proj in enumerate(projects):
            mp4 = proj.get("output_mp4_path") or ""
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**🎬 {proj.get('title', 'Untitled')}**")
                    st.caption(f"{proj.get('status')} • {proj.get('created_at')}")
                    if mp4 and os.path.exists(mp4):
                        st.video(mp4)
                        with open(mp4, "rb") as vf:
                            st.download_button(
                                "⬇️ Download",
                                vf.read(),
                                file_name=os.path.basename(mp4),
                                mime="video/mp4",
                                key=f"gal_{proj.get('project_id')}",
                                use_container_width=True,
                            )


# ==================================================================
# PAGE 3: AUTO-EDITOR
# ==================================================================
elif nav_page == "✂️ Auto-Editor":
    st.markdown("Apni raw video upload karein — ARIA khud silence cut, color grade aur audio master kar degi.")
    up_vid = st.file_uploader(f"Upload Video (Max {profile.max_upload_mb} MB)", type=["mp4", "mov", "mkv"])

    c1, c2, c3 = st.columns(3)
    ae_aspect = c1.selectbox("Target Format", ["auto", "9:16", "16:9"])
    ae_title = c2.text_input("Title Overlay (Optional)", placeholder="e.g. My Reel")
    ae_silence = c3.checkbox("Auto Jump-Cuts (Remove Silence)", value=True)

    if up_vid and st.button("✨ Auto-Edit Video", type="primary", use_container_width=True):
        size_mb = len(up_vid.getbuffer()) / (1024 * 1024)
        if size_mb > profile.max_upload_mb:
            st.error(f"File too large ({size_mb:.1f} MB). Max allowed in {profile.mode} mode is {profile.max_upload_mb} MB.")
        else:
            from video_studio.auto_editor import auto_edit_video_file

            tmp_path = ""
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(up_vid.getbuffer())
                    tmp_path = tmp.name
                with st.spinner("FFmpeg se video auto-edit ho rahi hai..."):
                    out = auto_edit_video_file(
                        input_path=tmp_path,
                        target_aspect=ae_aspect,
                        title=ae_title,
                        remove_silence=ae_silence,
                        gemini_client=client,
                    )
                if out.get("ok") and out.get("mp4_path") and os.path.exists(out["mp4_path"]):
                    st.success(out.get("message", "Auto-Edit Complete!"))
                    st.video(out["mp4_path"])
                    with open(out["mp4_path"], "rb") as f:
                        st.download_button(
                            "⬇️ Download Edited MP4",
                            f.read(),
                            file_name=os.path.basename(out["mp4_path"]),
                            mime="video/mp4",
                            use_container_width=True,
                        )
                else:
                    st.error(out.get("message", "Auto-edit failed."))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass


# ==================================================================
# PAGE 4: CODER & TOOLS
# ==================================================================
elif nav_page == "💻 Coder & Tools":
    t_code, t_res, t_weather = st.tabs(["💻 Code Generator", "🔍 Deep Web Research", "🌤️ Live Weather"])

    with t_code:
        code_lang = st.selectbox(
            "Language",
            ["Auto (Detect from Prompt)", "Python", "HTML / CSS / JS", "PHP / Laravel", "JavaScript", "TypeScript", "Bash", "SQL"],
            index=0,
        )
        uploaded_code_files = st.file_uploader(
            "Optional: Apni Project Files ya .ZIP upload karein (Audit / Fix / Upgrade ke liye)",
            type=["html", "css", "js", "ts", "jsx", "tsx", "py", "php", "json", "sql", "md", "txt", "zip"],
            accept_multiple_files=True,
        )
        code_prompt = st.text_area(
            "Kya code likhwana ya fix karwana hai?",
            height=140,
            placeholder="e.g. Modern shopping website in HTML/CSS/JS, ya upload ki gayi files ko audit aur fix karein...",
        )
        if st.button("⚡ Generate / Audit Code", type="primary"):
            if not code_prompt.strip():
                st.warning("Pehle coding prompt likhein.")
            else:
                full_code_prompt = code_prompt.strip()
                if uploaded_code_files:
                    file_chunks = []
                    for uf in uploaded_code_files:
                        raw_bytes = uf.read()
                        safe_name = os.path.basename(uf.name)
                        if safe_name.lower().endswith(".zip"):
                            try:
                                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                                    for zname in zf.namelist()[:20]:
                                        norm = os.path.normpath(zname)
                                        if norm.startswith("..") or os.path.isabs(norm) or zname.endswith("/") or "__MACOSX" in zname:
                                            continue
                                        if any(zname.lower().endswith(ext) for ext in (".html", ".css", ".js", ".ts", ".py", ".php", ".json", ".sql", ".md")):
                                            txt = zf.read(zname).decode("utf-8", errors="replace")[:8000]
                                            file_chunks.append(f"=== FILE: {norm} ===\n{txt}")
                            except Exception:
                                pass
                        else:
                            txt = raw_bytes.decode("utf-8", errors="replace")[:12000]
                            file_chunks.append(f"=== FILE: {safe_name} ===\n{txt}")
                    if file_chunks:
                        full_code_prompt += "\n\nPROJECT FILES CONTEXT:\n" + "\n\n".join(file_chunks)[:28000]
                with st.spinner("Code generate / audit ho raha hai..."):
                    cres = get_dev_assistant().generate_code(prompt=full_code_prompt, language=code_lang, gemini_client=client)
                if cres.get("ok"):
                    det_lang = cres.get("language", "text")
                    ext = cres.get("ext", "txt")
                    st.success(f"Generated **{det_lang.upper()}** using `{cres.get('model')}`")
                    st.code(cres["code"], language=det_lang)
                    st.download_button(
                        f"⬇️ Download generated_code.{ext}",
                        data=cres["code"],
                        file_name=f"generated_code.{ext}",
                    )
                else:
                    st.error(cres.get("error", "Code generation failed."))

    with t_res:
        rq = st.text_input("Research Topic", placeholder="e.g. Top AI video trends 2026")
        if st.button("🌐 Run Deep Research", type="primary"):
            if not rq.strip():
                st.warning("Research topic likhein.")
            else:
                with st.spinner("Web sources search ho rahe hain..."):
                    rres = get_research_agent().research(rq, max_results=5)
                st.markdown(rres.get("summary", "No summary."))
                if rres.get("summary"):
                    st.download_button("⬇️ Download Report (.md)", data=rres["summary"], file_name="research_report.md")

    with t_weather:
        w_city = st.text_input("City Name", value=settings.get("default_city", "Taunsa, Pakistan"))
        if st.button("🌤️ Check Live Weather", type="primary"):
            from research.weather_tool import get_weather as fetch_weather

            w = fetch_weather(w_city)
            st.info(w.get("summary", str(w)))


# ==================================================================
# PAGE 5: TASK MONITOR
# ==================================================================
elif nav_page == "📋 Task Monitor":
    stats = scheduler.get_stats()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Workers", stats["max_workers"])
    m2.metric("Active", stats["active"])
    m3.metric("Queued", stats["queued"])
    m4.metric("Completed", stats["completed"])
    m5.metric("Failed", stats["failed"])

    c_ref, c_can = st.columns(2)
    if c_ref.button("🔄 Refresh Tasks", use_container_width=True):
        st.rerun()
    if c_can.button("🛑 Cancel All Active", use_container_width=True):
        cnt = scheduler.cancel_all()
        st.warning(f"Cancelled {cnt} active/queued task(s).")

    tasks = scheduler.list_tasks(limit=25)
    if not tasks:
        st.info("Abhi koi background task queue mein nahi hai.")
    else:
        for t in tasks:
            with st.container(border=True):
                tc1, tc2, tc3 = st.columns([4, 2, 1])
                tc1.markdown(f"**{t['title']}** (`{t['category']}` • P{t['priority']})")
                tc1.caption(f"Stage: {t['stage']} | Elapsed: {t['elapsed_sec']}s")
                tc2.progress(int(t["progress"]))
                tc2.caption(f"Status: **{t['status']}**")
                if t["status"] in ("QUEUED", "RUNNING", "PAUSED"):
                    if tc3.button("Cancel", key=f"can_{t['task_id']}"):
                        scheduler.cancel_task(t["task_id"])
                        st.rerun()
                elif t["status"] == "FAILED":
                    if tc3.button("Retry", key=f"ret_{t['task_id']}"):
                        scheduler.retry_task(t["task_id"])
                        st.rerun()


# ==================================================================
# PAGE 6: BRAIN & SETTINGS + DIAGNOSTICS
# ==================================================================
elif nav_page == "⚙️ Brain & Settings":
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 🧠 AI Brain & Environment Configuration")
        mode_options = ["auto", "cloudflare", "builtin_1gb", "gemini"]
        cur_mode = settings.get("ai_brain_mode", "auto")
        if cur_mode not in mode_options:
            cur_mode = "auto"

        brain_mode = st.selectbox(
            "Active Brain Mode",
            options=mode_options,
            index=mode_options.index(cur_mode),
            format_func=lambda x: {
                "auto": "Auto (Cloudflare Multi-Brain -> Gemini -> Local)",
                "cloudflare": "Cloudflare Workers AI Multi-Brain",
                "builtin_1gb": "Built-in 1GB Brain (Server GGUF)",
                "gemini": "Google Gemini API",
            }[x],
        )

        env_opts = ["auto", "cloud", "desktop"]
        cur_env = settings.get("aria_env_mode", "auto")
        if cur_env not in env_opts:
            cur_env = "auto"
        env_choice = st.selectbox("Runtime Environment Override", options=env_opts, index=env_opts.index(cur_env))

        cf_url = st.text_input(
            "Cloudflare Worker URL (/v1)",
            value=settings.get("secondary_llm_url", ""),
            placeholder="https://your-worker.your-subdomain.workers.dev/v1",
        )
        cf_models_list = [
            "auto",
            "llama-3.1-8b",
            "qwen-2.5-72b",
            "qwen-2.5-coder-32b",
            "llama-3.3-70b",
            "qwq-32b",
            "deepseek-r1-32b",
            "llama-4-scout-17b",
            "mistral-small-24b",
            "gemma-3-12b",
        ]
        cur_cfm = settings.get("secondary_llm_model", "auto") or "auto"
        if cur_cfm not in cf_models_list:
            cf_models_list.append(cur_cfm)
        cf_model = st.selectbox("Cloudflare Brain Model", options=cf_models_list, index=cf_models_list.index(cur_cfm))
        cf_key = st.text_input(
            "ARIA_API_KEY (Cloudflare Secret)",
            value=settings.get("secondary_llm_key", ""),
            type="password",
        )
        gem_key = st.text_input("Optional Gemini API Key", value=settings.get("gemini_api_key", ""), type="password")
        gem_model = st.text_input("Gemini Model", value=settings.get("gemini_model", "gemini-2.5-flash"))
        cur_timeout = int(float(settings.get("api_timeout_sec", "90") or "90"))
        api_timeout = st.slider("API Timeout (seconds)", min_value=30, max_value=180, value=max(30, min(180, cur_timeout)), step=15)
        def_city = st.text_input("Default Weather City", value=settings.get("default_city", "Taunsa, Pakistan"))

        if st.button("💾 Save Settings", type="primary", use_container_width=True):
            os.environ["ARIA_API_TIMEOUT"] = str(api_timeout)
            settings.update_many(
                {
                    "ai_brain_mode": brain_mode,
                    "aria_env_mode": env_choice,
                    "secondary_llm_url": cf_url.strip(),
                    "secondary_llm_model": cf_model.strip() or "auto",
                    "secondary_llm_key": cf_key.strip(),
                    "gemini_api_key": gem_key.strip(),
                    "gemini_model": gem_model.strip() or "gemini-2.5-flash",
                    "api_timeout_sec": str(api_timeout),
                    "default_city": def_city.strip() or "Taunsa, Pakistan",
                }
            )
            get_cached_cloudflare_status.clear()
            get_runtime_profile.cache_clear()
            st.success("Settings saved!")
            st.rerun()

    with col_right:
        st.markdown("#### 📦 Built-in 1GB Brain (Optional Server GGUF)")
        from ai.local_brain import LOCAL_BRAIN_CATALOG, get_local_brain

        lb_options = list(LOCAL_BRAIN_CATALOG.keys())
        cur_lb = settings.get("local_brain_model", "qwen2.5-1.5b")
        if cur_lb not in lb_options:
            cur_lb = lb_options[0]
        lb_model = st.selectbox("1GB Brain Model", options=lb_options, index=lb_options.index(cur_lb))
        lb_stat = get_local_brain().get_status_summary(lb_model)
        st.info(f"**Status:** {lb_stat['status']} — {lb_stat['detail']}")

        if profile.is_cloud:
            st.caption("☁️ Cloud Note: Auto-download disabled on Streamlit Cloud to save RAM/disk. Use Cloudflare AI.")
        if st.button("⬇️ Download / Prepare 1GB Brain", use_container_width=True):
            with st.spinner("Downloading runtime + 1GB GGUF brain..."):
                try:
                    lb = get_local_brain()
                    lb.ensure_runtime()
                    path = lb.download_brain(lb_model)
                    settings.set("local_brain_model", lb_model)
                    st.success(f"Ready: {path.name}")
                except Exception as exc:
                    st.error(f"Download error: {exc}")

        st.divider()
        st.markdown("#### 🩺 Automatic System Diagnostics")
        if st.button("Run Live Health Check", type="primary", use_container_width=True):
            from utils.diagnostics import run_health_checks

            with st.spinner("Running live diagnostics across Cloudflare, RAM, CPU, FFmpeg, Video Studio & Task Manager..."):
                rep = run_health_checks(
                    settings.get_all(),
                    db=svc["db"],
                    gemini_client=client,
                    scheduler=scheduler,
                )
            for k, v in rep.items():
                icon = "✅" if v.get("ok") else "⚠️"
                st.write(f"{icon} **{k}** (`{v.get('status')}`): {v.get('detail')}")
