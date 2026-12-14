"""
app.py
ARIA 7.0 PRO MAX — Lightweight Streamlit Cloud & Full-Power Windows Desktop AI Studio.
Optimized for zero CPU throttling: lazy module imports, cached resources,
@st.cache_data telemetry, SQLite-backed Task Queue with rerun deduplication,
and clean Cloud vs. Desktop capability separation.
"""

import io
import os
import tempfile
import uuid
import zipfile

import streamlit as st

from ai.gemini_client import GeminiClient
from ai.multi_provider import OpenAICompatibleProvider
from core.agent_core import AriaBrain
from core.cloud_task_queue import CloudTaskQueue
from core.memory_manager import MemoryManager
from storage.conversation_store import ConversationStore
from storage.database import Database
from storage.settings_manager import SettingsManager
from utils.runtime_env import get_runtime_profile

st.set_page_config(
    page_title="ARIA 7.0 PRO MAX — AI & Video Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, Lightweight Studio Dark CSS (high contrast, zero heavy animations)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1120px;
    }
    .aria-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 14px 20px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(0, 180, 255, 0.12), rgba(37, 99, 235, 0.08));
        border: 1px solid rgba(0, 180, 255, 0.25);
        margin-bottom: 18px;
    }
    .aria-topbar-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .aria-topbar-sub {
        font-size: 0.84rem;
        color: #94a3b8;
        margin: 2px 0 0 0;
    }
    .aria-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        white-space: nowrap;
    }
    .aria-pill-warn {
        background: rgba(245, 158, 11, 0.14);
        color: #fbbf24;
        border-color: rgba(245, 158, 11, 0.35);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00b4ff, #2563eb);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.1rem;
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
    os.makedirs("data/videos", exist_ok=True)
    profile = get_runtime_profile()
    db = Database(db_path="data/aria_streamlit.db")
    settings = SettingsManager(
        db=db,
        legacy_config_path="",
        legacy_v5_db="",
        legacy_v4_db="",
        legacy_v3_db="",
        legacy_v2_db="",
    )
    cf_url = _get_secret("CLOUDFLARE_API_URL") or settings.get(
        "secondary_llm_url", "https://aria-cloudflare-ai-api.ah6344892.workers.dev/v1"
    )
    cf_key = _get_secret("ARIA_API_KEY") or settings.get("secondary_llm_key", "")
    gem_key = _get_secret("GEMINI_API_KEY") or settings.get("gemini_api_key", "")
    updates = {"secondary_llm_url": cf_url}
    if cf_key:
        updates["secondary_llm_key"] = cf_key
    if gem_key:
        updates["gemini_api_key"] = gem_key
    settings.update_many(updates)
    os.environ["ARIA_API_TIMEOUT"] = str(settings.get("api_timeout_sec", "180") or "180")

    convs = ConversationStore(db=db)
    memory = MemoryManager(db=db)
    client = GeminiClient(settings_manager=settings)
    brain = AriaBrain(settings_manager=settings, memory_manager=memory, conversation_store=convs, gemini_client=client)
    task_queue = CloudTaskQueue(db=db, max_concurrent=profile.get("max_concurrent_tasks", 2))
    return {
        "db": db,
        "settings": settings,
        "convs": convs,
        "memory": memory,
        "client": client,
        "brain": brain,
        "task_queue": task_queue,
        "profile": profile,
    }


@st.cache_resource
def get_research_agent():
    from research.web_research_agent import WebResearchAgent

    s = init_core_services()
    return WebResearchAgent(db=s["db"], gemini_client=s["client"])


@st.cache_resource
def get_dev_assistant():
    from dev_assistant.dev_assistant import DevAssistant

    s = init_core_services()
    return DevAssistant(gemini_client=s["client"])


@st.cache_resource
def get_video_studio():
    from video_studio.studio_engine import VideoStudioEngine

    s = init_core_services()
    return VideoStudioEngine(
        db=s["db"],
        settings_manager=s["settings"],
        gemini_client=s["client"],
        research_agent=get_research_agent(),
    )


@st.cache_data(ttl=20, show_spinner=False)
def get_cached_cf_status(cf_url: str, cf_key: str) -> dict:
    from utils.diagnostics import probe_cloudflare_api

    return probe_cloudflare_api(cf_url, cf_key, timeout=3.0)


svc = init_core_services()
settings: SettingsManager = svc["settings"]
client: GeminiClient = svc["client"]
brain: AriaBrain = svc["brain"]
task_queue: CloudTaskQueue = svc["task_queue"]
runtime_profile: dict = svc["profile"]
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
            "content": "Assalam-o-Alaikum Boss! Main **ARIA 7.0 PRO MAX** hoon — Roman Urdu chat, coding, ya HD video banane ke liye neeche likhein ya koi quick action chunein.",
        }
    ]
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = ""
if "pending_video_brief" not in st.session_state:
    st.session_state.pending_video_brief = None

cf_probe = get_cached_cf_status(
    settings.get("secondary_llm_url", ""),
    settings.get("secondary_llm_key", ""),
)

# ------------------------------------------------------------------
# CLEAN SIDEBAR NAVIGATION
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎬 ARIA 7.0 PRO MAX")
    st.caption(f"Brain: **{active_label}**")
    st.caption(f"Env: **{runtime_profile['label']}**")
    if cf_probe.get("ok"):
        st.caption(f"Cloudflare: 🟢 `{cf_probe.get('latency_ms', 0)}ms` • v{cf_probe.get('version', '7.0')}")
    else:
        st.caption(f"Cloudflare: 🟡 `{cf_probe.get('status', 'CHECK')}`")
    st.divider()

    nav_page = st.radio(
        "Workspace",
        options=[
            "💬 AI Chat",
            "🎬 Video Studio",
            "✂️ Auto-Editor",
            "💻 Coder & Tools",
            "⚙️ Brain & Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    q_stats = task_queue.get_stats()
    if q_stats.get("RUNNING", 0) > 0 or q_stats.get("QUEUED", 0) > 0:
        st.info(f"Tasks: {q_stats['RUNNING']} running • {q_stats['QUEUED']} queued")

    if nav_page == "💬 AI Chat":
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "content": "Chat clear ho gayi Boss! Naya sawal ya video prompt likhein.",
                }
            ]
            st.rerun()

    st.caption("Cloudflare Multi-Brain • Task Queue • Pro Video Studio")

# ------------------------------------------------------------------
# TOP BAR
# ------------------------------------------------------------------
pill_class = "aria-pill" if cf_probe.get("ok") else "aria-pill aria-pill-warn"
pill_text = f"● {active_label} ({cf_probe.get('latency_ms', 0)}ms)" if cf_probe.get("ok") else f"● {active_label}"
st.markdown(
    f"""
    <div class="aria-topbar">
        <div>
            <div class="aria-topbar-title">{nav_page}</div>
            <div class="aria-topbar-sub">ARIA 7.0 PRO MAX • {runtime_profile['label']}</div>
        </div>
        <span class="{pill_class}">{pill_text}</span>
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


def _run_queued_video_render(
    prompt: str,
    voice_override: str,
    quality_preset: str,
    format_override: str,
    render_mode: str = "html_studio",
    burn_captions: bool = True,
    include_music: bool = True,
    fetch_web_media: bool = False,
    custom_title: str = "",
    fps: int = 24,
    reference_url: str = "",
) -> dict:
    payload = {
        "prompt": prompt,
        "voice": voice_override,
        "quality": quality_preset,
        "format": format_override,
        "mode": render_mode,
        "title": custom_title,
    }
    enq = task_queue.enqueue(
        session_id=st.session_state.session_id,
        task_type="video_render",
        title=f"Video: {prompt[:60]}",
        payload=payload,
        priority=3,
        max_retries=1,
        timeout_sec=300,
        dedup_window_sec=15,
    )
    task = enq["task"]
    if enq["duplicate"]:
        st.info(f"Duplicate rerun prevented — existing task `{task['task_id']}` status: `{task['status']}`")
        if task.get("result_json"):
            import json as _json
            try:
                return _json.loads(task["result_json"])
            except Exception:
                pass
        return {"ok": False, "status": task["status"], "message": f"Task already {task['status']}."}

    task_id = task["task_id"]
    prog_bar = st.progress(0)
    log_box = st.empty()
    logs = []
    cancel_col, _ = st.columns([1, 3])
    if cancel_col.button("⏹️ Cancel Render", key=f"cancel_{task_id}"):
        task_queue.cancel_task(task_id)

    def _run_fn(report_prog, is_cancelled):
        def _on_prog(msg: str):
            logs.append(f"• {msg}")
            log_box.markdown("\n".join(logs[-6:]))
            low = msg.lower()
            pct = 0.1
            if "research" in low:
                pct = 0.15
            elif "script" in low or "codex" in low:
                pct = 0.35
            elif "voice" in low or "audio" in low:
                pct = 0.55
            elif "render" in low or "ffmpeg" in low:
                pct = 0.80
            elif "verify" in low:
                pct = 0.95
            prog_bar.progress(int(pct * 100))
            report_prog(pct, msg)

        return get_video_studio().create_or_run_project(
            prompt=prompt,
            on_progress=_on_prog,
            burn_captions=burn_captions,
            include_music=include_music,
            fetch_web_media=fetch_web_media,
            voice_override=voice_override,
            quality_preset=quality_preset,
            custom_title=custom_title,
            format_override=format_override,
            render_mode=render_mode,
            fps=fps,
            reference_url=reference_url,
            cancel_check=is_cancelled,
        )

    res = task_queue.execute_task(task_id, _run_fn)
    prog_bar.progress(100 if res.get("ok") else 0)
    return res


def _run_chat_turn(prompt_text: str):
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

            reply = "Zabardast Boss! Aap ki details ke mutabiq ab HD HTML5/CSS3/JS video aur fresh theme ke sath render shuru kar rahi hoon:"
            st.markdown(reply)
            vres = _run_queued_video_render(
                prompt=combined_prompt,
                voice_override=v_voice,
                quality_preset=runtime_profile["default_video_quality"],
                format_override=v_fmt,
                render_mode="html_studio",
            )
            if vres.get("ok") and vres.get("mp4_path"):
                extra_video = vres["mp4_path"]
                st.success("✅ Video Ready!")
                st.video(extra_video)
            else:
                st.error(vres.get("message", "Unknown video error"))

            svc["convs"].add_turn("model", reply, source="aria")
            st.session_state.chat_history.append({"role": "assistant", "content": reply, "video_path": extra_video})
            return

        needs_tools = any(k in low_p for k in ("video", "reel", "short", "mausam", "weather", "research", "search", "news"))
        cf_url_now = settings.get("secondary_llm_url", "")
        cf_key_now = settings.get("secondary_llm_key", "")
        b_mode = settings.get("ai_brain_mode", "auto")
        can_cf_stream = (not needs_tools) and bool(cf_url_now and cf_key_now) and b_mode in ("auto", "cloudflare")

        reply = ""
        steps = []
        model_used = active_label
        streamed_ok = False

        hist_msgs = [
            {"role": "system", "content": "You are ARIA 7.0 PRO MAX, a smart, concise Pakistani AI assistant. Reply in natural Pakistani Roman Urdu if user writes Roman Urdu."}
        ]
        for m in st.session_state.chat_history[-6:]:
            hist_msgs.append({"role": m["role"], "content": m["content"]})

        if can_cf_stream:
            try:
                stream_cli = OpenAICompatibleProvider()
                reply = st.write_stream(
                    stream_cli.stream_chat_completion(
                        base_url=cf_url_now,
                        api_key=cf_key_now,
                        model_name=settings.get("secondary_llm_model", "auto") or "auto",
                        messages=hist_msgs,
                    )
                )
                if reply:
                    streamed_ok = True
                    model_used = f"Cloud Live Stream ({settings.get('secondary_llm_model', 'auto') or 'auto'})"
            except Exception as stream_exc:
                st.session_state["_last_cf_err"] = str(stream_exc)[:160]

        if (not streamed_ok) and (not needs_tools) and b_mode == "builtin_1gb":
            if runtime_profile["is_cloud"]:
                st.warning("Streamlit Cloud par CPU throttling se bachne ke liye Cloud AI mode recommended hai.")
            try:
                from ai.local_brain import get_local_brain

                lb_id = settings.get("local_brain_model", "qwen2.5-0.5b")
                reply = st.write_stream(
                    get_local_brain().stream_generate(
                        messages=hist_msgs,
                        model_id=lb_id,
                        temperature=0.35,
                        max_tokens=300,
                        auto_download=True,
                    )
                )
                if reply:
                    streamed_ok = True
                    model_used = f"Built-in CPU Stream ({lb_id})"
            except Exception:
                streamed_ok = False

        if not streamed_ok:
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
                    "Bilkul Boss! Video shuru karne se pehle mujhe bas **4 choti baatein** bata dein taake video bilkul aap ki marzi ke mutabiq bane:\n\n"
                    "1. **Topic / Idea:** Video kis topic ya kahani par banani hai?\n"
                    "2. **Title:** Koi khaas title rakhna hai ya main khud creative title likhoon?\n"
                    "3. **Format:** **Shorts / Reel (9:16)** chahiye ya **YouTube Landscape (16:9)**?\n"
                    "4. **Voice:** **Pakistani Urdu** (Asad / Uzma) ya **English** (Andrew / Ava)?\n\n"
                    "_Ya agar aap chahein to likh dein: **'khud hi sab decide kar ke bana do'** — main khud best topic, title aur theme chun kar bana doongi!_"
                )
                steps = []

            st.markdown(reply)

        cf_err_note = getattr(client.router, "last_cloud_error", "") or st.session_state.pop("_last_cf_err", "")
        if cf_err_note and "cloudflare" not in str(model_used).lower():
            st.caption(f"Engine: `{model_used}` • ⚠️ Cloudflare fallback reason: `{cf_err_note}`")
        else:
            st.caption(f"Engine: `{model_used}`")

        for step in steps:
            stype = str(step.get("type", "")).lower()
            if stype in ("ai_code_video", "create_video"):
                vprompt = step.get("prompt") or prompt_text
                v_voice, v_fmt = _parse_voice_and_format(vprompt)
                if step.get("format") and step.get("format") != "auto":
                    v_fmt = step["format"]
                vqual = step.get("quality") or runtime_profile["default_video_quality"]
                vres = _run_queued_video_render(
                    prompt=vprompt,
                    voice_override=v_voice,
                    quality_preset=vqual,
                    format_override=v_fmt,
                    render_mode="html_studio",
                    burn_captions=bool(step.get("burn_captions", True)),
                )
                if vres.get("ok") and vres.get("mp4_path"):
                    extra_video = vres["mp4_path"]
                    st.success("✅ Video Ready!")
                    st.video(extra_video)
                else:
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
# PAGE 2: PRO VIDEO STUDIO (QUALITY PRESETS + TASK QUEUE + GALLERY)
# ==================================================================
elif nav_page == "🎬 Video Studio":
    video_studio = get_video_studio()
    PRESETS = {
        "📱 Shorts / Reel (9:16)": {
            "format": "short_9_16",
            "mode": "html_studio",
            "web_media": False,
        },
        "📺 YouTube Video (16:9)": {
            "format": "long_16_9",
            "mode": "html_studio",
            "web_media": False,
        },
        "📰 News / Explainer": {
            "format": "long_16_9",
            "mode": "hybrid_pro",
            "web_media": True,
        },
    }

    st.markdown("#### 1. Video Topic likhein")
    v_prompt = st.text_area(
        "Topic / Script Prompt",
        value="",
        height=95,
        label_visibility="collapsed",
        placeholder="Example: 5 mind-blowing AI facts in 2026, ya apna koi bhi topic Urdu/English mein likhein...",
    )

    st.markdown("#### 2. Format, Quality Preset aur Voice chunein")
    p_col, q_col, v_col = st.columns([2, 1.3, 1.5])
    with p_col:
        preset_choice = st.radio(
            "Format Preset",
            options=list(PRESETS.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
    QUALITY_LABELS = {
        "economy": "⚡ Economy (480p • Low CPU)",
        "balanced": "⚖️ Balanced (720p • Recommended)",
        "high_quality": "💎 High Quality (1080p • Desktop)",
    }
    q_keys = list(QUALITY_LABELS.keys())
    default_q_idx = q_keys.index(runtime_profile["default_video_quality"])
    with q_col:
        v_quality = st.selectbox(
            "Quality Tier",
            options=q_keys,
            index=default_q_idx,
            format_func=lambda k: QUALITY_LABELS[k],
        )
    VOICE_CHOICES = {
        "en-US-AndrewMultilingualNeural": "🇺🇸 Andrew (Deep Male — English)",
        "en-US-AvaMultilingualNeural": "🇺🇸 Ava (Natural Female — English)",
        "ur-PK-AsadNeural": "🇵🇰 Asad (Male — Pakistani Urdu)",
        "ur-PK-UzmaNeural": "🇵🇰 Uzma (Female — Pakistani Urdu)",
    }
    with v_col:
        v_voice = st.selectbox(
            "Studio Narrator Voice",
            options=list(VOICE_CHOICES.keys()),
            format_func=lambda k: VOICE_CHOICES[k],
            index=0,
        )
    p_cfg = PRESETS[preset_choice]

    v_format = p_cfg["format"]
    v_mode = p_cfg["mode"]
    web_media = p_cfg["web_media"]
    v_title = ""
    v_ref_url = ""
    v_fps = 24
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
        v_fps = rc2.selectbox("Frame Rate", [20, 24, 30], index=1, format_func=lambda x: f"{x} FPS")

    if st.button("🚀 Generate HD Video", type="primary", use_container_width=True):
        if not v_prompt.strip():
            st.warning("Pehle video ka topic ya script prompt likhein.")
            st.stop()

        res = _run_queued_video_render(
            prompt=v_prompt,
            voice_override=v_voice,
            quality_preset=v_quality,
            format_override=v_format,
            render_mode=v_mode,
            burn_captions=burn_caps,
            include_music=inc_music,
            fetch_web_media=web_media,
            custom_title=v_title,
            fps=v_fps,
            reference_url=v_ref_url,
        )

        if res.get("ok") and res.get("mp4_path"):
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
            if res.get("ai_code"):
                is_html = "<html" in res["ai_code"].lower()
                label = "🌐 View Generated HTML5 / CSS3 / JS Code" if is_html else "🐍 View Generated Motion Code"
                with st.expander(label):
                    st.code(res["ai_code"], language="html" if is_html else "python")
                    if is_html:
                        st.download_button(
                            "⬇️ Download HTML5 Scene (.html)",
                            data=res["ai_code"],
                            file_name="aria_video_scene.html",
                            mime="text/html",
                        )
        else:
            st.error(res.get("message", "Video generation failed."))

    st.divider()
    st.markdown("#### 📁 Recent Videos")
    projects = video_studio.list_projects(limit=6)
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


# ==================================================================
# PAGE 3: AUTO-EDITOR
# ==================================================================
elif nav_page == "✂️ Auto-Editor":
    st.markdown("Apni raw video upload karein — ARIA khud silence cut, color grade aur audio master kar degi.")
    up_vid = st.file_uploader("Upload Video (MP4 / MOV / MKV)", type=["mp4", "mov", "mkv"])

    c1, c2, c3 = st.columns(3)
    ae_aspect = c1.selectbox("Target Format", ["auto", "9:16", "16:9"])
    ae_title = c2.text_input("Title Overlay (Optional)", placeholder="e.g. My Reel")
    ae_silence = c3.checkbox("Auto Jump-Cuts (Remove Silence)", value=True)

    if up_vid and st.button("✨ Auto-Edit Video", type="primary", use_container_width=True):
        from video_studio.auto_editor import auto_edit_video_file

        enq = task_queue.enqueue(
            session_id=st.session_state.session_id,
            task_type="auto_edit",
            title=f"Auto-Edit: {up_vid.name}",
            payload={"name": up_vid.name, "size": up_vid.size, "aspect": ae_aspect, "title": ae_title},
            priority=4,
            max_retries=0,
            timeout_sec=240,
            dedup_window_sec=15,
        )
        if enq["duplicate"]:
            st.info(f"Duplicate rerun prevented — task `{enq['task']['task_id']}` status: `{enq['task']['status']}`")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(up_vid.read())
                tmp_path = tmp.name

            def _ae_fn(report_prog, is_cancelled):
                report_prog(0.3, "FFmpeg auto-editing...")
                return auto_edit_video_file(
                    input_path=tmp_path,
                    target_aspect=ae_aspect,
                    title=ae_title,
                    remove_silence=ae_silence,
                    gemini_client=client,
                )

            with st.spinner("FFmpeg se video auto-edit ho rahi hai..."):
                out = task_queue.execute_task(enq["task"]["task_id"], _ae_fn)
            try:
                os.remove(tmp_path)
            except Exception:
                pass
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
                        if uf.name.lower().endswith(".zip"):
                            try:
                                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                                    for zname in zf.namelist()[:20]:
                                        if zname.endswith("/") or zname.startswith("__MACOSX"):
                                            continue
                                        if any(zname.lower().endswith(ext) for ext in (".html", ".css", ".js", ".ts", ".py", ".php", ".json", ".sql", ".md")):
                                            txt = zf.read(zname).decode("utf-8", errors="replace")[:8000]
                                            file_chunks.append(f"=== FILE: {zname} ===\n{txt}")
                            except Exception:
                                pass
                        else:
                            txt = raw_bytes.decode("utf-8", errors="replace")[:12000]
                            file_chunks.append(f"=== FILE: {uf.name} ===\n{txt}")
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
# PAGE 5: BRAIN, TASK MONITOR & REAL DIAGNOSTICS
# ==================================================================
elif nav_page == "⚙️ Brain & Settings":
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 🧠 AI Brain Configuration")
        mode_options = ["auto", "cloudflare", "builtin_1gb", "gemini"]
        cur_mode = settings.get("ai_brain_mode", "auto")
        if cur_mode not in mode_options:
            cur_mode = "auto"

        brain_mode = st.selectbox(
            "Active Brain Mode",
            options=mode_options,
            index=mode_options.index(cur_mode),
            format_func=lambda x: {
                "auto": "Auto (Cloudflare Multi-Brain -> Optional Gemini)",
                "cloudflare": "Cloudflare AI (Intent-Routed Multi-Brain)",
                "builtin_1gb": "Built-in 1GB Brain (Desktop / Manual Only)",
                "gemini": "Google Gemini API",
            }[x],
        )

        provider_preset = st.selectbox(
            "Quick Cloud API Preset",
            ["Custom / Keep Current", "ARIA Cloudflare Worker (Free 10k/day)", "Groq Ultra-Fast 70B (Free API Key)", "OpenRouter (Free Models)"],
            index=0,
        )
        preset_urls = {
            "ARIA Cloudflare Worker (Free 10k/day)": "https://aria-cloudflare-ai-api.ah6344892.workers.dev/v1",
            "Groq Ultra-Fast 70B (Free API Key)": "https://api.groq.com/openai/v1",
            "OpenRouter (Free Models)": "https://openrouter.ai/api/v1",
        }
        cur_url_val = preset_urls.get(provider_preset, settings.get("secondary_llm_url", "https://aria-cloudflare-ai-api.ah6344892.workers.dev/v1"))
        cf_url = st.text_input("Cloudflare / OpenAI-Compatible URL (/v1)", value=cur_url_val)
        cf_models_list = [
            "auto",
            "llama-3.1-8b",
            "qwen3-30b",
            "llama-3.3-70b",
            "qwen-2.5-coder-32b",
            "qwq-32b",
            "llama-4-scout-17b",
            "qwen-2.5-72b",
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
        cur_timeout = int(float(settings.get("api_timeout_sec", "180") or "180"))
        api_timeout = st.slider("API Timeout (seconds)", min_value=45, max_value=300, value=max(45, min(300, cur_timeout)), step=15)
        def_city = st.text_input("Default Weather City", value=settings.get("default_city", "Taunsa, Pakistan"))

        if st.button("💾 Save Settings", type="primary", use_container_width=True):
            os.environ["ARIA_API_TIMEOUT"] = str(api_timeout)
            settings.update_many(
                {
                    "ai_brain_mode": brain_mode,
                    "secondary_llm_url": cf_url.strip(),
                    "secondary_llm_model": cf_model.strip() or "auto",
                    "secondary_llm_key": cf_key.strip(),
                    "gemini_api_key": gem_key.strip(),
                    "gemini_model": gem_model.strip() or "gemini-2.5-flash",
                    "api_timeout_sec": str(api_timeout),
                    "default_city": def_city.strip() or "Taunsa, Pakistan",
                }
            )
            get_cached_cf_status.clear()
            st.success("Settings saved!")
            st.rerun()

        if st.button("⚡ Test Cloudflare Worker Connection", use_container_width=True):
            try:
                from utils.diagnostics import probe_cloudflare_api

                probe = probe_cloudflare_api(cf_url.strip(), cf_key.strip(), timeout=8.0)
                st.write(f"Probe: `{probe['status']}` — {probe['detail']}")
                test_cli = OpenAICompatibleProvider()
                ans, mod = test_cli.generate(
                    base_url=cf_url.strip(),
                    api_key=cf_key.strip(),
                    model_name=cf_model,
                    system_prompt="Reply in 5 words in Roman Urdu.",
                    user_prompt="Assalam-o-Alaikum, test check",
                    timeout_sec=25.0,
                )
                st.success(f"✅ Cloudflare Working! ({mod}): {ans}")
            except Exception as tex:
                st.error(f"❌ Cloudflare Error: {tex}")

    with col_right:
        st.markdown("#### 🩺 Real System Diagnostics")
        if st.button("Run Live Health Check", use_container_width=True):
            from utils.diagnostics import run_health_checks

            rep = run_health_checks(
                settings.get_all(),
                db=svc["db"],
                gemini_client=client,
                task_queue=task_queue,
            )
            for k, v in rep.items():
                icon = "✅" if v.get("ok") else "⚠️"
                st.write(f"{icon} **{k}** (`{v.get('status')}`): {v.get('detail')}")

        st.divider()
        st.markdown("#### 📋 Task Queue Monitor")
        recent_tasks = task_queue.list_tasks(session_id=st.session_state.session_id, limit=10)
        if not recent_tasks:
            st.caption("Is session mein abhi koi background/video task run nahi hua.")
        else:
            for t in recent_tasks:
                st.write(
                    f"**{t['title']}** — `{t['status']}` ({int(float(t.get('progress', 0)) * 100)}%) • {t.get('progress_msg', '')}"
                )

        st.divider()
        st.markdown("#### 📦 Built-in 1GB Brain (Desktop / Manual)")
        if runtime_profile["is_cloud"]:
            st.caption("Streamlit Cloud par CPU throttling se bachne ke liye 1GB local brain auto-disabled hai.")
        else:
            from ai.local_brain import LOCAL_BRAIN_CATALOG, get_local_brain

            lb_options = list(LOCAL_BRAIN_CATALOG.keys())
            cur_lb = settings.get("local_brain_model", "qwen2.5-1.5b")
            if cur_lb not in lb_options:
                cur_lb = lb_options[0]
            lb_model = st.selectbox("1GB Brain Model", options=lb_options, index=lb_options.index(cur_lb))
            lb_stat = get_local_brain().get_status_summary(lb_model)
            st.info(f"**Status:** {lb_stat['status']} — {lb_stat['detail']}")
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
