import io
import json
import time
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Instant Transcriber", layout="wide")

st.title("⚡ Instant Audio Transcriber (High-Accuracy)")
st.caption("Upload audio → transcript in seconds. Optional speaker labels + summary.")

# -----------------------
# API key handling
# -----------------------
# Best practice for Streamlit Cloud:
# - Set OPENAI_API_KEY in Streamlit Secrets OR environment variables.
# This field is just a fallback for local testing.
api_key = st.secrets.get("OPENAI_API_KEY", None) if hasattr(st, "secrets") else None
api_key_input = st.text_input("OpenAI API Key (only needed if not set in Secrets)", type="password")
api_key = api_key or api_key_input

if not api_key:
    st.info("Add your API key to Streamlit Secrets as OPENAI_API_KEY (recommended), or paste it above.")
    st.stop()

client = OpenAI(api_key=api_key)

# -----------------------
# Controls
# -----------------------
with st.sidebar:
    st.header("Settings")

    quality = st.selectbox(
        "Transcription model",
        [
            ("Fast + strong accuracy", "gpt-4o-mini-transcribe"),
            ("Highest accuracy", "gpt-4o-transcribe"),
            ("Speaker labels (diarize)", "gpt-4o-transcribe-diarize"),
        ],
        format_func=lambda x: x[0],
    )
    model = quality[1]

    language = st.text_input("Language (optional, e.g., en, fr). Leave blank for auto-detect.", value="")

    do_summary = st.toggle("Generate summary + action items", value=True)
    summary_model = st.selectbox("Summary model", ["gpt-4o-mini", "gpt-4o"], index=0)

    st.caption("Tip: Diarization is slower but great for interviews/meetings.")

# -----------------------
# Upload
# -----------------------
uploaded = st.file_uploader(
    "Upload audio/video",
    type=["mp3", "wav", "m4a", "mp4", "webm", "ogg", "flac", "mpeg", "mpga"],
)

if not uploaded:
    st.stop()

file_bytes = uploaded.read()
file_obj = io.BytesIO(file_bytes)
file_obj.name = uploaded.name  # important: some clients expect a filename

# -----------------------
# Transcribe
# -----------------------
st.subheader("Transcript")

colA, colB = st.columns([2, 1])

with colB:
    start_btn = st.button("🚀 Transcribe now", type="primary", use_container_width=True)

if not start_btn:
    st.stop()

progress = st.progress(0, text="Starting…")
t0 = time.time()

# API parameters vary by model; keep it robust.
# Create transcription docs: models include gpt-4o-mini-transcribe, gpt-4o-transcribe, gpt-4o-transcribe-diarize. :contentReference[oaicite:3]{index=3}
params = {
    "model": model,
    "file": file_obj,
}
if language.strip():
    params["language"] = language.strip()

# For diarize, request diarized_json to get speaker segments. :contentReference[oaicite:4]{index=4}
if model == "gpt-4o-transcribe-diarize":
    params["response_format"] = "diarized_json"
else:
    params["response_format"] = "json"

progress.progress(20, text="Uploading audio + transcribing…")
tx = client.audio.transcriptions.create(**params)
progress.progress(75, text="Formatting output…")

# Normalize response
transcript_text = ""
segments = None

# The SDK returns objects; handle both dict-like and object-like shapes.
if hasattr(tx, "text"):
    transcript_text = tx.text or ""
elif isinstance(tx, dict) and "text" in tx:
    transcript_text = tx.get("text", "")
else:
    # diarized_json may contain segments + combined transcript fields
    if isinstance(tx, dict):
        transcript_text = tx.get("transcript", "") or tx.get("text", "") or ""
        segments = tx.get("segments", None)

# If diarized model, it returns segments with speakers (per docs). :contentReference[oaicite:5]{index=5}
if model == "gpt-4o-transcribe-diarize":
    # Try to extract segments from object
    if segments is None and hasattr(tx, "segments"):
        segments = tx.segments
    if not transcript_text and hasattr(tx, "transcript"):
        transcript_text = tx.transcript

elapsed = time.time() - t0
progress.progress(100, text=f"Done in {elapsed:.1f}s ✅")
progress.empty()

# -----------------------
# Display transcript
# -----------------------
with colA:
    if model == "gpt-4o-transcribe-diarize" and segments:
        st.markdown("**Speaker-labeled transcript (segments):**")
        lines = []
        for seg in segments:
            # seg can be dict or object; handle both
            speaker = seg.get("speaker") if isinstance(seg, dict) else getattr(seg, "speaker", "Speaker")
            text = seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "")
            start = seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", None)
            end = seg.get("end") if isinstance(seg, dict) else getattr(seg, "end", None)
            ts = ""
            if start is not None and end is not None:
                ts = f"({start:.1f}–{end:.1f}s) "
            lines.append(f"**{speaker}** {ts}{text}")
        st.write("\n\n".join(lines))
    else:
        st.text_area("Transcript", value=transcript_text, height=320)

    st.download_button(
        "⬇️ Download transcript (.txt)",
        data=transcript_text.encode("utf-8"),
        file_name=f"{uploaded.name}.transcript.txt",
        mime="text/plain",
        use_container_width=True,
    )

    if model == "gpt-4o-transcribe-diarize":
        # Provide diarized JSON download too
        try:
            raw = tx.model_dump() if hasattr(tx, "model_dump") else tx
        except Exception:
            raw = tx
        st.download_button(
            "⬇️ Download diarized JSON",
            data=json.dumps(raw, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"{uploaded.name}.diarized.json",
            mime="application/json",
            use_container_width=True,
        )

# -----------------------
# Optional summary + action items
# -----------------------
if do_summary and transcript_text.strip():
    st.subheader("Summary + Action Items")

    with st.spinner("Generating summary…"):
        prompt = f"""
You are an expert note-taker. Summarize the following transcript clearly.

Return:
1) 5-bullet summary
2) Key decisions (if any)
3) Action items (with owners if mentioned)
4) Risks / open questions

Transcript:
{transcript_text}
"""
        summary = client.chat.completions.create(
            model=summary_model,
            messages=[
                {"role": "system", "content": "You produce concise, structured meeting notes."},
                {"role": "user", "content": prompt},
            ],
        )

    notes = summary.choices[0].message.content
    st.markdown(notes)
    st.download_button(
        "⬇️ Download notes (.md)",
        data=notes.encode("utf-8"),
        file_name=f"{uploaded.name}.notes.md",
        mime="text/markdown",
    )
