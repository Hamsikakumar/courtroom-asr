import math
import os
import sys
import tempfile
import time

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo_core as core  # noqa: E402

st.set_page_config(page_title="Courtroom transcription demo", layout="wide")

LANGS = {"English": "en", "Tamil": "ta", "Hindi": "hi"}
NAMES = {v: k for k, v in LANGS.items()}
AUDIO_TYPES = ["wav", "mp3", "flac", "ogg", "m4a"]


@st.cache_resource(show_spinner="Loading Whisper small (first time takes a moment)...")
def get_whisper():
    return core.load_whisper()


@st.cache_resource
def get_detector(lang):
    return core.load_detector(lang)


@st.cache_data
def get_glossary(lang):
    return core.load_glossary(lang)


@st.cache_data
def suggestions_for(text, lang, threshold):
    sugs = core.suggest_terms(text, get_glossary(lang), threshold)
    return core.format_suggestions(sugs)


def audio_path_from_inputs(uploaded, sample_path):
    """Returns (path, cleanup) for the chosen audio source."""
    if uploaded is not None:
        ext = os.path.splitext(getattr(uploaded, "name", "") or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
            f.write(uploaded.getvalue())
        return f.name, True
    if sample_path:
        return sample_path, False
    return None, False


st.title("Confidence-based selective verification for courtroom transcription")
st.caption(
    "Research prototype. Whisper small transcribes the audio, a detector trained on FLEURS "
    "read speech estimates which segments are most likely wrong, and the riskiest segments "
    "are queued for human review. Not evaluated on long courtroom audio. "
    "The language is selected, not detected."
)

with st.sidebar:
    lang_name = st.selectbox("Language of the audio", list(LANGS))
    lang = LANGS[lang_name]
    budget = st.slider("Review budget (% of segments)", 10, 50, 20, step=5)
    threshold = st.slider("Glossary similarity threshold", 0.70, 0.95, 0.80, step=0.05)
    st.markdown(
        "Segments outside the budget stay marked **unverified**. "
        "The transcript is never changed automatically; glossary hits are suggestions only."
    )

tab_live, tab_results = st.tabs(["Live demo", "Experiment results"])

# ------------------------------------------------------------------ live demo
with tab_live:
    sample_dir = os.path.join("data", "courtroom", lang)
    samples = []
    if os.path.isdir(sample_dir):
        samples = sorted(f for f in os.listdir(sample_dir)
                         if f.lower().endswith(tuple("." + t for t in AUDIO_TYPES)))

    source = st.radio(
        "Audio source",
        ["Record with microphone", "Upload a file", "Recorded courtroom-style sample"],
        horizontal=True,
    )

    chosen_file, sample = None, "(none)"
    if source == "Record with microphone":
        if hasattr(st, "audio_input"):
            chosen_file = st.audio_input(
                "Click the microphone, speak, then click stop. "
                "Speak in the language selected in the sidebar."
            )
            st.caption("Pause briefly between sentences so the audio is split into "
                       "segments. Allow microphone access if the browser asks.")
        else:
            st.warning("This Streamlit version has no microphone widget. "
                       "Run: python -m pip install --upgrade streamlit")
    elif source == "Upload a file":
        chosen_file = st.file_uploader("Upload audio", type=AUDIO_TYPES)
    else:
        sample = st.selectbox("Recorded courtroom-style sample", ["(none)"] + samples)

    run = st.button("Transcribe and rank segments", type="primary")

    if run:
        sample_path = None if sample == "(none)" else os.path.join(sample_dir, sample)
        path, cleanup = audio_path_from_inputs(chosen_file, sample_path)
        if path is None:
            st.warning("Record, upload or pick a sample first.")
        else:
            try:
                y = core.load_audio(path)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read this audio ({exc}). Try a .wav file.")
                y = None
            finally:
                if cleanup and os.path.exists(path):
                    os.remove(path)

            if y is not None:
                spans = core.split_audio(y)
                if not spans:
                    st.warning("No speech found in this audio.")
                else:
                    model = get_whisper()
                    progress = st.progress(0.0, text="Transcribing...")
                    rows, clips = [], []
                    for i, (s, e) in enumerate(spans):
                        clip = y[s:e]
                        segs, text = core.transcribe_chunk(model, clip, lang)
                        feats = core.chunk_features(segs, text, len(clip) / core.SR)
                        rows.append(dict(start_s=s / core.SR, end_s=e / core.SR,
                                         transcript=text, **feats))
                        clips.append(clip)
                        progress.progress((i + 1) / len(spans),
                                          text=f"Transcribed {i + 1}/{len(spans)} segments")
                    progress.empty()
                    df = pd.DataFrame(rows)
                    df["est_error_rate"] = core.predict_risk(get_detector(lang), df)
                    st.session_state["result"] = dict(
                        df=df, clips=clips, lang=lang, run_id=int(time.time() * 1000)
                    )

    res = st.session_state.get("result")
    if res is not None:
        rlang = res["lang"]
        rid = res["run_id"]
        if rlang != lang:
            st.info(f"Showing results for {NAMES[rlang]}. Press the button again "
                    f"to process audio as {lang_name}.")

        df = res["df"].copy()
        n = len(df)
        k = max(1, math.ceil(budget / 100 * n))
        order = df["est_error_rate"].sort_values(ascending=False).index.tolist()
        flagged = order[:k]
        df["status"] = ["NEEDS REVIEW" if i in flagged else "unverified" for i in df.index]
        df["suggestions"] = [suggestions_for(t, rlang, threshold) for t in df["transcript"]]

        m1, m2, m3 = st.columns(3)
        m1.metric("Segments", n)
        m2.metric("Sent for review", k)
        m3.metric("Highest estimated error rate",
                  f"{df['est_error_rate'].max() * 100:.0f}%")

        curve_path = os.path.join("results", f"selective_review_curve_{rlang}.csv")
        if os.path.exists(curve_path):
            curve = pd.read_csv(curve_path)
            row = curve.iloc[int(round(budget / 5))]
            st.info(
                f"On the {NAMES[rlang]} FLEURS test data (300 utterances), reviewing the top "
                f"{budget}% ranked by this detector lowers corpus WER from "
                f"{curve['random'].iloc[0] * 100:.1f}% to {row['detector'] * 100:.1f}% "
                f"(random review: {row['random'] * 100:.1f}%)."
            )

        st.subheader("All segments")
        show = df[["start_s", "end_s", "est_error_rate", "status",
                   "transcript", "suggestions"]].copy()
        show["start_s"] = show["start_s"].round(1)
        show["end_s"] = show["end_s"].round(1)
        show["est_error_rate"] = (show["est_error_rate"] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(show)

        st.subheader("Review queue (highest risk first)")
        for i in flagged:
            r = df.loc[i]
            title = (f"Segment {i + 1}  |  {r['start_s']:.1f}s to {r['end_s']:.1f}s  |  "
                     f"estimated error rate {r['est_error_rate'] * 100:.0f}%")
            with st.expander(title, expanded=True):
                st.audio(core.wav_bytes(res["clips"][i]), format="audio/wav")
                st.text_area("Transcript (edit to confirm or correct)",
                             value=r["transcript"], key=f"edit_{rid}_{i}")
                if r["suggestions"]:
                    st.caption("Glossary suggestions (spoken text -> legal term): "
                               + r["suggestions"])

        st.subheader("Transcript with verification status")
        lines = []
        for i, r in df.iterrows():
            stamp = f"[{r['start_s']:.1f}s]"
            if i in flagged:
                text = st.session_state.get(f"edit_{rid}_{i}", r["transcript"])
                lines.append(f"{stamp} (reviewed) {text}")
            else:
                lines.append(f"{stamp} (unverified) {r['transcript']}")
        st.text_area("Final transcript", value="\n".join(lines), height=220,
                     disabled=True)

        st.download_button("Download segments as CSV",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="segments.csv", mime="text/csv")

# ------------------------------------------------------------ experiment results
with tab_results:
    st.subheader("Selective review on FLEURS (300 utterances per language)")
    st.caption("Remaining corpus WER after the top X% of utterances are reviewed and "
               "perfectly corrected. Lower is better.")
    cols = st.columns(3)
    for col, code in zip(cols, ("ta", "hi", "en")):
        path = os.path.join("results", f"selective_review_curve_{code}.csv")
        col.markdown(f"**{NAMES[code]}**")
        if os.path.exists(path):
            curve = pd.read_csv(path)
            curve["review_pct"] = curve["review_fraction"] * 100
            col.line_chart(curve.set_index("review_pct")[
                ["random", "logprob_only", "detector", "oracle"]])
        else:
            col.write("Curve file not found.")

    st.markdown(
        "**Key numbers (Whisper small, FLEURS test)**\n"
        "- Baseline WER / CER: English 7.3% / 2.9%, Hindi 58.9% / 27.3%, "
        "Tamil 75.5% / 29.0%.\n"
        "- Detector AUROC vs average log-probability alone: Tamil 0.755 vs 0.652, "
        "Hindi 0.716 vs 0.627, English 0.698 vs 0.752.\n"
        "- Reviewing 20% of utterances: Tamil WER 75.5% to 50.5% (random 60.4%), "
        "Hindi 58.9% to 42.3% (random 47.1%), English 7.3% to 4.4% (random 5.8%).\n"
        "- In English, simple log-probability ranking is as good as the learned detector.\n\n"
        "**Courtroom-style test set (20 sentences per language, one speaker)**\n"
        "- English WER 4.7%; the detector transferred (AUROC 0.820).\n"
        "- Tamil WER 69.3% but CER 12.1%; the detector did not transfer (AUROC 0.300).\n"
        "- Glossary suggestion at similarity 0.80: all 6 misrecognized English terms got "
        "the correct suggestion; 21 of 34 in Tamil."
    )
    fig_path = os.path.join("results", "fig_selective_review.png")
    if os.path.exists(fig_path):
        st.image(fig_path)