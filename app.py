import io, os, json, math, re
import numpy as np
import pandas as pd
import streamlit as st

# ---- OpenAI (Chat Completions) ----
from dotenv import load_dotenv
load_dotenv()
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # handled below

# =========================
# Config
# =========================
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 45),
}

RUBRIC = {
  "band_interpretation": {
    "delta": "In awake baseline, notable delta usually reflects movement/eyeblink artifacts or drowsiness, not alertness.",
    "theta": "Higher theta suggests drowsiness, mind-wandering, or reduced vigilance.",
    "alpha": "Higher alpha (8–12 Hz) suggests relaxed, quiet wakefulness; often seen in eyes-closed calm states.",
    "beta": "Higher beta (13–30 Hz) suggests cognitive effort and/or arousal; can align with stress/tension when elevated.",
    "gamma": "Gamma (30–45 Hz here) is often low; spikes can be EMG contamination."
  },
  "thresholds_rel": {
    "delta_hi": 0.20, "theta_hi": 0.25, "alpha_hi": 0.30, "beta_hi": 0.27, "gamma_hi": 0.12
  },
  "language_rules": [
    "Use ONLY the provided numbers; do not invent values.",
    "If a metric is missing, say 'not available'.",
    "Never diagnose; use phrasing like 'consistent with', 'may indicate', 'suggests'.",
    "If artifacts were flagged or delta is high, lead with data quality caveat.",
    "Prefer concrete lines like: 'alpha mean=0.28 (relative), peak ~10.5 Hz'."
  ]
}

# =========================
# Helpers: EEG processing
# =========================
def _find_time_col(cols):
    pats = [r"time", r"timestamp", r"seconds", r"ms", r"sample_time"]
    cands = [c for c in cols if any(re.search(p, str(c), re.I) for p in pats)]
    return cands[0] if cands else None

def _detect_channels(df):
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    time_col = _find_time_col(df.columns)
    exclude = set([time_col]) if time_col else set()
    meta = [r"(event|marker|trigger|flag)",
            r"(ecg|emg|eog|ppg|imped)",
            r"(gyro|accel)",
            r"(depth|dive|ascent|descent|surface|temp)"]
    chans = []
    for c in num:
        if any(re.search(p, str(c), re.I) for p in meta): continue
        if c not in exclude: chans.append(c)
    return chans

def _normalize_time(df, time_col):
    if not time_col:
        n = len(df)
        return np.arange(n, dtype=float), 1.0  # fallback 1 Hz
    t_raw = df[time_col].astype(float).to_numpy()
    diffs = np.diff(t_raw)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs)==0 or np.nanmedian(np.abs(diffs))==0:
        return np.arange(len(df), dtype=float), 1.0
    md = float(np.nanmedian(np.abs(diffs)))
    span = float(np.nanmax(t_raw) - np.nanmin(t_raw))
    if 5 <= md <= 50 and span > 1000:  # likely ms
        t = (t_raw - t_raw[0]) / 1000.0
        fs = round(1000.0 / md, 3)
        return t, fs
    t = t_raw - t_raw[0]
    fs = round(1.0 / md, 3)
    return t, fs

def _welch(x, fs, nperseg=None):
    # Minimal Welch using numpy FFT-based windowed segments (fallback if SciPy not installed)
    # If SciPy is available, prefer: from scipy.signal import welch
    try:
        from scipy.signal import welch as sp_welch
        f, p = sp_welch(x, fs=fs, nperseg=nperseg or min(int(fs*2), len(x)))
        return f, p
    except Exception:
        x = np.asarray(x, float)
        n = len(x)
        if n < 8:
            return np.array([]), np.array([])
        seg = nperseg or min(int(fs*2), n//2)
        step = seg//2
        if seg < 8:
            seg = min(n, 256)
            step = seg//2
        window = np.hanning(seg)
        psd = None
        count = 0
        for start in range(0, n - seg + 1, step):
            chunk = x[start:start+seg]
            chunk = chunk - np.mean(chunk)
            X = np.fft.rfft(chunk * window)
            this_psd = (np.abs(X)**2) / (fs * np.sum(window**2))
            if psd is None:
                psd = this_psd
            else:
                psd = psd + this_psd
            count += 1
        psd = psd / max(count,1)
        freqs = np.fft.rfftfreq(seg, d=1.0/fs)
        return freqs, psd

def _bandpower_welch(x, fs, fmin, fmax):
    f, p = _welch(x, fs)
    if len(f)==0: return np.nan
    idx = (f >= fmin) & (f <= fmax)
    if not np.any(idx): return np.nan
    return float(np.trapz(p[idx], f[idx])), f, p

def _alpha_peak_from_psd(f, p):
    idx = (f >= 8) & (f <= 13)
    if not np.any(idx): return None
    sf, sp = f[idx], p[idx]
    return float(sf[np.argmax(sp)])

def preprocess_and_features(file_bytes: bytes, filename: str):
    # 1) Read
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    elif filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        raise ValueError("Unsupported file type. Please upload .csv or .xlsx")

    # 2) Clean
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if df.empty:
        raise ValueError("File contains no usable rows after cleaning.")

    # 3) Time & channels
    time_col = _find_time_col(df.columns)
    channels = _detect_channels(df)
    if not channels:
        raise ValueError("No EEG numeric channels detected.")
    t, fs = _normalize_time(df, time_col)
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0

    # 4) Detrend (remove DC)
    data = df[channels].apply(pd.to_numeric, errors="coerce")
    data = data - data.mean()

    # 5) Optional filters (simple toggle)
    # You can add Streamlit controls to enable/disable band-pass/notch if you want.
    filtered = data  # keep it simple for MVP

    # 6) Bandpowers + alpha peaks + simple artifacts
    band_abs = {ch: {} for ch in channels}
    band_rel = {ch: {} for ch in channels}
    alpha_peaks = {}
    artifact = {"flatline_channels": [], "line_noise_flag": False, "spike_like": {}}

    for ch in channels:
        x = filtered[ch].to_numpy(dtype=float)
        # Artifacts
        if float(np.var(x)) < 1e-6:
            artifact["flatline_channels"].append(ch)
        z = (x - np.mean(x)) / (np.std(x) + 1e-12)
        artifact["spike_like"][ch] = float(np.mean(np.abs(z) > 5))

        # PSD & bandpowers
        total_pow = 0.0
        last_psd = (None, None)
        for name, (f1, f2) in BANDS.items():
            pwr, f, p = _bandpower_welch(x, fs, f1, f2)
            band_abs[ch][name] = pwr
            total_pow += 0 if (pwr is None or math.isnan(pwr)) else pwr
            last_psd = (f, p)
        # relative
        for name in BANDS.keys():
            v = band_abs[ch][name]
            band_rel[ch][name] = (v / total_pow) if total_pow and v is not None else None

        # alpha peak
        f, p = last_psd
        alpha_peaks[ch] = _alpha_peak_from_psd(f, p) if f is not None else None

    # channel-mean relative bands
    rel_means = {}
    for name in BANDS.keys():
        vals = [band_rel[ch][name] for ch in channels if band_rel[ch][name] is not None]
        rel_means[name] = float(np.mean(vals)) if len(vals) else None

    # aggregate artifact flags
    line_noise_flag = False  # (optional) compute 50/60 Hz bin ratio if you want
    artifact["line_noise_flag"] = line_noise_flag

    # pack summary (what we’ll pass to LLM too)
    summary = {
        "fs_hz": float(fs),
        "duration_s": float(round(duration,3)),
        "channels": channels,
        "relative_band_means": rel_means,
        "alpha_peaks_hz": {k:(None if (v is None or (isinstance(v,float) and math.isnan(v))) else float(v))
                           for k,v in alpha_peaks.items()},
        "artifact_notes": (
            ["Possible flatline: " + ", ".join(artifact["flatline_channels"])] if artifact["flatline_channels"] else
            (["Line noise present"] if artifact["line_noise_flag"] else ["No major artifact risks detected by simple checks."])
        )
    }
    return summary, filtered
# =========================


def call_llm(summary_json: dict, mode: str = "diver"):
    """Call OpenAI Chat Completions to produce a structured natural-language summary."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return None, "OpenAI client not available. Set OPENAI_API_KEY in environment or .env."

    client = OpenAI(api_key=api_key)

    def system_prompt():
        base = (
            "You summarize PRE-DIVE AWAKE EEG for freedivers under psychiatrist supervision. "
            "Follow the provided rubric and thresholds. STRICT RULES: "
            "• Use ONLY the provided numbers; do not invent values. "
            "• If a metric is missing, say 'not available'. "
            "• In awake EEG, elevated delta typically reflects movement/blink artifacts or drowsiness, NOT alertness. "
            "• Prefer concrete lines like 'alpha mean=0.28 (relative), peak ~10.5 Hz'. "
            "• Never diagnose; always include a brief caveat to consult the supervising psychiatrist."
        )
        if mode == "diver":
            return base + " Write 4–6 plain-language bullets for a non-technical diver."
        else:
            return base + " Write a concise clinician note (<180 words) plus 3–5 bullets."

    schema = {
        "name": f"{mode}_summary_schema",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "metrics": {
                    "type": "object",
                    "properties": {
                        "fs_hz": {"type": ["number","null"]},
                        "duration_s": {"type": ["number","null"]},
                        "relative_band_means": {"type": "object"},
                        "alpha_peaks_hz": {"type": "object"}
                    },
                    "required": ["relative_band_means","alpha_peaks_hz"]
                },
                "bullets": {"type":"array","items":{"type":"string"},"minItems":3,"maxItems":6},
                "artifacts": {"type":"array","items":{"type":"string"}},
                "caveat": {"type":"string"}
            },
            "required": ["summary","metrics","bullets","caveat"],
            "additionalProperties": False
        }
    }

    messages = [
        {"role":"system","content": system_prompt()},
        {"role":"user","content":
            "Use the derived EEG data and rubric to return ONLY one JSON object matching the schema.\n\n"
            + json.dumps({"summary_json": summary_json, "rubric": RUBRIC})
        }
    ]

    # Try Structured Outputs
    try:
        resp = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            response_format={"type":"json_schema","json_schema": schema},
            temperature=0.1
        )
        text = resp.choices[0].message.content
    except Exception:
        # Fallback to JSON object mode
        resp = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages + [{"role":"system","content":"If schema fails, still return one valid JSON object."}],
            response_format={"type":"json_object"},
            temperature=0.1
        )
        text = resp.choices[0].message.content

    # Tiny safety net: if delta dominates, avoid 'alertness'
    try:
        obj = json.loads(text)
        rel = obj.get("metrics",{}).get("relative_band_means",{})
        if rel and max(rel, key=rel.get) == "delta":
            obj["summary"] = obj.get("summary","").replace("alertness", "artifacts or drowsiness")
            obj["bullets"] = [b.replace("alertness","artifacts or drowsiness") for b in obj.get("bullets",[])]
        text = json.dumps(obj, indent=2)
    except Exception:
        pass

    return text, None


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Pre-Dive EEG Summary", page_icon="🧠", layout="centered")
st.title("🧠 Pre-Dive EEG Summary (Simple MVP)")

st.write("Upload a **CSV/XLSX** EEG file (pre-dive, awake). The app computes band powers and generates a plain-language summary.")
uploaded = st.file_uploader("Upload EEG file", type=["csv","xlsx","xls"])

mode = st.radio("Summary style", ["diver","clinician"], horizontal=True)
run_btn = st.button("Analyze")

if uploaded and run_btn:
    try:
        # Process EEG
        summary_json, filtered_df = preprocess_and_features(uploaded.read(), uploaded.name)

        # Show quick metrics
        st.subheader("Computed Metrics")
        col1, col2 = st.columns(2)
        with col1:
            st.json({
                "fs_hz": summary_json["fs_hz"],
                "duration_s": summary_json["duration_s"],
                "channels": summary_json["channels"]
            })
        with col2:
            st.json({"relative_band_means": summary_json["relative_band_means"]})

        st.write("Alpha peaks (Hz) by channel:")
        st.json(summary_json["alpha_peaks_hz"])
        st.write("Artifact notes:")
        st.json(summary_json["artifact_notes"])

        # Call LLM (optional; shows a warning if key missing)
        llm_text, err = call_llm(summary_json, mode=mode)
        if err:
            st.warning(err)
        else:
            st.subheader("AI-Generated Summary")
            st.code(llm_text, language="json")

        # Optional: show small bar chart of relative bands
        st.subheader("Average Relative Band Powers")
        rel = summary_json["relative_band_means"]
        if rel and any(v is not None for v in rel.values()):
            chart_df = pd.DataFrame({"band": list(rel.keys()), "relative_power": [rel[k] for k in rel.keys()]})
            st.bar_chart(chart_df.set_index("band"))
        else:
            st.info("Relative band means not available.")

        # Downloads
        st.subheader("Download")
        st.download_button("Download JSON Summary", data=json.dumps(summary_json, indent=2),
                           file_name="eeg_summary.json", mime="application/json")
        if llm_text:
            st.download_button("Download AI Summary (JSON)", data=llm_text,
                               file_name=f"llm_{mode}_summary.json", mime="application/json")

    except Exception as e:
        st.error(f"Processing failed: {e}")
