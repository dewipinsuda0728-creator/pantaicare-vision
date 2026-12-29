"""
PantaiCare Vision — Streamlit prototype (Workstream A, BCM3273).

Run from the project root:
    streamlit run 03_Implementation/web_app/app.py

The app works fully offline: four coastal enhancement operators, on-the-fly
quality metrics, luminance histograms, pre-computed experiment tables/figures
and, if `ultralytics` + the bundled TACO weights are available, a YOLO11s
litter-detection demo.
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# If this file is executed with plain `python app.py`, explain how to launch
# this Streamlit app instead of silently doing nothing.
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    _IN_STREAMLIT = get_script_run_ctx() is not None
except Exception:  # pragma: no cover
    _IN_STREAMLIT = False
if not _IN_STREAMLIT:
    import sys as _sys
    print("This is a Streamlit app. Run it with:")
    print("    streamlit run 03_Implementation/web_app/app.py")
    raise SystemExit(0)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]
SCRIPTS = ROOT / "03_Implementation" / "Supporting_Scripts"
sys.path.insert(0, str(SCRIPTS))

from enhancement import DEFAULT_PARAMS, METHODS, enhance  # noqa: E402
from metrics import compute_metrics, original_metrics, to_luma  # noqa: E402

st.set_page_config(page_title="PantaiCare Vision", page_icon="🌊", layout="wide", initial_sidebar_state="expanded")

DATASET = ROOT / "02_Dataset"
TABLES = ROOT / "04_Results" / "Evaluation_Tables"
CHARTS = ROOT / "04_Results" / "Performance_Charts"
MODEL_PATH = ROOT / "03_Implementation" / "models" / "yolo_taco_v2_s640.pt"
CONDITIONS = ["Strong_Sunlight", "Dark_Shadows", "Cloudy", "After_Rain"]
COND_LABEL = {"Strong_Sunlight": "Strong sunlight", "Dark_Shadows": "Dark shadows",
              "Cloudy": "Cloudy / overcast", "After_Rain": "After rain", "Detection": "Litter detection"}
METHOD_INFO = {
    "GHE": ("Global Histogram Equalization — conventional baseline (CIELAB L*)",
            "One global CDF remaps every pixel with the same monotone function, flattened to a uniform histogram."),
    "CLAHE": ("CLAHE — proposed primary method (CIELAB L*)",
              "Local histograms on an 8×8 tile grid, clipped at β and interpolated bilinearly between tile centres."),
    "MSRCR": ("MSRCR — Multi-Scale Retinex with Colour Restoration (RGB)",
              "Three Gaussian surrounds (σ = 15, 80, 250 px) + colour restoration, then a robust 1–99 % stretch."),
    "AGC": ("Adaptive Gamma Correction with weighting distribution (CIELAB L*)",
            "Huang et al. (2013): weighted histogram CDF → per-tone γ(x), applied through a 256-entry LUT."),
}
METRIC_COLS = ["rms_contrast", "entropy", "ssim", "brightness", "highlight_clip_pct", "shadow_clip_pct",
               "shadow_lift", "colour_shift_ab", "sharpness_grad", "colourfulness"]
METRIC_LABEL = {
    "rms_contrast": "RMS contrast", "entropy": "Entropy (bits)", "ssim": "SSIM vs original",
    "brightness": "Mean luminance", "highlight_clip_pct": "Blown highlights (%)",
    "shadow_clip_pct": "Crushed shadows (%)", "shadow_lift": "Shadow lift (grey levels)",
    "colour_shift_ab": "Colour shift Δ(a*, b*)", "sharpness_grad": "Sobel sharpness",
    "colourfulness": "Colourfulness", "time_ms": "Latency (ms)",
}

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .pcv-hero {background: linear-gradient(120deg, #063b45 0%, #0b6e7f 55%, #d9a441 100%);
             padding: 1.15rem 1.4rem; border-radius: 14px; color: #ffffff; margin-bottom: 1rem;}
  .pcv-hero h1 {color: #ffffff; font-size: 2.0rem; margin: 0 0 .2rem 0;}
  .pcv-hero p {margin: 0; opacity: .92; font-size: .96rem;}
  .pcv-chip {display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35);
             border-radius:999px; padding:.12rem .6rem; margin:.35rem .3rem 0 0; font-size:.76rem;}
  .stTabs [data-baseweb="tab"] {font-weight: 600;}
  div[data-testid="stMetric"] {background: #f4f8f9; border: 1px solid #dbe7ea; border-radius: 10px; padding: .55rem .7rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="pcv-hero">
  <h1>🌊 PantaiCare Vision</h1>
  <p>Coastal image enhancement for AI-based beach-litter detection · Workstream A (Visual Telemetry &amp; Preprocessing)</p>
  <span class="pcv-chip">BCM3273 Multimedia Data Processing</span>
  <span class="pcv-chip">Pilot: Pantai Sepat, Kuantan</span>
  <span class="pcv-chip">Corridors: Teluk Cempedak Esplanade · Kuantan Waterfront · Pusat Bandaraya Kuantan</span>
  <span class="pcv-chip">GHE · CLAHE · MSRCR · AGC</span>
  <span class="pcv-chip">Offline, CPU-only prototype</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def load_rgb_file(path_str: str) -> np.ndarray:
    buf = np.fromfile(path_str, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def sample_catalogue():
    rows = []
    for cond in CONDITIONS:
        for f in sorted((DATASET / cond).glob("*.jpg")):
            rows.append((f"{COND_LABEL[cond]} · {f.stem}", str(f)))
    det = DATASET / "Detection_Set"
    if det.exists():
        for f in sorted(det.glob("*.jpg")):
            rows.append((f"Litter detection · {f.stem}", str(f)))
    return rows


@st.cache_data(show_spinner=False)
def read_csv_cached(path_str: str):
    return pd.read_csv(path_str)


@st.cache_resource(show_spinner=False)
def load_yolo():
    try:
        from ultralytics import YOLO
        if not MODEL_PATH.exists():
            return None, "YOLO weights not found at 03_Implementation/models/yolo_taco_v2_s640.pt"
        return YOLO(str(MODEL_PATH)), ""
    except Exception as e:  # pragma: no cover - optional feature
        return None, f"YOLO unavailable: {type(e).__name__}: {e}"


def run_enhance(rgb: np.ndarray, method: str, params: dict):
    t0 = time.perf_counter()
    out = enhance(rgb, method, **params)
    return out, (time.perf_counter() - t0) * 1000.0


def run_yolo(rgb: np.ndarray, model, conf: float):
    bgr = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    res = model.predict(bgr, imgsz=640, conf=conf, iou=0.5, device="cpu", verbose=False)[0]
    n = int(len(res.boxes)) if res.boxes is not None else 0
    if n == 0:
        return rgb.copy(), 0, float("nan"), "—"
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    names = model.names
    summary = "; ".join(f"{names[c]}:{int((clss == c).sum())}" for c in sorted(set(clss.tolist())))
    plotted = cv2.cvtColor(res.plot(conf=True, labels=True, boxes=True), cv2.COLOR_BGR2RGB)
    return plotted, n, float(confs.mean()), summary


def histogram_figure(orig: np.ndarray, outputs: dict):
    fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=110)
    colors = {"Original": "#6b7280", "GHE": "#d1495b", "CLAHE": "#00798c", "MSRCR": "#edae49", "AGC": "#6a4c93"}
    items = [("Original", orig)] + list(outputs.items())
    for name, img in items:
        y = to_luma(img)
        ax.hist(y.ravel(), bins=128, range=(0, 255), histtype="step" if name != "Original" else "stepfilled",
                lw=1.8, color=colors[name], alpha=0.95 if name == "Original" else 0.9, label=name, density=True)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Luminance Y (0–255)")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(fontsize=8, ncol=len(items), loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def metrics_frame(orig, outputs, times):
    rows = {}
    for name, img in outputs.items():
        m = compute_metrics(orig, img)
        m["time_ms"] = times[name]
        rows[name] = m
    return pd.DataFrame(rows).T


def show_image_row(images: dict, captions: dict, width=None):
    cols = st.columns(len(images))
    for col, (name, img) in zip(cols, images.items()):
        col.image(img, caption=captions.get(name, name), width="stretch")


# --------------------------------------------------------------------------- sidebar
catalogue = sample_catalogue()
tabs = st.tabs(["🔬 Live enhancement", "📊 Pre-computed results", "📚 Methods & notes"])

with st.sidebar:
    st.header("Controls")
    source = st.radio("Image source", ["Sample from PantaiCare dataset", "Upload an image"], key="source_mode")
    rgb = None
    source_label = ""
    if source.startswith("Sample"):
        labels = [c[0] for c in catalogue]
        pick = st.selectbox("Sample image (20 benchmark + 14 litter photos)", labels, key="sample")
        path = dict(catalogue)[pick]
        rgb = load_rgb_file(path)
        source_label = pick
    else:
        up = st.file_uploader("Upload a beach photo (JPG / PNG)", type=["jpg", "jpeg", "png"], key="upload")
        if up is not None:
            im = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
            if im.width > 1280:
                im = im.resize((1280, int(round(im.height * 1280 / im.width))), Image.LANCZOS)
            rgb = np.asarray(im)
            source_label = up.name

    st.divider()
    mode = st.radio("Processing mode", ["Single method", "Compare all four"], key="mode", horizontal=True)
    method = "CLAHE"
    params = {}
    if mode == "Single method":
        method = st.selectbox("Enhancement method", list(METHODS), index=1, key="method")
        if method == "CLAHE":
            params["clip_limit"] = st.slider("Clip limit β", 1.0, 4.0, 2.0, 0.25, key="clip")
            params["tile_grid"] = (st.select_slider("Tile grid (tiles per axis)", options=[4, 8, 16], value=8, key="tiles"),) * 2
        elif method == "AGC":
            params["alpha"] = st.slider("Weighting exponent α", 0.25, 1.5, 0.5, 0.05, key="alpha")
        elif method == "MSRCR":
            params["gain"] = st.slider("Gain G", 2.0, 8.0, 5.0, 0.5, key="gain")
            params["fast_blur"] = st.checkbox("Fast surround (down-sampled large σ)", value=True, key="fast_blur")

    st.divider()
    enable_yolo = st.checkbox("Run YOLO litter detector", value=False, key="enable_yolo",
                              help="YOLO11s fine-tuned on TACO (8 litter classes). Requires the bundled weights and ultralytics.")
    yolo_conf = st.slider("YOLO confidence threshold", 0.05, 0.60, 0.20, 0.05, key="yolo_conf", disabled=not enable_yolo)
    st.caption("All processing runs on this machine. Nothing is uploaded.")
    st.caption("Privacy-by-design: frames are processed in RAM for inference/enhancement; no raw frame is stored or transmitted by default (PDPA 2010 / Kuantan Smart City governance).")


# --------------------------------------------------------------------------- tab 1
with tabs[0]:
    if rgb is None:
        st.info("Choose a sample image or upload a coastal photo from the sidebar to begin.")
    else:
        h, w = rgb.shape[:2]
        st.caption(f"**Source:** {source_label}  ·  {w} × {h} px")
        yolo_notice = ""
        model = None
        if enable_yolo:
            model, yolo_notice = load_yolo()
            if model is None:
                st.warning(yolo_notice)

        if mode == "Single method":
            out, dt = run_enhance(rgb, method, params)
            outputs = {method: out}
            times = {method: dt}
            metrics = metrics_frame(rgb, outputs, times)
            row = metrics.loc[method]
            om = original_metrics(rgb)

            c1, c2 = st.columns(2)
            c1.image(rgb, caption="Original", width="stretch")
            c2.image(out, caption=f"{method} — {dt:.1f} ms on this CPU", width="stretch")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("RMS contrast", f"{row['rms_contrast']:.1f}", f"{row['rms_contrast'] - om['rms_contrast']:+.1f}")
            m2.metric("Entropy (bits)", f"{row['entropy']:.2f}", f"{row['entropy'] - om['entropy']:+.2f}")
            m3.metric("SSIM vs original", f"{row['ssim']:.3f}")
            m4.metric("Mean luminance", f"{row['brightness']:.1f}", f"{row['brightness'] - om['mean_luma']:+.1f}")
            m5.metric("Shadow lift", f"{row['shadow_lift']:.1f}" if pd.notna(row["shadow_lift"]) else "n/a")
            m6.metric("Blown highlights", f"{row['highlight_clip_pct']:.2f} %", f"{row['highlight_clip_pct'] - om['highlight_clip_pct']:+.2f} pp",
                      delta_color="inverse")

            a, b = st.columns([1.15, 1.0])
            with a:
                st.markdown("**Luminance distribution**")
                st.pyplot(histogram_figure(rgb, outputs), width="stretch")
            with b:
                st.markdown("**Quality metrics (vs original)**")
                disp = pd.DataFrame({
                    "Original": [om.get(k, np.nan) for k in METRIC_COLS],
                    method: [row[k] for k in METRIC_COLS],
                    "Δ": [row[k] - om[k] if pd.notna(om.get(k, np.nan)) else np.nan for k in METRIC_COLS],
                }, index=[METRIC_LABEL[k] for k in METRIC_COLS])
                st.dataframe(disp.style.format("{:.3f}"), width="stretch", height=372)
            with st.expander("Method note"):
                title, desc = METHOD_INFO[method]
                st.markdown(f"**{title}**  \n{desc}")

            if model is not None:
                st.markdown("---")
                st.markdown(f"**YOLO litter detector · confidence ≥ {yolo_conf:.2f}** (model reports mAP50 = 0.265 on TACO; treat boxes as tentative)")
                ann_o, n_o, c_o, s_o = run_yolo(rgb, model, yolo_conf)
                ann_e, n_e, c_e, s_e = run_yolo(out, model, yolo_conf)
                d1, d2 = st.columns(2)
                d1.image(ann_o, caption=f"Original — {n_o} detections" + (f", mean conf {c_o:.2f}" if n_o else ""), width="stretch")
                d2.image(ann_e, caption=f"{method} — {n_e} detections" + (f", mean conf {c_e:.2f}" if n_e else ""), width="stretch")
                st.dataframe(pd.DataFrame([
                    {"input": "Original", "detections": n_o, "mean_confidence": c_o, "classes": s_o},
                    {"input": method, "detections": n_e, "mean_confidence": c_e, "classes": s_e},
                ]).style.format({"mean_confidence": "{:.3f}"}), width="stretch", hide_index=True)
        else:
            outputs, times = {}, {}
            for m in METHODS:
                outputs[m], times[m] = run_enhance(rgb, m, {})
            metrics = metrics_frame(rgb, outputs, times)
            om = original_metrics(rgb)
            caps = {"Original": "Original"}
            show_image_row({"Original": rgb, **outputs},
                           {**caps, **{m: f"{m} · {times[m]:.1f} ms" for m in METHODS}})

            table = pd.DataFrame({
                "RMS contrast": metrics["rms_contrast"],
                "Entropy": metrics["entropy"],
                "SSIM": metrics["ssim"],
                "Brightness": metrics["brightness"],
                "Highlight clip %": metrics["highlight_clip_pct"],
                "Shadow lift": metrics["shadow_lift"],
                "Colour shift": metrics["colour_shift_ab"],
                "Latency ms": metrics["time_ms"],
            })
            st.markdown("**Metrics for this image** (compare with the original: RMS contrast "
                        f"{om['rms_contrast']:.1f}, entropy {om['entropy']:.2f}, brightness {om['mean_luma']:.1f}, "
                        f"highlights {om['highlight_clip_pct']:.2f} %, shadows {om['shadow_clip_pct']:.2f} %)")
            st.dataframe(table.style.format("{:.2f}").background_gradient(cmap="YlGnBu", subset=["RMS contrast", "Entropy", "SSIM"]),
                         width="stretch")
            st.pyplot(histogram_figure(rgb, outputs), width="stretch")

            if model is not None:
                st.markdown("---")
                st.markdown(f"**YOLO litter detector across variants · confidence ≥ {yolo_conf:.2f}**")
                ann = {"Original": rgb}
                rows = []
                ann_o, n_o, c_o, s_o = run_yolo(rgb, model, yolo_conf)
                ann["Original"] = ann_o
                rows.append({"variant": "Original", "detections": n_o, "mean_conf": c_o, "classes": s_o})
                for m in METHODS:
                    a_img, n, c, s = run_yolo(outputs[m], model, yolo_conf)
                    ann[m] = a_img
                    rows.append({"variant": m, "detections": n, "mean_conf": c, "classes": s})
                show_image_row(ann, {k: f"{k} — {r['detections']} det." for (k, _), r in zip(ann.items(), rows)})
                st.dataframe(pd.DataFrame(rows).style.format({"mean_conf": "{:.3f}"}), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- tab 2
with tabs[1]:
    st.markdown("### Pre-computed experiment results")
    st.caption("Generated by `Supporting_Scripts/run_experiments.py`, `benchmark_runtime.py`, `param_sensitivity.py`, "
               "`bandwidth_analysis.py` and `run_yolo_detection.py` from the 20-image benchmark and 14-image detection set.")
    if not (TABLES / "summary_overall_mean.csv").exists():
        st.warning("Result tables not found. Run the scripts in 03_Implementation/Supporting_Scripts first.")
    else:
        c1, c2 = st.columns([1.0, 1.0])
        with c1:
            st.markdown("**Overall mean quality (n = 20 images)**")
            mean = read_csv_cached(str(TABLES / "summary_overall_mean.csv")).set_index("method")
            cols = ["rms_contrast", "entropy", "ssim", "brightness", "highlight_clip_pct", "shadow_lift",
                    "colour_shift_ab", "sharpness_grad"]
            st.dataframe(mean.loc[list(METHODS), cols].rename(columns={
                "rms_contrast": "RMS contrast", "entropy": "Entropy", "ssim": "SSIM", "brightness": "Brightness",
                "highlight_clip_pct": "Highlights %", "shadow_lift": "Shadow lift", "colour_shift_ab": "Colour Δab",
                "sharpness_grad": "Sobel"}).style.format("{:.2f}").background_gradient(cmap="YlGnBu", subset=["RMS contrast", "Entropy", "SSIM"]),
                width="stretch")
            st.markdown("**Latency, throughput & memory (1280 × 720, 16 threads)**")
            rs = read_csv_cached(str(TABLES / "runtime_summary.csv"))
            sub = rs[(rs["width"] == 1280) & (rs["height"] == 720) & (rs["thread_mode"] == "default")].set_index("method")
            st.dataframe(pd.DataFrame({
                "Median ms": sub["median_ms"], "FPS": sub["fps_from_median"],
                "Working-set Δ MB": sub["working_set_delta_mb"], "Peak MB": sub["peak_wset_mb"],
            }).loc[list(METHODS)].style.format("{:.2f}"), width="stretch")
            st.info(
                "**Edge target (Workstream A):** 30–60 FPS at 720p on a Jetson Orin Nano-class device. "
                "The table above is the measured CPU baseline on this laptop (not a Jetson measurement). "
                "CLAHE/GHE/AGC are O(HW) per frame and fit the 30–60 FPS budget; MSRCR is the heavy outlier "
                "because of multi-scale Gaussian surrounds and is better suited to offline/keyframe use."
            )
        with c2:
            for fig_name in ["fig02_overall_metrics.png", "fig04_runtime_vs_resolution.png"]:
                p = CHARTS / fig_name
                if p.exists():
                    st.image(str(p), width="stretch")

        st.markdown("---")
        d1, d2 = st.columns([1.15, 1.0])
        if (TABLES / "detection_summary.csv").exists():
            det = read_csv_cached(str(TABLES / "detection_summary.csv"))
            with d1:
                st.markdown("**YOLO litter detection on 14 litter images (conf ≥ 0.20)**")
                st.dataframe(det[["method", "images_with_detection", "total_detections_primary", "total_detections_high",
                                  "mean_conf_primary", "mean_max_conf", "total_new_vs_original", "total_lost_vs_original"]]
                             .style.format(precision=2), width="stretch", hide_index=True)
            with d2:
                p = CHARTS / "fig10_detection.png"
                if p.exists():
                    st.image(str(p), width="stretch")
        if (CHARTS / "fig09_bandwidth_storage.png").exists():
            st.markdown("---")
            e1, e2 = st.columns([1.2, 1.0])
            e1.image(str(CHARTS / "fig09_bandwidth_storage.png"), width="stretch")
            e2.markdown("**Planning exports & storage**  \nMeasured encoded sizes and duty-cycled transmission scenarios "
                        "are in `04_Results/Evaluation_Tables/bandwidth_summary.csv` and `bandwidth_scenarios.csv`.  \n\n"
                        "**Takeaway:** at 2,880 keyframes/day a single Pantai Sepat camera needs ≈ 1.1 GB/day of upload "
                        "and storage (≈ 34 GB per 30 days); continuous 30 FPS streaming would need ≈ 341 GB/day.")

# --------------------------------------------------------------------------- tab 3
with tabs[2]:
    st.markdown("### What each method does")
    for m in METHODS:
        title, desc = METHOD_INFO[m]
        st.markdown(f"**{m} — {title}**  \n{desc}")
    st.markdown("#### Core equations")
    st.latex(r"s_k = T(r_k) = (L-1)\sum_{j=0}^{k} p_r(r_j), \qquad p_r(r_j) = \frac{n_j}{MN} \quad \text{(GHE)}")
    st.latex(r"\tilde{h}(r_k)=\min\big(h(r_k),\,\beta\big), \qquad T'(r_k)=\frac{L-1}{N_{\text{tile}}}\sum_{j=0}^{k}\tilde{h}(r_j) \quad \text{(clipped local histogram)}")
    st.latex(r"R_{\mathrm{MSR},i}(x,y)=\sum_{n=1}^{N} w_n\big(\log I_i(x,y)-\log(G_n * I_i)(x,y)\big)")
    st.latex(r"R_{\mathrm{MSRCR},i}=G\Big(R_{\mathrm{MSR},i}\cdot \beta\big(\log(\alpha I_i)-\log(\sum_j I_j)\big)+b\Big)")
    st.latex(r"p_w(k)=p_{\max}\left(\frac{p(k)-p_{\min}}{p_{\max}-p_{\min}}\right)^{\alpha},\quad \gamma(k)=1-\sum_{j=0}^{k}\frac{p_w(j)}{\sum_m p_w(m)},\quad T(k)=\mathrm{round}\left((L-1)\left(\frac{k}{L-1}\right)^{\gamma(k)}\right)")
    st.latex(r"\mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)},\qquad H=-\sum_{k=0}^{255}p(k)\log_2 p(k)")

    st.markdown("#### Why CLAHE (and not homomorphic filtering)?")
    st.markdown(r"""
The Workstream A brief allows formulating/benchmarking **CLAHE** or **Frequency-Domain Homomorphic Filtering**.
This prototype uses **CLAHE** as the primary pipeline and benchmarks it against GHE, MSRCR and AGC.

- **Homomorphic filtering (HF)** models an image as $f(x,y)=i(x,y)\!\cdot r(x,y)$ (illumination $\times$ reflectance), takes $\ln$, applies a high-pass filter in the frequency domain, then exponentiates: $\ln f=\ln i+\ln r \;\Rightarrow\; H(u,v)$ suppresses low-frequency illumination.
- **Why CLAHE was selected here:** (1) real-time edge cost — CLAHE is $O(HW)$ with small constant (tile histograms + bilinear blend), while HF needs FFT/iFFT per frame; (2) stability — HF is sensitive to cutoff/gain and can produce halos/ringing and colour shifts on coastal scenes; (3) local control — CLAHE’s clip limit $\beta$ and tile grid directly bound over-amplification in glare/shadow regions; (4) deployability — CLAHE maps cleanly to OpenCV/embedded pipelines for a 30–60 FPS target.
- **Trade-off acknowledged:** HF can be strong for multiplicative illumination separation in controlled settings; CLAHE is the more predictable edge-first choice for Kuantan beach telemetry.
""")

    st.markdown("#### Edge deployment, complexity & bandwidth (Workstream A)")
    st.markdown(r"""
- **Target:** 30–60 FPS at 1280×720 on a Jetson Orin Nano-class edge node (Workstream A design target). Laptop CPU timings shown in this app are a **measured baseline/proxy**, not Jetson measurements.
- **Complexity (per frame, $N=HW$ pixels):** GHE $O(N + L)$; CLAHE $O(N)$ (fixed tile grid, $L=256$ bins) with bilinear interpolation; AGC $O(N + L)$ (weighted CDF + LUT); MSRCR $O(N \sum k_{\sigma}^2)$ dominated by Gaussian surrounds (the slow outlier).
- **RAM-only / PDPA posture:** process frames in memory, emit counts/metrics/alerts; do not persist raw frames by default. Follow PDPA 2010 (Malaysia) and privacy-by-design (data minimisation, retention limits, access control).
- **Bandwidth:** default is event-driven/keyframe metadata + periodic heartbeat; continuous 30 FPS streaming is treated as an upper-bound stress case, not the default field mode.
""")

    st.markdown("#### Kuantan coastal edge cases & resilience")
    st.markdown("""
- **Pilot & corridors (Kuantan Smart City Action Plan 2030):** Pantai Sepat (pilot) with relevance to **Teluk Cempedak Esplanade, Kuantan Waterfront, and Pusat Bandaraya Kuantan** public-beach/corridor monitoring.
- **Handled in this prototype:** strong tropical sun glare, hard palm/canopy shadows, overcast low-contrast scenes, and after-rain puddle/wet-sand reflections (the four preset conditions).
- **Operational risks to plan for (field deployment):** monsoon rain streaks and lens droplets, salt-spray/aerosol haze and lens fouling, wet reflective sand, camera thermal stress, wind vibration, and night/low-light shifts. Mitigations: lens hood + hydrophobic cleaning schedule, periodic auto-exposure/white-balance check, thermal watchdog, blur/exposure quality gate before inference, and fallback to original frame when enhancement degrades SSIM/colour beyond thresholds.
- **Current limitation:** no dedicated rain-streak removal / dehazing model in this prototype; those are next-step modules (the pipeline is modular so a de-rain/defog block can be inserted before CLAHE).
""")

    st.markdown("#### Honest limitations")
    st.markdown("""
- Benchmarks were measured on a laptop CPU (AMD Ryzen 7 7435HS, 16 threads), **not** on a Jetson Orin Nano; edge FPS figures are target/complexity-based estimates, not device measurements.
- The YOLO detector (`yolo_taco_v2_s640.pt`, YOLO11s fine-tuned on TACO) reports mAP50 = 0.265 on its own test split and misses many small items; counts are an indicator of litter visibility, not a ground-truth clean-up audit.
- The 20-image benchmark is small (5 images × 4 conditions), so statistical tests are exploratory.
- MSRCR with its published colour-restoration constants over-brightens sunlit scenes and is ~30× slower than CLAHE at 1280 × 720.
- Dataset photos are openly licensed stand-ins (Wikimedia Commons / public sources) because no Pantai Sepat field imagery was available; provenance is in `02_Dataset/dataset_manifest.csv`.
""")
    st.markdown("#### Credits")
    st.markdown("PantaiCare Vision prototype, BCM3273 Multimedia Data Processing final project. "
                "Algorithms: Zuiderveld (1994) CLAHE; Jobson, Rahman & Woodell (1997) MSRCR; Huang, Cheng & Chiu (2013) AGC. "
                "Litter detector: Shreya Challagulla, `Shreya2911/ai-vision-litter-yolo11` (AGPL-3.0), trained on TACO "
                "(Proença & Simões, 2020).")

st.markdown("---")
st.caption("PantaiCare Vision · Workstream A (Visual Telemetry & Preprocessing) · BCM3273 Multimedia Data Processing · "
           "Alwani Binti Mohd Kamaruddin (CD24054) · Pilot: Pantai Sepat · Corridors: Teluk Cempedak Esplanade, Kuantan Waterfront, Pusat Bandaraya Kuantan")
