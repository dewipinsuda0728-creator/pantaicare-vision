"""
PantaiCare Kuantan — Streamlit prototype (BCM3273 Workstream A).

Run from the project root:
    streamlit run 03_Implementation/web_app/app.py

A user-friendly demo that combines:
- Proposal flow: report litter -> AI analysis -> location grouping -> 20-report
  campaign recommendation -> volunteer mission -> certificate.
- Workstream A engine: GHE / CLAHE / MSRCR / AGC enhancement + YOLO visibility demo.
All processing is local/demo-only (no real accounts/server).
"""
from __future__ import annotations

import io
import os
import sys
import time
import uuid
from datetime import datetime, date
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# If this file is executed with plain `python app.py`, explain how to launch.
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    _IN_STREAMLIT = get_script_run_ctx() is not None
except Exception:  # pragma: no cover
    _IN_STREAMLIT = False
if not _IN_STREAMLIT:
    print("This is a Streamlit app. Run it with:")
    print("    streamlit run 03_Implementation/web_app/app.py")
    raise SystemExit(0)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]
SCRIPTS = ROOT / "03_Implementation" / "Supporting_Scripts"
sys.path.insert(0, str(SCRIPTS))

from enhancement import DEFAULT_PARAMS, METHODS, enhance  # noqa: E402
from metrics import compute_metrics, original_metrics, to_luma  # noqa: E402

st.set_page_config(page_title="PantaiCare Kuantan", page_icon="🌊", layout="wide", initial_sidebar_state="expanded")

DATASET = ROOT / "02_Dataset"
TABLES = ROOT / "04_Results" / "Evaluation_Tables"
CHARTS = ROOT / "04_Results" / "Performance_Charts"
MODEL_PATH = ROOT / "03_Implementation" / "models" / "yolo_taco_v2_s640.pt"
CONDITIONS = ["Strong_Sunlight", "Dark_Shadows", "Cloudy", "After_Rain"]
COND_LABEL = {"Strong_Sunlight": "Strong sunlight", "Dark_Shadows": "Dark shadows",
              "Cloudy": "Cloudy / overcast", "After_Rain": "After rain", "Detection": "Litter detection"}
METHOD_INFO = {
    "GHE": ("Global Histogram Equalization — baseline (CIELAB L*)",
            "One global CDF remaps every pixel, flattened to a uniform histogram."),
    "CLAHE": ("CLAHE — proposed primary method (CIELAB L*)",
              "Local histograms on an 8×8 tile grid, clipped at β and interpolated bilinearly."),
    "MSRCR": ("MSRCR — Multi-Scale Retinex with Colour Restoration (RGB)",
              "Three Gaussian surrounds (σ = 15, 80, 250 px) + colour restoration, then robust 1–99 % stretch."),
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

BEACH_LOCATIONS = [
    "Pantai Sepat - Area A (Pilot)",
    "Pantai Sepat - Area B (Pilot)",
    "Pantai Sepat - Area C (Pilot)",
    "Teluk Cempedak Esplanade",
    "Kuantan Waterfront / Lestari Riverfront",
    "Pusat Bandaraya Kuantan",
]
WASTE_TYPES = ["Plastic bottle", "Food packaging", "Plastic bag", "Disposable cup", "Can/tin", "Other litter"]
REPORT_THRESHOLD = 20

st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
  .pcv-hero {background: linear-gradient(120deg, #063b45 0%, #0b6e7f 55%, #d9a441 100%);
             padding: 1.1rem 1.3rem; border-radius: 14px; color: #ffffff; margin-bottom: 1rem;}
  .pcv-hero h1 {color: #ffffff; font-size: 2.0rem; margin: 0 0 .2rem 0;}
  .pcv-hero p {margin: 0; opacity: .95; font-size: .95rem;}
  .pcv-chip {display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35);
             border-radius:999px; padding:.12rem .6rem; margin:.35rem .3rem 0 0; font-size:.76rem;}
  .small-note {font-size:0.86rem; color:#4b5563;}
  div[data-testid="stMetric"] {background: #f4f8f9; border: 1px solid #dbe7ea; border-radius: 10px; padding: .55rem .7rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="pcv-hero">
  <h1>🌊 PantaiCare Kuantan</h1>
  <p>AI-powered beach cleanliness reporting &amp; volunteer mobilisation — with a Workstream A coastal image-enhancement engine.</p>
  <span class="pcv-chip">BCM3273 Multimedia Data Processing</span>
  <span class="pcv-chip">Pilot: Pantai Sepat</span>
  <span class="pcv-chip">Corridors: Teluk Cempedak · Kuantan Waterfront · Pusat Bandaraya Kuantan</span>
  <span class="pcv-chip">GHE · CLAHE · MSRCR · AGC</span>
  <span class="pcv-chip">Local demo (no real server)</span>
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
        folder = DATASET / cond
        if folder.exists():
            for f in sorted(folder.glob("*.jpg")):
                rows.append((f"{COND_LABEL[cond]} · {f.stem}", str(f), cond))
    det = DATASET / "Detection_Set"
    if det.exists():
        for f in sorted(det.glob("*.jpg")):
            rows.append((f"Litter detection · {f.stem}", str(f), "Detection"))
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
    except Exception as e:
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
        return rgb.copy(), 0, float("nan"), "—", []
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    names = model.names
    labels = [names[c] for c in clss.tolist()]
    summary = "; ".join(f"{names[c]}:{int((clss == c).sum())}" for c in sorted(set(clss.tolist())))
    plotted = cv2.cvtColor(res.plot(conf=True, labels=True, boxes=True), cv2.COLOR_BGR2RGB)
    return plotted, n, float(confs.mean()), summary, labels


def histogram_figure(orig: np.ndarray, outputs: dict):
    fig, ax = plt.subplots(figsize=(8.2, 2.7), dpi=110)
    colors = {"Original": "#6b7280", "GHE": "#d1495b", "CLAHE": "#00798c", "MSRCR": "#edae49", "AGC": "#6a4c93"}
    items = [("Original", orig)] + list(outputs.items())
    for name, img in items:
        y = to_luma(img)
        ax.hist(y.ravel(), bins=128, range=(0, 255), histtype="step" if name != "Original" else "stepfilled",
                lw=1.8, color=colors.get(name, "#333"), alpha=0.95 if name == "Original" else 0.9, label=name, density=True)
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


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


def ensure_state():
    if "auth" not in st.session_state:
        st.session_state.auth = {"logged_in": False, "name": "", "role": "Public User", "email": ""}
    if "reports" not in st.session_state:
        # seed demo reports so the 20-report trigger is visible
        demo = []
        for i in range(18):
            demo.append({
                "id": make_id("RPT"), "time": f"2026-12-{10 + (i%10):02d} 09:{i%60:02d}",
                "reporter": f"Demo User {i+1}", "role": "Public User",
                "location": "Pantai Sepat - Area A (Pilot)", "waste": WASTE_TYPES[i % len(WASTE_TYPES)],
                "status": "Verified", "note": "Demo seeded report",
                "detections": (i % 3) + 1, "method": "CLAHE", "image_name": "sample",
            })
        st.session_state.reports = demo
    if "campaigns" not in st.session_state:
        st.session_state.campaigns = []
    if "missions" not in st.session_state:
        st.session_state.missions = []
    if "certificates" not in st.session_state:
        st.session_state.certificates = []
    if "threshold" not in st.session_state:
        st.session_state.threshold = REPORT_THRESHOLD
    if "volunteers" not in st.session_state:
        st.session_state.volunteers = {}


ensure_state()


def add_report(report):
    st.session_state.reports.insert(0, report)


def valid_reports_for(location: str):
    return [r for r in st.session_state.reports if r["location"] == location and r["status"] in ("Pending", "Verified")]


def maybe_recommend_campaign(location: str):
    count = len(valid_reports_for(location))
    threshold = int(st.session_state.threshold)
    existing = [c for c in st.session_state.campaigns if c["location"] == location and c["status"] in ("Recommended", "Published", "Completed")]
    if count >= threshold and not existing:
        cats = [r["waste"] for r in valid_reports_for(location)]
        top = pd.Series(cats).value_counts().head(2).index.tolist() if cats else ["Mixed litter"]
        st.session_state.campaigns.insert(0, {
            "id": make_id("CMP"),
            "location": location,
            "status": "Recommended",
            "reports": count,
            "waste_profile": ", ".join(top),
            "suggested_date": date.today().isoformat(),
            "suggested_time": "08:00",
            "meeting_point": "Main beach entrance",
            "slots": 30,
            "title": f"Beach Cleanup — {location}",
            "description": f"Auto-recommended after {count} valid reports. Focus on: {', '.join(top)}.",
            "registered": [],
        })
        return True
    return False


def make_certificate_pdf(name: str, campaign_title: str, location: str, campaign_date: str, cert_id: str, selfie: Image.Image | None = None) -> bytes:
    W, H = 1200, 850
    img = Image.new("RGB", (W, H), "#f7fbfc")
    draw = ImageDraw.Draw(img)
    # border
    draw.rectangle([30, 30, W-30, H-30], outline="#0b6e7f", width=6)
    draw.rectangle([45, 45, W-45, H-45], outline="#d9a441", width=2)
    # header
    draw.rectangle([60, 60, W-60, 170], fill="#0b6e7f")
    # text helpers
    def txt(x, y, s, fill="#16323a", size=28, anchor="la"):
        try:
            font = ImageFont.truetype("arial.ttf", size)
        except Exception:
            font = ImageFont.load_default()
        draw.text((x, y), s, fill=fill, font=font, anchor=anchor)
    txt(W/2, 85, "PANTAI CARE KUANTAN", fill="#f7fbfc", size=40, anchor="mm")
    txt(W/2, 130, "Certificate of Appreciation", fill="#f0e6c8", size=28, anchor="mm")
    txt(W/2, 230, "This certificate is proudly presented to", fill="#35545c", size=26, anchor="mm")
    txt(W/2, 300, name, fill="#0b6e7f", size=48, anchor="mm")
    draw.line([260, 340, W-260, 340], fill="#d9a441", width=3)
    txt(W/2, 390, "for volunteering in the beach-cleaning mission", fill="#35545c", size=24, anchor="mm")
    txt(W/2, 440, campaign_title, fill="#16323a", size=30, anchor="mm")
    txt(W/2, 490, f"Location: {location}", fill="#35545c", size=24, anchor="mm")
    txt(W/2, 530, f"Date: {campaign_date}", fill="#35545c", size=24, anchor="mm")
    txt(W/2, 590, "Thank you for protecting Kuantan's coastal environment.", fill="#0b6e7f", size=24, anchor="mm")
    txt(120, 720, f"Certificate ID: {cert_id}", fill="#6b7280", size=18)
    txt(120, 750, "Issued by: PantaiCare Kuantan (Demo)", fill="#6b7280", size=18)
    txt(W-120, 750, f"Generated: {date.today().isoformat()}", fill="#6b7280", size=18, anchor="ra")
    if selfie is not None:
        s = selfie.copy().convert("RGB")
        s.thumbnail((180, 180))
        # circular-ish frame
        x0, y0 = W-260, 560
        img.paste(s, (x0, y0))
        draw.rectangle([x0, y0, x0+s.size[0], y0+s.size[1]], outline="#d9a441", width=3)
        txt(x0 + s.size[0]/2, y0 + s.size[1] + 10, "Volunteer", fill="#6b7280", size=16, anchor="ma")
    out = io.BytesIO()
    img.save(out, format="PDF")
    return out.getvalue()


# --------------------------------------------------------------------------- sidebar / auth
with st.sidebar:
    st.header("Account")
    if not st.session_state.auth["logged_in"]:
        with st.form("login_form"):
            name = st.text_input("Name", value="Alwani")
            email = st.text_input("Email (demo)", value="alwani@example.com")
            role = st.selectbox("Role", ["Public User", "Volunteer", "Admin / Organiser"])
            submitted = st.form_submit_button("Log in (demo)", use_container_width=True)
        if submitted:
            st.session_state.auth = {"logged_in": True, "name": name.strip() or "Demo User", "role": role, "email": email.strip()}
            st.rerun()
        st.caption("Demo login only — no real account/server. PDPA-friendly: data stays in this local session.")
    else:
        a = st.session_state.auth
        st.success(f"**{a['name']}**\n\nRole: {a['role']}")
        if st.button("Log out", use_container_width=True):
            st.session_state.auth = {"logged_in": False, "name": "", "role": "Public User", "email": ""}
            st.rerun()

    st.divider()
    st.header("Navigation")
    role = st.session_state.auth["role"] if st.session_state.auth["logged_in"] else "Public User"
    pages_public = ["🏠 Home", "📸 Report litter (AI)", "🗺️ My reports & map", "🤝 Volunteer missions", "📊 Dashboard", "🔬 Workstream A engine"]
    pages_admin = ["🏠 Home", "📸 Report litter (AI)", "🗺️ My reports & map", "🤝 Volunteer missions", "🛠️ Admin review", "📊 Dashboard", "🔬 Workstream A engine"]
    nav_items = pages_admin if role == "Admin / Organiser" else pages_public
    page = st.radio("Go to", nav_items, label_visibility="collapsed")

    st.divider()
    st.caption("**Privacy (PDPA):** photos are processed locally for demo; no raw frames uploaded to a server by this app. RAM/session-only demo storage.")
    st.caption("**Pilot:** Pantai Sepat. Corridors: Teluk Cempedak Esplanade, Kuantan Waterfront/Lestari Riverfront, Pusat Bandaraya Kuantan.")

auth = st.session_state.auth
user_name = auth["name"] if auth["logged_in"] else "Guest"

# --------------------------------------------------------------------------- HOME
if page == "🏠 Home":
    c1, c2, c3, c4 = st.columns(4)
    total = len(st.session_state.reports)
    verified = len([r for r in st.session_state.reports if r["status"] == "Verified"])
    campaigns = len(st.session_state.campaigns)
    certs = len(st.session_state.certificates)
    c1.metric("Reports", total)
    c2.metric("Verified reports", verified)
    c3.metric("Campaigns", campaigns)
    c4.metric("Certificates issued", certs)

    st.markdown("### How PantaiCare Kuantan works")
    steps = st.columns(4)
    steps[0].info("**1. Report**\n\nTake/upload a beach photo. AI enhances it and detects visible litter.")
    steps[1].info("**2. Analyse**\n\nReports are grouped by beach area. The system flags hotspots.")
    steps[2].info("**3. Act**\n\nWhen an area reaches the report threshold (default 20), a cleanup campaign is recommended.")
    steps[3].info("**4. Recognise**\n\nVolunteers join, submit evidence, and receive a digital certificate after verification.")

    st.markdown("### Workstream A (course core)")
    st.write(
        "Under the hood, the app uses a **Workstream A Visual Telemetry & Preprocessing** engine for Kuantan coastal conditions: "
        "**GHE (baseline), CLAHE (proposed), MSRCR, and AGC** — evaluated for glare/shadow recovery, colour, and edge latency "
        "(30–60 FPS target on Jetson Orin Nano-class; laptop CPU = measured proxy). "
        "Homomorphic filtering was considered but not selected (FFT/halo sensitivity; CLAHE gives stable O(HW) local control)."
    )
    st.markdown("### Selected coastal context (Kuantan Smart City Action Plan 2030)")
    st.write("Pilot: **Pantai Sepat**. Corridor relevance: **Teluk Cempedak Esplanade**, **Kuantan Waterfront/Lestari Riverfront**, **Pusat Bandaraya Kuantan**.")
    with st.expander("See proposal alignment (what this demo covers)"):
        st.markdown("""
- ✅ Image-based litter reporting (upload + location + AI analysis)
- ✅ AI enhancement + object detection (Workstream A + YOLO demo)
- ✅ Location-based report grouping + dashboard
- ✅ 20-report campaign recommendation (configurable)
- ✅ Volunteer registration + mission evidence submission
- ✅ Admin verification + personalised PDF certificate (optional selfie)
- ✅ Privacy note: local demo, RAM/session processing, no raw-frame server upload
- ⚠️ Mocked/demo-only: real user auth, municipal systems, live CCTV, auto-fine/face ID, chemical water sensing
""")


# --------------------------------------------------------------------------- REPORT LITTER
elif page == "📸 Report litter (AI)":
    st.markdown("### 📸 Report beach litter")
    st.caption("Upload a beach photo. The AI engine enhances it (Workstream A) and checks for visible litter. Your report is saved in this local demo.")

    col1, col2 = st.columns([1, 1])
    with col1:
        source = st.radio("Photo source", ["Upload photo", "Use sample image"], horizontal=True)
        rgb = None; img_name = ""; source_cond = "Detection"
        if source == "Upload photo":
            up = st.file_uploader("Upload a beach/litter photo (JPG/PNG)", type=["jpg","jpeg","png"])
            if up is not None:
                img = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
                if img.width > 1280:
                    img = img.resize((1280, int(round(img.height * 1280 / img.width))), Image.LANCZOS)
                rgb = np.asarray(img)
                img_name = up.name
        else:
            catalogue = sample_catalogue()
            labels = [c[0] for c in catalogue]
            pick = st.selectbox("Sample image", labels, index=min(24, len(labels)-1))
            path = dict((c[0], c[1]) for c in catalogue)[pick]
            source_cond = dict((c[0], c[2]) for c in catalogue)[pick]
            rgb = load_rgb_file(path)
            img_name = Path(path).name
        location = st.selectbox("Beach location / area", BEACH_LOCATIONS)
        waste = st.selectbox("Visible waste type (main)", WASTE_TYPES)
        note = st.text_area("Optional description", placeholder="e.g. plastic bottles near the trash bin")
        method = st.selectbox("Enhancement method (Workstream A)", list(METHODS), index=1)
        conf = st.slider("YOLO confidence threshold", 0.05, 0.60, 0.20, 0.05)
        run_ai = st.button("Run AI analysis", type="primary", use_container_width=True)

    with col2:
        st.markdown("#### AI result")
        if rgb is None:
            st.info("Choose/upload a photo, then click **Run AI analysis**.")
        elif run_ai:
            with st.spinner("Running enhancement + litter detection..."):
                out, ms = run_enhance(rgb, method, {})
                model, yerr = load_yolo()
                yolo_img = out.copy(); det_n = 0; det_conf = float('nan'); det_summary = "—"; det_labels = []
                if model is None:
                    st.warning(yerr)
                else:
                    yolo_img, det_n, det_conf, det_summary, det_labels = run_yolo(out, model, conf)
                m = compute_metrics(rgb, out)
                om = original_metrics(rgb)
            st.session_state["last_ai"] = {
                "rgb": rgb, "out": out, "yolo_img": yolo_img, "ms": ms, "m": m, "om": om,
                "det_n": det_n, "det_conf": det_conf, "det_summary": det_summary, "det_labels": det_labels,
                "img_name": img_name, "method": method, "location": location, "waste": waste, "note": note,
            }
        if "last_ai" in st.session_state:
            r = st.session_state["last_ai"]
            st.image(r["yolo_img"], caption=f"{r['method']} enhanced + YOLO (conf≥{conf:.2f}) — {r['det_n']} detection(s)", width="stretch")
            k1,k2,k3,k4 = st.columns(4)
            k1.metric("Latency", f"{r['ms']:.1f} ms")
            k2.metric("Detections", str(r['det_n']))
            k3.metric("SSIM vs original", f"{r['m']['ssim']:.3f}")
            k4.metric("Shadow lift", f"{r['m']['shadow_lift']:.1f}")
            st.caption(f"Detected: {r['det_summary']}")
            with st.expander("See original vs enhanced comparison"):
                a,b = st.columns(2)
                a.image(r["rgb"], caption="Original", width="stretch")
                b.image(r["out"], caption=f"{r['method']} enhanced", width="stretch")
            if st.button("Submit this report", type="primary", use_container_width=True):
                report = {
                    "id": make_id("RPT"), "time": now_str(), "reporter": user_name,
                    "role": auth["role"], "location": r["location"], "waste": r["waste"],
                    "status": "Pending", "note": r["note"] or "", "detections": int(r["det_n"]),
                    "method": r["method"], "image_name": r["img_name"],
                    "det_summary": r["det_summary"],
                }
                add_report(report)
                triggered = maybe_recommend_campaign(r["location"])
                st.success(f"Report {report['id']} submitted for {r['location']}.")
                if triggered:
                    st.warning(f"Threshold reached ({st.session_state.threshold} reports). A cleanup campaign recommendation was created for {r['location']} (Admin can review/publish).")
                else:
                    count = len(valid_reports_for(r["location"]))
                    st.info(f"Area report count: {count} / {st.session_state.threshold} (campaign auto-recommended at threshold).")
        else:
            st.caption("Run AI analysis to see enhancement + detection preview.")

# --------------------------------------------------------------------------- MY REPORTS / MAP
elif page == "🗺️ My reports & map":
    st.markdown("### 🗺️ Reports by location")
    df = pd.DataFrame(st.session_state.reports)
    if df.empty:
        st.info("No reports yet.")
    else:
        loc = st.selectbox("Filter location", ["All locations"] + BEACH_LOCATIONS)
        view = df if loc == "All locations" else df[df["location"] == loc]
        c1,c2,c3 = st.columns(3)
        c1.metric("Reports shown", len(view))
        c2.metric("Verified", int((view["status"]=="Verified").sum()) if len(view) else 0)
        c3.metric("Pending", int((view["status"]=="Pending").sum()) if len(view) else 0)
        st.dataframe(view[["id","time","reporter","location","waste","status","detections","method"]], width="stretch", hide_index=True)
        st.markdown("#### Hotspot summary (valid reports)")
        grp = df[df["status"].isin(["Pending","Verified"])].groupby("location").size().reset_index(name="valid_reports")
        grp["threshold"] = st.session_state.threshold
        grp["progress_%"] = (grp["valid_reports"] / grp["threshold"] * 100).clip(upper=100).round(1)
        st.dataframe(grp.sort_values("valid_reports", ascending=False), width="stretch", hide_index=True)
        # simple bar chart
        fig, ax = plt.subplots(figsize=(8,3.2), dpi=110)
        g = grp.sort_values("valid_reports")
        ax.barh(g["location"], g["valid_reports"], color="#0b6e7f")
        ax.axvline(st.session_state.threshold, color="#d9a441", ls="--", lw=1.5, label=f"Threshold ({st.session_state.threshold})")
        ax.set_xlabel("Valid reports")
        ax.legend(fontsize=8)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")


# --------------------------------------------------------------------------- VOLUNTEER MISSIONS
elif page == "🤝 Volunteer missions":
    st.markdown("### 🤝 Volunteer campaigns & missions")
    st.caption("Browse campaigns, register, submit evidence, and download your certificate after admin verification.")

    tab1, tab2, tab3 = st.tabs(["Available campaigns", "My missions", "My certificates"])
    with tab1:
        published = [c for c in st.session_state.campaigns if c["status"] in ("Published", "Recommended")]
        if not published:
            st.info("No campaigns published yet. When a location reaches the report threshold, admin can publish a campaign.")
        for c in published:
            with st.container(border=True):
                cols = st.columns([3,1])
                with cols[0]:
                    st.markdown(f"**{c['title']}**  \nLocation: {c['location']}  \nDate: {c.get('date', c.get('suggested_date','TBD'))} {c.get('time', c.get('suggested_time',''))}  \nMeeting point: {c.get('meeting_point','TBD')}  \nWaste focus: {c.get('waste_profile','Mixed')}")
                    st.caption(c.get("description",""))
                    st.caption(f"Status: {c['status']} · Slots: {len(c.get('registered',[]))}/{c.get('slots',30)} · Reports: {c.get('reports',0)}")
                with cols[1]:
                    if c["status"] != "Published":
                        st.warning("Awaiting admin publish")
                    elif user_name in c.get("registered",[]):
                        st.success("Registered")
                    else:
                        if st.button("Register", key=f"reg_{c['id']}", use_container_width=True):
                            c.setdefault("registered", []).append(user_name)
                            st.session_state.missions.insert(0, {
                                "id": make_id("MSN"), "campaign_id": c["id"], "campaign": c["title"],
                                "location": c["location"], "volunteer": user_name, "status": "Registered",
                                "evidence_name": "", "note": "", "selfie": None,
                            })
                            st.rerun()
    with tab2:
        my = [m for m in st.session_state.missions if m["volunteer"] == user_name or auth["role"] == "Admin / Organiser"]
        if not my:
            st.info("No missions yet. Register for a published campaign first.")
        for m in my:
            with st.container(border=True):
                st.markdown(f"**{m['campaign']}** — {m['location']}  \nMission: {m['id']} · Volunteer: {m['volunteer']} · Status: **{m['status']}**")
                if m["volunteer"] == user_name and m["status"] in ("Registered", "Evidence submitted", "Rejected"):
                    up = st.file_uploader("Upload after-cleaning evidence photo (demo)", type=["jpg","jpeg","png"], key=f"ev_{m['id']}")
                    selfie = st.file_uploader("Optional selfie (for certificate)", type=["jpg","jpeg","png"], key=f"selfie_{m['id']}")
                    note = st.text_input("Short mission note", key=f"note_{m['id']}")
                    if st.button("Submit evidence", key=f"sub_{m['id']}"):
                        if up is None:
                            st.error("Please upload an evidence photo.")
                        else:
                            m["status"] = "Evidence submitted"
                            m["evidence_name"] = up.name
                            m["note"] = note
                            if selfie is not None:
                                m["selfie"] = Image.open(io.BytesIO(selfie.getvalue())).convert("RGB")
                            st.success("Evidence submitted. Waiting for admin verification.")
                            st.rerun()
                if m["status"] == "Verified":
                    st.success("Verified by admin. Certificate available in 'My certificates' tab.")
    with tab3:
        mine = [c for c in st.session_state.certificates if c["volunteer"] == user_name or auth["role"] == "Admin / Organiser"]
        if not mine:
            st.info("No certificates yet. Complete and verify a mission to receive one.")
        for cert in mine:
            with st.container(border=True):
                st.markdown(f"**{cert['cert_id']}** — {cert['volunteer']}  \n{cert['campaign']} · {cert['location']} · {cert['date']}")
                st.download_button("Download certificate (PDF)", data=cert["pdf"], file_name=f"{cert['cert_id']}.pdf", mime="application/pdf", key=f"dl_{cert['cert_id']}")

# --------------------------------------------------------------------------- ADMIN
elif page == "🛠️ Admin review":
    st.markdown("### 🛠️ Admin / organiser review")
    if auth["role"] != "Admin / Organiser":
        st.warning("This page is for Admin / Organiser role. Switch role in the sidebar (demo login).")
    else:
        t1,t2,t3 = st.tabs(["Report review & threshold", "Campaigns", "Mission verification"])
        with t1:
            st.markdown("#### Report threshold (configurable)")
            new_th = st.number_input("Campaign recommendation threshold (valid reports)", min_value=1, max_value=200, value=int(st.session_state.threshold))
            if new_th != st.session_state.threshold:
                st.session_state.threshold = int(new_th)
            df = pd.DataFrame(st.session_state.reports)
            st.dataframe(df[["id","time","reporter","location","waste","status","detections","method"]], width="stretch", hide_index=True)
            st.markdown("#### Review a report")
            if len(df):
                rid = st.selectbox("Report ID", df["id"].tolist())
                action = st.selectbox("Set status", ["Pending","Verified","Rejected","Resolved"])
                if st.button("Update report status"):
                    for r in st.session_state.reports:
                        if r["id"] == rid:
                            r["status"] = action
                            loc = r["location"]
                    maybe_recommend_campaign(loc)
                    st.success(f"{rid} updated to {action}.")
                    st.rerun()
            st.markdown("#### Manual recommendation check")
            loc = st.selectbox("Location to check", BEACH_LOCATIONS, key="adm_loc")
            count = len(valid_reports_for(loc))
            st.write(f"Valid reports for **{loc}**: **{count} / {st.session_state.threshold}**")
            if st.button("Generate recommendation if threshold met"):
                if maybe_recommend_campaign(loc):
                    st.success("Recommendation created.")
                else:
                    st.info("No new recommendation created (threshold not met or already exists).")
                st.rerun()
        with t2:
            st.markdown("#### Campaigns")
            if not st.session_state.campaigns:
                st.info("No campaigns yet.")
            for c in st.session_state.campaigns:
                with st.container(border=True):
                    st.markdown(f"**{c['title']}** ({c['id']}) — {c['status']}")
                    st.caption(f"{c['location']} · reports: {c.get('reports',0)} · waste: {c.get('waste_profile','')}")
                    new_status = st.selectbox("Status", ["Recommended","Published","Completed"], index=["Recommended","Published","Completed"].index(c["status"]), key=f"cst_{c['id']}")
                    title = st.text_input("Title", value=c["title"], key=f"ct_{c['id']}")
                    cdate = st.text_input("Date", value=str(c.get("date", c.get("suggested_date",""))), key=f"cd_{c['id']}")
                    ctime = st.text_input("Time", value=str(c.get("time", c.get("suggested_time",""))), key=f"ctm_{c['id']}")
                    meeting = st.text_input("Meeting point", value=c.get("meeting_point",""), key=f"cm_{c['id']}")
                    slots = st.number_input("Slots", min_value=1, max_value=500, value=int(c.get("slots",30)), key=f"cs_{c['id']}")
                    desc = st.text_area("Description", value=c.get("description",""), key=f"cdesc_{c['id']}")
                    if st.button("Save campaign", key=f"save_{c['id']}"):
                        c.update({"status":new_status,"title":title,"date":cdate,"time":ctime,"meeting_point":meeting,"slots":int(slots),"description":desc})
                        st.success("Saved.")
                        st.rerun()
        with t3:
            st.markdown("#### Mission verification")
            pending = [m for m in st.session_state.missions if m["status"] == "Evidence submitted"]
            others = [m for m in st.session_state.missions if m["status"] != "Evidence submitted"]
            if not pending:
                st.info("No missions waiting for verification.")
            for m in pending:
                with st.container(border=True):
                    st.markdown(f"**{m['id']}** — {m['volunteer']} · {m['campaign']} ({m['location']})")
                    st.caption(f"Evidence: {m.get('evidence_name','')} · Note: {m.get('note','')}")
                    colA, colB = st.columns(2)
                    if colA.button("Verify & issue certificate", key=f"ver_{m['id']}"):
                        m["status"] = "Verified"
                        cert_id = make_id("CERT")
                        camp = next((c for c in st.session_state.campaigns if c["id"]==m["campaign_id"]), None)
                        camp_date = (camp or {}).get("date", date.today().isoformat())
                        pdf = make_certificate_pdf(m["volunteer"], m["campaign"], m["location"], camp_date, cert_id, m.get("selfie"))
                        st.session_state.certificates.insert(0, {
                            "cert_id": cert_id, "volunteer": m["volunteer"], "campaign": m["campaign"],
                            "location": m["location"], "date": camp_date, "pdf": pdf,
                        })
                        st.success(f"Verified. Certificate {cert_id} issued.")
                        st.rerun()
                    if colB.button("Reject", key=f"rej_{m['id']}"):
                        m["status"] = "Rejected"
                        st.rerun()
            if others:
                with st.expander("All missions"):
                    st.dataframe(pd.DataFrame(others)[["id","volunteer","campaign","location","status"]], width="stretch", hide_index=True)


# --------------------------------------------------------------------------- DASHBOARD
elif page == "📊 Dashboard":
    st.markdown("### 📊 Environmental dashboard")
    df = pd.DataFrame(st.session_state.reports)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total reports", len(df))
    c2.metric("Valid (Pending+Verified)", int(df["status"].isin(["Pending","Verified"]).sum()) if len(df) else 0)
    c3.metric("Campaigns", len(st.session_state.campaigns))
    c4.metric("Completed missions", int(sum(1 for m in st.session_state.missions if m["status"]=="Verified")))
    if df.empty:
        st.info("No data yet. Submit a report to see analytics.")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Reports by location")
            g = df.groupby("location").size().sort_values()
            fig, ax = plt.subplots(figsize=(6.5,3.2), dpi=110)
            ax.barh(g.index, g.values, color="#0b6e7f")
            ax.set_xlabel("Reports")
            for s in ("top","right"): ax.spines[s].set_visible(False)
            fig.tight_layout(); st.pyplot(fig, width="stretch")
        with right:
            st.markdown("#### Detected waste categories")
            w = df["waste"].value_counts()
            fig2, ax2 = plt.subplots(figsize=(6.5,3.2), dpi=110)
            ax2.bar(w.index, w.values, color="#d9a441")
            ax2.tick_params(axis='x', rotation=25)
            ax2.set_ylabel("Reports")
            for s in ("top","right"): ax2.spines[s].set_visible(False)
            fig2.tight_layout(); st.pyplot(fig2, width="stretch")
        st.markdown("#### Recent reports")
        st.dataframe(df[["id","time","location","waste","status","detections","method"]].head(20), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- WORKSTREAM A ENGINE
elif page == "🔬 Workstream A engine":
    st.markdown("### 🔬 Workstream A — Visual Telemetry & Preprocessing")
    st.caption("Course core (BCM3273): mitigate Kuantan coastal glare/shadow with edge-efficient enhancement. This is the AI engine behind the reporting flow.")
    st.info("**Target:** 30–60 FPS @ 720p on Jetson Orin Nano-class edge node. Laptop CPU values below are measured proxy baselines (not Jetson measurements). RAM-only / no raw-frame retention by default (PDPA 2010).")

    engine_tab1, engine_tab2, engine_tab3 = st.tabs(["Live enhancement & YOLO", "Pre-computed results", "Methods / equations / limits"])

    with engine_tab1:
        catalogue = sample_catalogue()
        labels = [c[0] for c in catalogue]
        pick = st.selectbox("Sample image (benchmark + litter set)", labels)
        path = dict((c[0], c[1]) for c in catalogue)[pick]
        rgb = load_rgb_file(path)

        mode = st.radio("Mode", ["Single method", "Compare all four"], horizontal=True)
        method = st.selectbox("Method", list(METHODS), index=1)
        params = {}
        if method == "CLAHE":
            params["clip_limit"] = st.slider("CLAHE clip limit β", 1.0, 4.0, 2.0, 0.25)
            tg = st.select_slider("CLAHE tile grid", options=[4,8,16], value=8)
            params["tile_grid"] = (tg, tg)
        elif method == "AGC":
            params["alpha"] = st.slider("AGC alpha (γ exponent)", 0.25, 1.5, 0.5, 0.05)
        elif method == "MSRCR":
            params["gain"] = st.slider("MSRCR gain", 2.0, 8.0, 5.0, 0.5)
        enable_yolo = st.checkbox("Run YOLO litter detector on output", value=True)
        yconf = st.slider("YOLO confidence", 0.05, 0.60, 0.20, 0.05)
        run = st.button("Run engine", type="primary")

        if run:
            if mode == "Single method":
                out, ms = run_enhance(rgb, method, params)
                outputs = {method: out}
                times = {method: ms}
                m = compute_metrics(rgb, out)
                om = original_metrics(rgb)

                c1, c2 = st.columns(2)
                c1.image(rgb, caption="Original", width="stretch")
                c2.image(out, caption=f"{method} — {ms:.1f} ms on this CPU (proxy)", width="stretch")

                k1,k2,k3,k4,k5,k6 = st.columns(6)
                k1.metric("RMS contrast", f"{m['rms_contrast']:.1f}", f"{m['rms_contrast']-om['rms_contrast']:+.1f}")
                k2.metric("Entropy (bits)", f"{m['entropy']:.2f}", f"{m['entropy']-om['entropy']:+.2f}")
                k3.metric("SSIM vs original", f"{m['ssim']:.3f}")
                k4.metric("Mean luminance", f"{m['brightness']:.1f}", f"{m['brightness']-om['mean_luma']:+.1f}")
                k5.metric("Shadow lift", f"{m['shadow_lift']:.1f}" if pd.notna(m["shadow_lift"]) else "n/a")
                k6.metric("Blown highlights", f"{m['highlight_clip_pct']:.2f} %", f"{m['highlight_clip_pct']-om['highlight_clip_pct']:+.2f} pp", delta_color="inverse")

                a,b = st.columns([1.15, 1.0])
                with a:
                    st.markdown("**Luminance distribution**")
                    st.pyplot(histogram_figure(rgb, outputs), width="stretch")
                with b:
                    st.markdown("**Quality metrics (vs original)**")
                    disp = pd.DataFrame({
                        "Original": [om.get(k, np.nan) for k in METRIC_COLS],
                        method: [m[k] for k in METRIC_COLS],
                        "Δ": [m[k] - om[k] if pd.notna(om.get(k, np.nan)) else np.nan for k in METRIC_COLS],
                    }, index=[METRIC_LABEL[k] for k in METRIC_COLS])
                    st.dataframe(disp.style.format("{:.3f}"), width="stretch", height=372)
                with st.expander("Method note"):
                    title, desc = METHOD_INFO[method]
                    st.markdown(f"**{title}**  \n{desc}")

                if enable_yolo:
                    model, yerr = load_yolo()
                    st.markdown("---")
                    st.markdown(f"**YOLO litter detector · confidence ≥ {yconf:.2f}** (TACO-trained YOLO11s; mAP50=0.265 on model card — treat as visibility indicator, not ground truth)")
                    if model is None:
                        st.warning(yerr)
                    else:
                        ann_o, n_o, c_o, s_o, labels_o = run_yolo(rgb, model, yconf)
                        ann_e, n_e, c_e, s_e, labels_e = run_yolo(out, model, yconf)
                        d1,d2 = st.columns(2)
                        d1.image(ann_o, caption=f"Original — {n_o} detections" + (f", mean conf {c_o:.2f}" if n_o else ""), width="stretch")
                        d2.image(ann_e, caption=f"{method} — {n_e} detections" + (f", mean conf {c_e:.2f}" if n_e else ""), width="stretch")
                        det_df = pd.DataFrame([
                            {"input": "Original", "detections": n_o, "mean_confidence": c_o, "classes": s_o, "class_list": ", ".join(labels_o) if labels_o else "—"},
                            {"input": method, "detections": n_e, "mean_confidence": c_e, "classes": s_e, "class_list": ", ".join(labels_e) if labels_e else "—"},
                        ])
                        st.dataframe(det_df.style.format({"mean_confidence": "{:.3f}"}), width="stretch", hide_index=True)

            else:
                outputs, times = {}, {}
                for mname in METHODS:
                    outputs[mname], times[mname] = run_enhance(rgb, mname, {})
                om = original_metrics(rgb)

                # image row
                cols = st.columns(5)
                cols[0].image(rgb, caption="Original", width="stretch")
                for i,mname in enumerate(METHODS, start=1):
                    cols[i].image(outputs[mname], caption=f"{mname} · {times[mname]:.1f} ms", width="stretch")

                # metrics table
                rows = {}
                for mname in METHODS:
                    mm = compute_metrics(rgb, outputs[mname]); mm["time_ms"]=times[mname]; rows[mname]=mm
                metrics = pd.DataFrame(rows).T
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
                st.dataframe(table.style.format("{:.2f}").background_gradient(cmap="YlGnBu", subset=["RMS contrast","Entropy","SSIM"]), width="stretch")
                st.markdown("**Luminance distribution**")
                st.pyplot(histogram_figure(rgb, outputs), width="stretch")

                if enable_yolo:
                    model, yerr = load_yolo()
                    st.markdown("---")
                    st.markdown(f"**YOLO litter detector across variants · confidence ≥ {yconf:.2f}**")
                    if model is None:
                        st.warning(yerr)
                    else:
                        ann = {"Original": rgb}
                        rows_det = []
                        ann_o, n_o, c_o, s_o, labels_o = run_yolo(rgb, model, yconf)
                        ann["Original"] = ann_o
                        rows_det.append({"variant": "Original", "detections": n_o, "mean_conf": c_o, "classes": s_o, "class_list": ", ".join(labels_o) if labels_o else "—"})
                        for mname in METHODS:
                            a_img, n, c, s, labels = run_yolo(outputs[mname], model, yconf)
                            ann[mname] = a_img
                            rows_det.append({"variant": mname, "detections": n, "mean_conf": c, "classes": s, "class_list": ", ".join(labels) if labels else "—"})
                        # annotated image row
                        det_cols = st.columns(5)
                        det_cols[0].image(ann["Original"], caption=f"Original — {n_o} det.", width="stretch")
                        for i,mname in enumerate(METHODS, start=1):
                            r = [x for x in rows_det if x["variant"]==mname][0]
                            det_cols[i].image(ann[mname], caption=f"{mname} — {r['detections']} det.", width="stretch")
                        st.markdown("**YOLO detection output (per image/variant)**")
                        det_df = pd.DataFrame(rows_det)
                        st.dataframe(det_df.style.format({"mean_conf": "{:.3f}"}), width="stretch", hide_index=True)

    with engine_tab2:
        st.markdown("#### Pre-computed benchmark (from 04_Results/Evaluation_Tables)")
        if (TABLES/"summary_overall_mean.csv").exists():
            mean = read_csv_cached(str(TABLES/"summary_overall_mean.csv")).set_index("method")
            show = ["rms_contrast","entropy","ssim","brightness","highlight_clip_pct","shadow_lift","colour_shift_ab","sharpness_grad"]
            st.dataframe(mean.loc[list(METHODS), show].rename(columns=METRIC_LABEL).style.format("{:.3f}"), width="stretch")
        if (TABLES/"runtime_summary.csv").exists():
            rs = read_csv_cached(str(TABLES/"runtime_summary.csv"))
            sub = rs[(rs["width"]==1280)&(rs["height"]==720)&(rs["thread_mode"]=="default")].set_index("method")
            st.dataframe(pd.DataFrame({"Median ms":sub["median_ms"],"FPS":sub["fps_from_median"],"Working-set Δ MB":sub["working_set_delta_mb"],"Peak MB":sub["peak_wset_mb"]}).loc[list(METHODS)].style.format("{:.2f}"), width="stretch")
        st.caption("Edge target: 30–60 FPS @ 720p Jetson Orin Nano-class. CPU values above are measured proxy baselines.")
        figcols = st.columns(2)
        for i,fn in enumerate(["fig02_overall_metrics.png","fig04_runtime_vs_resolution.png","fig09_bandwidth_storage.png","fig10_detection.png"]):
            p = CHARTS/fn
            if p.exists(): figcols[i%2].image(str(p), caption=fn, width="stretch")
        if (TABLES/"detection_summary.csv").exists():
            st.markdown("#### YOLO litter detection summary")
            st.dataframe(read_csv_cached(str(TABLES/"detection_summary.csv")), width="stretch", hide_index=True)

    with engine_tab3:
        st.markdown("#### Core equations")
        st.latex(r"s_k = T(r_k) = (L-1)\sum_{j=0}^{k} p_r(r_j),\qquad p_r(r_j)=n_j/(MN)\quad (\mathrm{GHE})")
        st.latex(r"\tilde h(r_k)=\min(h(r_k),\beta),\quad T'(r_k)=\frac{L-1}{N_{tile}}\sum_{j=0}^{k}\tilde h(r_j)\quad (\mathrm{CLAHE\ clip+CDF})")
        st.latex(r"R_{MSR,i}(x,y)=\sum_{n=1}^{N} w_n\big(\log I_i(x,y)-\log(G_{\sigma_n}*I_i)(x,y)\big)\quad (\mathrm{MSR})")
        st.latex(r"R_{MSRCR,i}=G\Big(R_{MSR,i}\cdot \beta\big(\log(\alpha I_i)-\log(\sum_j I_j)\big)+b\Big)")
        st.latex(r"p_w(k)=p_{\max}\left(\frac{p(k)-p_{\min}}{p_{\max}-p_{\min}}\right)^{\alpha},\;\gamma(k)=1-\sum_{j=0}^{k}\frac{p_w(j)}{\sum_m p_w(m)},\;T(k)=\mathrm{round}((L-1)(k/(L-1))^{\gamma(k)})\;(\mathrm{AGC})")
        st.latex(r"\mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}")
        st.markdown("#### Why CLAHE (not homomorphic filtering)?")
        st.markdown(r"""
Homomorphic filtering models $f(x,y)=i(x,y)\!\cdot r(x,y)$, takes $\ln$, applies a high-pass in frequency domain, then exponentiates.
**CLAHE was selected** because it is $O(HW)$ with stable local control (clip limit $\beta$, tile grid), no FFT/halo ringing sensitivity, and maps directly to real-time edge deployment (30–60 FPS target on Jetson Orin Nano-class). HF is a valid alternative but less predictable for this coastal edge pipeline.
""")
        st.markdown("#### Coastal edge cases & resilience")
        st.markdown("""
- **Handled in demo:** strong sun glare, dark canopy shadows, cloudy low contrast, after-rain puddles/wet sand.
- **Field risks:** monsoon rain streaks/lens droplets, salt spray/aerosol fouling, wet reflective sand, thermal stress, wind vibration, night/low-light.
- **Mitigations:** hood + hydrophobic cleaning, auto-exposure/WB checks, thermal watchdog, blur/exposure quality gate, fallback to original frame; RAM-only processing, no raw-frame retention (PDPA 2010 / privacy-by-design).
- **Limitation:** no dedicated de-rain/defog module in this prototype (modular insertion point before CLAHE).
""")
        st.markdown("#### Honest limitations")
        st.markdown("""
- Laptop CPU timings are measured proxies; Jetson FPS is a design target/estimate (not measured on device).
- YOLO model (TACO-trained) mAP50=0.265 on model card; detections are visibility indicators, not ground-truth audit.
- Small benchmark (20 images) and 14 detection images — exploratory evidence.
- MSRCR is slow and can wash out bright scenes; CLAHE/AGC/GHE are real-time candidates.
""")

st.markdown("---")
st.caption("PantaiCare Kuantan · BCM3273 Multimedia Data Processing · Workstream A (Visual Telemetry & Preprocessing) · Alwani Binti Mohd Kamaruddin (CD24054) · Ts. Aziman Bin Abdullah · Pilot: Pantai Sepat, Kuantan, Pahang")
