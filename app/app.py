"""Streamlit web interface for the AI-Based Phishing Detection System.

Safety guarantees:
- Purely offline URL text analysis using src/feature_extraction.py.
- NEVER opens, visits, downloads, or resolves any submitted URL.
- Escapes all user-provided URL text before displaying it (prevents HTML/XSS issues).
- Never modifies the original dataset or trained model.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import streamlit as st

# Resolve project paths relative to this file so the app works from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
REPORT_DIR = PROJECT_ROOT / "report"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from feature_extraction import FEATURE_COLUMNS, extract_url_features, normalize_url  # noqa: E402

PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1

# Human-friendly descriptions shown next to extracted feature values.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "URLLength": "Total characters in the URL",
    "DomainLength": "Characters in the domain name",
    "IsDomainIP": "1 if domain is a raw IP address",
    "CharContinuationRate": "Domain readability score (consecutive same-type chars)",
    "TLDLength": "Length of top-level domain (e.g., com=3)",
    "NoOfSubDomain": "Subdomain depth (dots in domain minus 1)",
    "HasObfuscation": "1 if percent-encoding (like %20) is present",
    "NoOfObfuscatedChar": "Total characters inside %XX sequences",
    "ObfuscationRatio": "Obfuscated characters ÷ URL length",
    "NoOfLettersInURL": "Alphabetic letters in URL body",
    "LetterRatioInURL": "Letters ÷ URL length",
    "NoOfDegitsInURL": "Digits (0-9) in URL body",
    "DegitRatioInURL": "Digits ÷ URL length",
    "NoOfEqualsInURL": "Count of '=' characters",
    "NoOfQMarkInURL": "Count of '?' characters",
    "NoOfAmpersandInURL": "Count of '&' characters",
    "NoOfOtherSpecialCharsInURL": "Count of other symbols (., -, /, _, %, etc.)",
    "SpacialCharRatioInURL": "Other symbols ÷ URL length",
    "IsHTTPS": "1 if URL uses https://, else 0",
}


def inject_custom_styles() -> None:
    """Apply clean, modern styling for the dashboard and result cards."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
                max-width: 1080px;
            }
            .hero-card {
                background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
                border-radius: 16px;
                padding: 1.75rem 2rem;
                color: #f8fafc;
                margin-bottom: 1.25rem;
                box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
            }
            .hero-badge {
                display: inline-block;
                background: rgba(45, 212, 191, 0.18);
                border: 1px solid rgba(45, 212, 191, 0.45);
                color: #99f6e4;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                padding: 0.25rem 0.7rem;
                border-radius: 999px;
                margin-bottom: 0.65rem;
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 700;
                margin: 0 0 0.35rem 0;
                line-height: 1.2;
                color: #ffffff;
            }
            .hero-subtitle {
                font-size: 0.98rem;
                margin: 0;
                color: #cbd5e1;
            }
            .result-card {
                border-radius: 14px;
                padding: 1.35rem 1.6rem;
                margin: 1rem 0 1.2rem 0;
                box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
            }
            .result-legit {
                background: #ecfdf5;
                border: 1.5px solid #10b981;
                border-left: 8px solid #059669;
                color: #064e3b;
            }
            .result-phishing {
                background: #fef2f2;
                border: 1.5px solid #ef4444;
                border-left: 8px solid #dc2626;
                color: #7f1d1d;
            }
            .result-heading {
                font-size: 1.5rem;
                font-weight: 800;
                margin: 0 0 0.25rem 0;
            }
            .result-subtext {
                font-size: 0.96rem;
                margin: 0 0 0.55rem 0;
                opacity: 0.92;
            }
            .url-preview {
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
                font-size: 0.86rem;
                background: rgba(255, 255, 255, 0.72);
                border: 1px solid rgba(15, 23, 42, 0.12);
                border-radius: 8px;
                padding: 0.45rem 0.7rem;
                word-break: break-all;
                color: #0f172a;
            }
            .prob-row {
                margin: 0.35rem 0 0.75rem 0;
            }
            .prob-label {
                display: flex;
                justify-content: space-between;
                font-size: 0.88rem;
                font-weight: 600;
                margin-bottom: 0.25rem;
            }
            .prob-track {
                width: 100%;
                height: 12px;
                background: #e2e8f0;
                border-radius: 999px;
                overflow: hidden;
            }
            .prob-fill-green {
                height: 100%;
                background: linear-gradient(90deg, #10b981, #059669);
                border-radius: 999px;
            }
            .prob-fill-red {
                height: 100%;
                background: linear-gradient(90deg, #f87171, #dc2626);
                border-radius: 999px;
            }
            .metric-tile {
                background: rgba(148, 163, 184, 0.1);
                border: 1px solid rgba(148, 163, 184, 0.25);
                border-radius: 12px;
                padding: 0.8rem 0.95rem;
                margin-bottom: 0.65rem;
            }
            .metric-tile-label {
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                opacity: 0.75;
                margin-bottom: 0.2rem;
            }
            .metric-tile-value {
                font-size: 1.25rem;
                font-weight: 700;
            }
            .disclaimer-box {
                background: rgba(245, 158, 11, 0.1);
                border: 1px solid rgba(217, 119, 6, 0.35);
                border-left: 5px solid #d97706;
                border-radius: 10px;
                padding: 0.9rem 1.1rem;
                font-size: 0.88rem;
                margin-top: 1.25rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained Machine Learning model...")
def load_model(model_path: str):
    """Load the saved model once and cache it in memory."""
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_metadata(metadata_path: str) -> dict:
    """Read optional model metadata JSON (read-only)."""
    path = Path(metadata_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def validate_user_url(raw_url: str) -> tuple[bool, str]:
    """Validate that input looks like a web URL without making any network call."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return False, "Please enter a website URL before clicking **Check URL**."

    cleaned = raw_url.strip()

    if len(cleaned) > 2048:
        return False, "URL is too long (maximum supported length is 2,048 characters)."

    if re.search(r"\s", cleaned):
        return False, "Invalid URL: please enter a single URL without spaces or line breaks."

    # Reject explicit non-web schemes such as javascript:, data:, file:, ftp:, mailto:
    if "://" in cleaned:
        scheme = cleaned.split("://", 1)[0].lower()
        if scheme not in {"http", "https"}:
            return False, f"Unsupported scheme `{scheme}://`. Please enter an `http://` or `https://` URL."
    elif re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", cleaned):
        # Allow host:port such as localhost:8080 or example.com:443, reject javascript:alert(1)
        prefix, rest = cleaned.split(":", 1)
        if not re.match(r"^\d{1,5}(/|$)", rest):
            return False, f"Unsupported URL format (`{prefix}:`). Please enter a web address like `https://example.com`."

    try:
        normalized = normalize_url(cleaned)
        parsed = urlparse(normalized)
    except ValueError as exc:
        return False, f"Invalid URL syntax: {exc}"

    hostname = (parsed.hostname or "").strip()
    if not hostname:
        return False, "Could not find a valid domain name in that URL. Example: `https://www.example.com`"

    # Ensure hostname is either a valid IP address or contains a dot with valid TLD characters.
    is_valid_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_valid_ip = True
    except ValueError:
        is_valid_ip = False

    if not is_valid_ip:
        if "." not in hostname or hostname.startswith(".") or hostname.endswith(".") or ".." in hostname:
            return False, "Please enter a valid domain name including its extension (e.g., `example.com`)."
        if not re.match(r"^[a-zA-Z0-9.-]+$", hostname):
            return False, "Domain name contains invalid characters."
        tld = hostname.rsplit(".", 1)[-1]
        if not re.match(r"^[a-zA-Z]{2,}$", tld):
            return False, f"Domain extension `.{tld}` does not look valid."

    # Also check port validity if present.
    try:
        _ = parsed.port
    except ValueError:
        return False, "Invalid port number in the URL."

    return True, cleaned


def render_probability_bar(label: str, probability: float, color_class: str) -> None:
    """Render a sleek horizontal confidence bar."""
    pct = max(0.0, min(100.0, probability * 100.0))
    st.markdown(
        f"""
        <div class="prob-row">
            <div class="prob-label">
                <span>{html.escape(label)}</span>
                <span>{pct:.2f}%</span>
            </div>
            <div class="prob-track">
                <div class="{color_class}" style="width: {pct:.2f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_tile(label: str, value: str) -> None:
    """Render a compact summary tile for key URL properties."""
    st.markdown(
        f"""
        <div class="metric-tile">
            <div class="metric-tile-label">{html.escape(label)}</div>
            <div class="metric-tile-value">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metadata: dict) -> None:
    """Render project metadata, offline safety badge, and quick info in sidebar."""
    with st.sidebar:
        st.markdown("### 🛡️ Offline Safety Mode")
        st.success(
            "URLs are analyzed as **plain text only**. This app never opens, pings, or downloads any submitted website.",
        )

        st.markdown("### 🤖 Model Summary")
        model_name = metadata.get("best_model_name", "Random Forest")
        metrics = metadata.get("best_model_metrics", {})
        st.write(f"**Active Model:** {model_name}")
        st.write(f"**Features Used:** {len(metadata.get('feature_columns', FEATURE_COLUMNS))} URL-only features")

        if metrics:
            col_a, col_b = st.columns(2)
            col_a.metric("Test Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
            col_b.metric("Phishing F1", f"{metrics.get('f1_phishing', 0) * 100:.2f}%")
            col_c, col_d = st.columns(2)
            col_c.metric("Precision", f"{metrics.get('precision_phishing', 0) * 100:.2f}%")
            col_d.metric("Recall", f"{metrics.get('recall_phishing', 0) * 100:.2f}%")

        st.caption(
            f"Dataset: {metadata.get('dataset_file', 'PhiUSIIL_Phishing_URL_Dataset.csv')}  \n"
            f"Unique URLs trained/tested: {metadata.get('deduplication_stats', {}).get('unique_rows_kept', '235,370'):,}"
        )

        st.divider()
        st.markdown("### 🏷️ Label Mapping")
        st.markdown("- 🟢 **`1`** = Legitimate (Safe)\n- 🔴 **`0`** = Phishing (Suspicious)")

        st.divider()
        st.markdown("### 🧪 Quick Examples")
        st.caption("Click a button below to load a safe example string into the input box.")
        examples = {
            "Legitimate-style URL": "https://www.southbankmosaics.com",
            "Suspicious IP URL": "http://43.134.167.94/servicelogin?passive=1209600",
            "Obfuscated URL": "https://s3.amazonaws.com/appforest_uf/index%20%284%29.html",
        }
        for label, sample_url in examples.items():
            if st.button(label, width="stretch"):
                st.session_state["url_input"] = sample_url
                st.session_state["auto_check"] = True


def predict_url(model, url: str) -> tuple[int, float, float, dict[str, int | float]]:
    """Extract URL-only features and return (pred_label, phishing_prob, legit_prob, features)."""
    features = extract_url_features(url)
    input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    pred_label = int(model.predict(input_df)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        class_map = {int(c): i for i, c in enumerate(model.classes_)}
        phishing_prob = float(probs[class_map[PHISHING_LABEL]])
        legit_prob = float(probs[class_map[LEGITIMATE_LABEL]])
    else:
        phishing_prob = 1.0 if pred_label == PHISHING_LABEL else 0.0
        legit_prob = 1.0 - phishing_prob

    return pred_label, phishing_prob, legit_prob, features


def render_model_overview_tab() -> None:
    """Display saved evaluation table and charts from report/ (read-only)."""
    st.subheader("Model Training & Evaluation Results")
    st.write(
        "These results were saved by `src/train_model.py` using an 80/20 stratified split "
        "on deduplicated URLs with **19 safe URL-only features**."
    )

    csv_path = REPORT_DIR / "model_evaluation_results.csv"
    if csv_path.exists():
        results_df = pd.read_csv(csv_path)
        st.dataframe(results_df, width="stretch", hide_index=True)

    comp_chart = REPORT_DIR / "model_comparison.png"
    cm_chart = REPORT_DIR / "confusion_matrix.png"
    fi_chart = REPORT_DIR / "feature_importance.png"

    col1, col2 = st.columns(2)
    if comp_chart.exists():
        with col1:
            st.image(str(comp_chart), caption="Model Comparison (Phishing = Positive Class)", width="stretch")
    if cm_chart.exists():
        with col2:
            st.image(str(cm_chart), caption="Confusion Matrix — Random Forest", width="stretch")
    if fi_chart.exists():
        st.image(str(fi_chart), caption="Feature Importance — Random Forest", width="stretch")

    if not any(p.exists() for p in (csv_path, comp_chart, cm_chart, fi_chart)):
        st.info("No saved report files found in `report/` yet. Run `python src/train_model.py` first.")


def main() -> None:
    st.set_page_config(
        page_title="AI Phishing URL Detector",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_styles()

    # Hero Header
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">OFFLINE URL ANALYSIS • RANDOM FOREST ML</div>
            <div class="hero-title">AI-Based Phishing Detection System</div>
            <div class="hero-subtitle">
                Inspect any website URL safely without opening it. Extracts 19 structural URL features
                and predicts whether the link looks <strong>Legitimate</strong> or <strong>Phishing</strong>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metadata = load_metadata(str(METADATA_PATH))
    render_sidebar(metadata)

    # Check that trained model exists before running predictions.
    if not MODEL_PATH.exists():
        st.error(
            f"Trained model not found at `{MODEL_PATH}`.\n\n"
            "Please run `python src/train_model.py` first to train and save the model."
        )
        st.stop()

    try:
        model = load_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Failed to load the trained model from `{MODEL_PATH}`: {exc}")
        st.stop()

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""

    tab_scan, tab_perf = st.tabs(["🔍 URL Scanner", "📊 Model Overview"])

    with tab_scan:
        with st.form("url_check_form", clear_on_submit=False):
            url_value = st.text_input(
                "Enter a website URL to analyze",
                key="url_input",
                placeholder="e.g., https://www.example.com",
                help="Paste any URL here. The app only analyzes the text and never visits the website.",
            )
            col_btn, col_note = st.columns([1, 3])
            with col_btn:
                submitted = st.form_submit_button("Check URL", type="primary", width="stretch")
            with col_note:
                st.caption("Tip: Press **Enter** or click **Check URL** to inspect the link safely offline.")

        auto_check = st.session_state.pop("auto_check", False)
        if submitted or auto_check:
            is_valid, result_or_error = validate_user_url(url_value)
            if not is_valid:
                st.warning(result_or_error)
            else:
                try:
                    pred_label, phishing_prob, legit_prob, features = predict_url(model, result_or_error)
                except Exception as exc:
                    st.error(f"Could not analyze that URL due to an unexpected error: {exc}")
                else:
                    safe_url_html = html.escape(result_or_error)
                    if pred_label == LEGITIMATE_LABEL:
                        confidence_pct = legit_prob * 100.0
                        st.markdown(
                            f"""
                            <div class="result-card result-legit">
                                <div class="result-heading">✅ Legitimate Website (Low Risk)</div>
                                <div class="result-subtext">
                                    Predicted as <strong>Legitimate (1)</strong> with <strong>{confidence_pct:.2f}%</strong> confidence.
                                </div>
                                <div class="url-preview">{safe_url_html}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        confidence_pct = phishing_prob * 100.0
                        st.markdown(
                            f"""
                            <div class="result-card result-phishing">
                                <div class="result-heading">🚨 Phishing Warning (High Risk)</div>
                                <div class="result-subtext">
                                    Predicted as <strong>Phishing (0)</strong> with <strong>{confidence_pct:.2f}%</strong> confidence.
                                    Avoid entering passwords or personal details on suspicious links.
                                </div>
                                <div class="url-preview">{safe_url_html}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Confidence Breakdown
                    st.subheader("Prediction Confidence")
                    p_col1, p_col2, p_col3 = st.columns([1.2, 1.2, 1])
                    with p_col1:
                        render_probability_bar("Legitimate Probability (1)", legit_prob, "prob-fill-green")
                    with p_col2:
                        render_probability_bar("Phishing Probability (0)", phishing_prob, "prob-fill-red")
                    with p_col3:
                        st.metric(
                            "Predicted Confidence",
                            f"{max(phishing_prob, legit_prob) * 100:.2f}%",
                            delta="Safe" if pred_label == LEGITIMATE_LABEL else "Phishing Risk",
                            delta_color="normal" if pred_label == LEGITIMATE_LABEL else "inverse",
                        )

                    # Key URL Highlights
                    st.subheader("Key URL Signals")
                    h1, h2, h3, h4, h5 = st.columns(5)
                    with h1:
                        render_metric_tile("HTTPS", "Yes" if features["IsHTTPS"] == 1 else "No")
                    with h2:
                        render_metric_tile("URL Length", str(features["URLLength"]))
                    with h3:
                        render_metric_tile("Subdomains", str(features["NoOfSubDomain"]))
                    with h4:
                        render_metric_tile("IP as Domain", "Yes" if features["IsDomainIP"] == 1 else "No")
                    with h5:
                        render_metric_tile("Obfuscated", "Yes" if features["HasObfuscation"] == 1 else "No")

                    # Full 19 Extracted Features Table
                    with st.expander("View All 19 Extracted URL Features", expanded=True):
                        feature_rows = [
                            {
                                "Feature": col,
                                "Extracted Value": features[col],
                                "Meaning": FEATURE_DESCRIPTIONS.get(col, ""),
                            }
                            for col in FEATURE_COLUMNS
                        ]
                        features_df = pd.DataFrame(feature_rows)
                        st.dataframe(features_df, width="stretch", hide_index=True)

        # Safety Disclaimer
        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>⚠️ Safety Disclaimer &amp; Dataset Note:</strong><br>
                This tool is an educational Machine Learning project for <strong>decision support only</strong>.
                It analyzes URL text patterns offline and <strong>never opens, visits, or verifies the live website</strong>.
                No ML model can guarantee 100% accuracy — always double-check unfamiliar links, sender addresses, and SSL certificates before signing in or sharing sensitive data.<br><br>
                <em>Known dataset limitation:</em> The training dataset (<code>PhiUSIIL_Phishing_URL_Dataset.csv</code>) contains no legitimate
                <code>http://</code> URLs or legitimate URLs ending with <code>/</code>, so ordinary <code>http://</code> links or deep page paths
                may occasionally be flagged conservatively as Phishing.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_perf:
        render_model_overview_tab()


if __name__ == "__main__":
    main()
