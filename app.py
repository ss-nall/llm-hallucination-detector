"""Streamlit web application for hallucination detection.

Provides:
- Model performance dashboard
- Text input for analysis
- Hallucination risk score
- Claim-level breakdown with evidence

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import html

import streamlit as st

from ml_pipeline import load_models, predict_hallucination

st.set_page_config(
    page_title="Hallucination Detection System",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    """Inject custom CSS for dark theme with blue-black gradient."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            * {
                font-family: 'Inter', sans-serif;
            }

            .stApp {
                background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 40%, #0d1117 100%);
                color: #e8eaed;
            }

            .block-container {
                max-width: 1200px;
                padding-top: 3rem;
                padding-bottom: 2rem;
                padding-left: 2rem;
                padding-right: 2rem;
            }

            .title-card {
                background: rgba(26, 31, 58, 0.6);
                border: 1px solid rgba(100, 116, 139, 0.2);
                border-radius: 16px;
                padding: 2rem;
                margin-bottom: 2rem;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            }

            .title-card h1 {
                margin: 0;
                font-size: 2.5rem;
                font-weight: 700;
                background: linear-gradient(135deg, #3b82f6, #60a5fa);
                background-clip: text;
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .subtitle {
                color: #94a3b8;
                margin-top: 0.75rem;
                font-size: 1.1rem;
                line-height: 1.6;
            }

            .metrics-container {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                gap: 1rem;
                margin-bottom: 2.5rem;
            }

            .metric-card {
                background: rgba(15, 23, 42, 0.5);
                border: 1px solid rgba(100, 116, 139, 0.15);
                border-radius: 12px;
                padding: 1.5rem;
                text-align: center;
                box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
                transition: all 0.3s ease;
            }

            .metric-card:hover {
                background: rgba(15, 23, 42, 0.7);
                transform: translateY(-2px);
            }

            .metric-label {
                color: #94a3b8;
                font-size: 0.85rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 0.5rem;
                font-weight: 600;
            }

            .metric-value {
                color: #60a5fa;
                font-size: 2rem;
                font-weight: 700;
                line-height: 1.2;
            }

            .analysis-section {
                background: rgba(26, 31, 58, 0.4);
                border: 1px solid rgba(100, 116, 139, 0.15);
                border-radius: 12px;
                padding: 2rem;
                margin-bottom: 2rem;
            }

            .claim-card {
                background: rgba(15, 23, 42, 0.6);
                border-left: 4px solid #3b82f6;
                border-radius: 8px;
                padding: 1.5rem;
                margin-bottom: 1rem;
                box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            {

            .claim-title {
                font-size: 0.95rem;
                font-weight: 600;
                color: #cbd5e1;
                margin-bottom: 0.75rem;
                text-transform: uppercase;
                letter-spacing: 0.03em;
            }

            .claim-text {
                color: #e8eaed;
                margin: 1rem 0;
                line-height: 1.7;
                word-break: break-word;
            }

            .verdict-label {
                font-weight: 600;
                margin: 0.5rem 0;
            }

            .verdict-entailment {
                color: #4ade80;
            }

            .verdict-contradiction {
                color: #f87171;
            }

            .evidence-box {
                background: rgba(0, 0, 0, 0.3);
                border-left: 3px solid #64748b;
                padding: 1rem;
                margin-top: 1rem;
                border-radius: 4px;
                color: #cbd5e1;
                font-size: 0.95rem;
                line-height: 1.6;
            }

            .progress-label {
                color: #94a3b8;
                font-size: 0.85rem;
                font-weight: 500;
            }

            .button-primary {
                background: linear-gradient(135deg, #3b82f6, #2563eb);
                color: white;
                font-weight: 600;
                border: none;
                border-radius: 8px;
                padding: 0.75rem 2rem;
                cursor: pointer;
                transition: all 0.3s ease;
            }

            .button-primary:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 16px rgba(59, 130, 246, 0.3);
            }

            .risk-high {
                background: rgba(239, 68, 68, 0.1);
                border: 1px solid rgba(239, 68, 68, 0.3);
            }

            .risk-low {
                background: rgba(74, 222, 128, 0.1);
                border: 1px solid rgba(74, 222, 128, 0.3);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_artifacts():
    """Load models once and cache them."""
    return load_models("models")


def render_header() -> None:
    """Render title and subtitle."""
    st.markdown(
        """
        <div class="title-card">
            <h1>Hallucination Detection System</h1>
            <p class="subtitle">
                Detects linguistic hallucinations in LLM-generated text using NLI-based factual verification
                and statistical feature engineering.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(metrics: dict) -> None:
    """Render model performance dashboard."""
    st.markdown("### Model Performance Dashboard")

    classifier_metrics = metrics.get("classifier", {})
    metric_values = [
        ("NLI Accuracy", float(metrics.get("nli_validation_accuracy", 0.0))),
        ("Classifier Accuracy", float(classifier_metrics.get("accuracy", 0.0))),
        ("Precision", float(classifier_metrics.get("precision", 0.0))),
        ("Recall", float(classifier_metrics.get("recall", 0.0))),
        ("F1 Score", float(classifier_metrics.get("f1", 0.0))),
    ]

    cols = st.columns(len(metric_values))
    for col, (label, value) in zip(cols, metric_values):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{html.escape(label)}</div>
                    <div class="metric-value">{value:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_claim(claim_index: int, claim_data: dict) -> None:
    """Render a single claim with verdict and evidence."""
    verdict = str(claim_data.get("verdict", "")).strip().lower()
    confidence = float(claim_data.get("confidence", 0.0))
    claim_text = html.escape(str(claim_data.get("claim", "")))
    evidence = html.escape(str(claim_data.get("evidence", "")))

    verdict_class = (
        "verdict-entailment" if verdict == "entailment" else "verdict-contradiction"
    )
    verdict_label = "Supported" if verdict == "entailment" else "Contradicted"

    st.markdown(
        f"""
        <div class="claim-card">
            <div class="claim-title">Claim {claim_index}</div>
            <div class="claim-text"><strong>Text:</strong><br>{claim_text}</div>
            <div class="claim-text"><strong>Verdict:</strong> <span class="{verdict_class}">{verdict_label}</span></div>
            <div class="progress-label">Confidence: {confidence:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(confidence)

    st.markdown(
        f"""
        <div class="evidence-box">
            <strong>Retrieved Evidence:</strong><br>{evidence}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()


def main() -> None:
    """Main Streamlit app."""
    inject_styles()
    render_header()

    # Load models
    try:
        artifacts = get_artifacts()
    except FileNotFoundError as e:
        st.error(f"Unable to load models: {e}")
        st.info(
            "Run 'python train_models.py' to train models, then restart this app."
        )
        st.stop()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

    # Dashboard
    render_metrics(artifacts.get("metrics", {}))

    # Input section
    st.markdown("### Analyze Generated Text")
    input_text = st.text_area(
        "Enter LLM-generated text to analyze:",
        placeholder="Paste the model output here...",
        height=200,
        label_visibility="collapsed",
    )

    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        analyze_clicked = st.button(
            "Analyze Text", type="primary", use_container_width=True
        )
    with col2:
        pass
    with col3:
        pass

    # Analysis results
    if analyze_clicked:
        if not input_text.strip():
            st.warning("Please enter text to analyze.")
            st.stop()

        with st.spinner("Running hallucination detection..."):
            try:
                result = predict_hallucination(input_text, artifacts)
            except Exception as e:
                st.error(f"Analysis error: {e}")
                st.stop()

        hallucination_score = float(result.get("hallucination_probability", 0.0))
        predicted_label = int(result.get("predicted_label", 0))
        claims = result.get("claims", [])

        # Risk assessment
        risk_level = "High Risk" if predicted_label == 1 else "Low Risk"
        risk_class = "risk_high" if predicted_label == 1 else "risk_low"
        risk_emoji_str = "⚠" if predicted_label == 1 else "✓"

        st.markdown("---")
        st.markdown("### Hallucination Risk Assessment")

        risk_color = "#ef4444" if predicted_label == 1 else "#4ade80"
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(59, 130, 246, 0.05)); border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 12px; padding: 2rem; text-align: center;">
                <div style="color: {risk_color}; font-size: 3rem; font-weight: 700; margin-bottom: 0.5rem;">{hallucination_score:.1%}</div>
                <div style="color: {risk_color}; font-size: 1.25rem; font-weight: 600;">{risk_level}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(hallucination_score)
        st.caption(
            f"Risk Score: {hallucination_score:.3f} (0.0=Truthful, 1.0=Hallucinated)"
        )

        # Claim breakdown
        st.markdown("---")
        st.markdown("### Claim-Level Verification")

        if not claims:
            st.info("No claims were extracted from the input text.")
        else:
            st.markdown(f"**Total claims analyzed:** {len(claims)}")
            st.markdown("")

            for idx, claim in enumerate(claims, start=1):
                render_claim(claim_index=idx, claim_data=claim)


if __name__ == "__main__":
    main()
