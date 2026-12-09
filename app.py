




# ============================================================
# JOBSHIELD — COMPLETE GRADIO CELL (GRADIO 6.32 COMPATIBLE)
# ONLY REQUESTED CHANGES:
# 1. Model Interpretation uses simple, user-friendly explanations.
# 2. Scanner magnifying glass follows an oval orbit around the
#    stationary shield and stays upright (does not spin on itself).
# The original full-screen JOBSHIELD intro animation is unchanged.
# ============================================================

import os
import joblib
import gradio as gr
import pandas as pd
import numpy as np
import html
import re
from scipy.sparse import hstack

# ---------------- LOAD TRAINED MODEL ARTIFACTS ----------------
# Keep these three .pkl files in the same directory as app.py.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

tfidf_vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
svm_combined_model = joblib.load(os.path.join(BASE_DIR, "svm_combined_model.pkl"))
structured_preprocessor = joblib.load(os.path.join(BASE_DIR, "structured_preprocessor.pkl"))

# ---------------- PREDICTION FUNCTION ----------------

STRUCTURED_COLUMNS = [
    "location",
    "salary_range",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

def prepare_job_features(job_details):
    text = " ".join([
        str(job_details.get("title", "")),
        str(job_details.get("company_profile", "")),
        str(job_details.get("description", "")),
        str(job_details.get("requirements", "")),
        str(job_details.get("benefits", ""))
    ])

    text_features = tfidf_vectorizer.transform([text])

    structured_df = pd.DataFrame([{
        col: job_details.get(col, None)
        for col in STRUCTURED_COLUMNS
    }])

    structured_features = structured_preprocessor.transform(
        structured_df
    )

    combined_features = hstack([
        text_features,
        structured_features
    ]).tocsr()

    return combined_features


def predict_job(job_details):
    features = prepare_job_features(job_details)

    score = float(
        svm_combined_model.decision_function(features)[0]
    )

    if score >= 0:
        prediction = "Potentially Fraudulent Job"
    else:
        prediction = "Likely Genuine Job"

    return prediction, score
    
# ---------------- USER-FRIENDLY FEATURE EXPLANATIONS ----------------

def explain_feature(feature_name):
    """Convert meaningful model features into clear explanations."""

    name = str(feature_name).lower().strip()

    # Structured numeric features
    numeric_labels = {
        "has_company_logo": "The dataset indicates that a company logo is provided. This alone does not verify the employer.",
        "has_questions": "The posting includes screening questions. This does not guarantee that the employer is genuine.",
        "telecommuting": "The role is marked as suitable for remote work.",
    }

    if name.startswith("numeric__"):
        field = name.replace("numeric__", "", 1)
        return numeric_labels.get(field)

    # Structured categorical features
    if name.startswith("categorical__"):
        encoded_value = name.replace("categorical__", "", 1)

        field_labels = {
            "required_experience": "required experience",
            "required_education": "education requirement",
            "employment_type": "employment type",
            "salary_range": "salary range",
            "location": "location",
            "industry": "industry",
            "function": "job function"
        }

        for field in sorted(field_labels, key=len, reverse=True):
            prefix = field + "_"

            if encoded_value.startswith(prefix):
                value = encoded_value[len(prefix):].replace("_", " ")
                return (
                    f"The listed {field_labels[field]} is: {value}."
                )

        return None

    # Meaningful text features only.
    text_explanations = {
        "entry": "The posting refers to entry-level work. Check whether the responsibilities and pay are realistic.",
        "entry level": "The posting is aimed at entry-level applicants.",
        "earn": "The posting discusses potential earnings. Verify the advertised compensation.",
        "earning": "The posting discusses potential earnings. Verify the advertised compensation.",
        "income": "The posting makes claims about income. Check whether the amount and conditions are clearly explained.",
        "guaranteed": "The posting uses a guarantee-related claim. Check exactly what is being guaranteed.",
        "guaranteed selection": "The posting promises selection. Genuine employers normally use a screening process.",
        "registration": "The posting refers to registration. Check whether any payment is being requested.",
        "fee": "The posting refers to a fee. Verify the purpose and recipient before making any payment.",
        "registration fee": "The posting mentions a registration fee. Verify the employer independently before paying.",
        "application fee": "The posting mentions an application fee. Be cautious about paying to apply for a job.",
        "processing fee": "The posting mentions a processing fee. Verify this requirement independently.",
        "training fee": "The posting mentions a training fee. Check whether the training provider and charges are legitimate.",
        "refundable": "The posting describes a payment as refundable. A refund promise does not guarantee safety.",
        "payment": "The posting refers to payment. Check whether applicants are being asked to pay money.",
        "deposit": "The posting refers to a deposit. Verify why an applicant would need to pay it.",
        "interview": "The posting discusses an interview. Check whether the recruitment process is clearly described.",
        "no interview": "The posting says an interview is not required. Verify the employer and selection process.",
        "experience": "The posting specifies or discusses work experience.",
        "remote": "The position is described as remote. Remote work alone does not establish legitimacy.",
        "salary": "The posting includes salary-related information. Compare it with the role and responsibilities.",
        "urgent": "The posting uses urgent hiring language. Check whether it is pressuring applicants to act quickly.",
        "online": "The posting describes online work. Verify the actual duties and employer.",
        "recruitment": "The posting discusses recruitment-related information."
    }

    readable_name = name.replace("_", " ")

    # Prefer longer, more meaningful phrases.
    for phrase in sorted(text_explanations, key=len, reverse=True):
        if readable_name == phrase:
            return text_explanations[phrase]

    # Ignore generic words and unhelpful fragments.
    return None


def get_feature_explanations(job_details):
    features = prepare_job_features(job_details)

    text_names = list(
        tfidf_vectorizer.get_feature_names_out()
    )

    structured_names = list(
        structured_preprocessor.get_feature_names_out()
    )

    feature_names = text_names + structured_names

    coefficients = svm_combined_model.coef_[0]
    active_values = features.toarray()[0]

    contributions = active_values * coefficients

    if len(feature_names) != len(contributions):
        return """
        <div class="explanation-grid">
            <div class="explanation-card">
                <p>We could not prepare the explanation for this posting.</p>
            </div>
        </div>
        """

    active_indices = np.where(active_values != 0)[0]

    fraud_features = [
        (feature_names[i], contributions[i])
        for i in active_indices
        if contributions[i] > 0
    ]

    genuine_features = [
        (feature_names[i], contributions[i])
        for i in active_indices
        if contributions[i] < 0
    ]

    fraud_features.sort(key=lambda x: x[1], reverse=True)
    genuine_features.sort(key=lambda x: x[1])

    def make_list(items):
        readable_items = []
        seen = set()

        for name, value in items:
            explanation = explain_feature(name)

            if explanation and explanation not in seen:
                readable_items.append(explanation)
                seen.add(explanation)

        if not readable_items:
            return (
                "<li><span>No specific, meaningful model signals "
                "were available in this group.</span></li>"
            )

        output = ""

        for explanation in readable_items[:5]:
            safe_explanation = html.escape(explanation)
            output += f"<li><span>{safe_explanation}</span></li>"

        return output

    # Collect the original job-posting text for separate risk checks.
    def collect_text(value):
        if isinstance(value, dict):
            return " ".join(
                collect_text(item) for item in value.values()
            )

        if isinstance(value, (list, tuple, set)):
            return " ".join(
                collect_text(item) for item in value
            )

        if value is None:
            return ""

        return str(value)

    job_text = collect_text(job_details)

    # These are additional review checks, not SVM contributions.
    risk_checks = [
        (
            r"\b(registration|application|processing|training)\s+fee\b",
            "Possible application or registration fee",
            "The posting mentions a fee connected with applying or joining. Verify the employer independently before paying."
        ),
        (
            r"\bguaranteed\s+(selection|job|placement)\b",
            "Guaranteed selection claim",
            "The posting promises selection. Check whether a genuine screening process exists."
        ),
        (
            r"\bno\s+interview\b",
            "No interview mentioned",
            "The posting says an interview is not required. Verify the employer and recruitment process."
        ),
        (
            r"\brefundable\s+(registration|application|processing)\s+fee\b",
            "Refundable payment claim",
            "Calling a fee refundable does not guarantee that the money will be returned."
        ),
        (
            r"\b(pay|payment)\b.{0,60}\b(before|prior to|to receive|to activate)\b",
            "Payment before joining",
            "The wording suggests payment may be required before joining or receiving employment details. Verify this independently."
        )
    ]

    review_items = []
    seen_checks = set()

    for pattern, heading, explanation in risk_checks:
        if re.search(pattern, job_text, re.IGNORECASE):
            if heading not in seen_checks:
                review_items.append((heading, explanation))
                seen_checks.add(heading)

    review_html = ""

    if review_items:
        review_html = """
        <div class="explanation-card fraud-signals">
            <h3>Important details to review</h3>
            <p>
                These additional wording checks found potentially
                concerning details in the posting. They are separate
                from the SVM contribution calculation and are not
                proof of fraud.
            </p>
            <ul>
        """

        for heading, explanation in review_items:
            review_html += (
                "<li><span><strong>"
                + html.escape(heading)
                + ":</strong> "
                + html.escape(explanation)
                + "</span></li>"
            )

        review_html += """
            </ul>
        </div>
        """

    return f"""
    <div class="explanation-grid">

        <div class="explanation-card fraud-signals">
            <h3>Why the model leaned toward fraud</h3>
            <p>
                These meaningful features contributed toward the
                potentially fraudulent classification. They are
                signals to review, not proof of fraud.
            </p>
            <ul>{make_list(fraud_features)}</ul>
        </div>

        <div class="explanation-card genuine-signals">
            <h3>What moved the model toward genuine</h3>
            <p>
                These features contributed toward the likely genuine
                classification. They do not prove that the employer
                or job is safe.
            </p>
            <ul>{make_list(genuine_features)}</ul>
        </div>

        {review_html}

    </div>
    """


# ---------------- SCANNER ANIMATION ----------------

# ---------------- SCANNER ANIMATION ----------------

def start_scanning():
    return """
    <div class="scanner-area">
        <div class="scan-shield">
            <div class="shield-symbol">🛡️</div>

            <div class="magnifier-orbit">
                <div class="magnifier"></div>
            </div>
        </div>
        <h3>JOBSHIELD AI IS SCANNING</h3>
        <p>Checking job details and identifying suspicious signals...</p>
        <div class="scan-progress">
            <div class="scan-progress-inner"></div>
        </div>
    </div>
    """


# ---------------- RESULT DASHBOARD ----------------

def check_job(
    title,
    company_profile,
    description,
    requirements,
    benefits,
    location,
    salary_range,
    employment_type,
    required_experience,
    required_education,
    industry,
    function,
    telecommuting,
    has_company_logo,
    has_questions
):

    try:
        job_details = {
            "title": title,
            "company_profile": company_profile,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "location": location,
            "salary_range": salary_range,
            "employment_type": employment_type,
            "required_experience": required_experience,
            "required_education": required_education,
            "industry": industry,
            "function": function,
            "telecommuting": 1 if telecommuting == "Yes" else 0,
            "has_company_logo": 1 if has_company_logo == "Yes" else 0,
            "has_questions": 1 if has_questions == "Yes" else 0
        }

        if not str(title).strip() or not str(description).strip():
            return (
                "<div class='error-box'>Please enter at least the job title and description.</div>",
                gr.update(visible=True),
                ""
            )

        prediction, score = predict_job(job_details)

        is_fraud = score >= 0

        explanation_html = get_feature_explanations(job_details)

        if is_fraud:
            status_class = "fraud-result"
            status_icon = "⚠️"
            status_title = "Potentially Fraudulent Job"
            status_description = (
                "The model detected patterns that are more "
                "closely associated with fraudulent job postings."
            )
        else:
            status_class = "genuine-result"
            status_icon = "✓"
            status_title = "Likely Genuine Job"
            status_description = (
                "The model detected patterns that are more "
                "closely associated with genuine job postings."
            )

        result_html = f"""
        <div class="dashboard">

            <div class="dashboard-heading">
                <div>
                    <span class="eyebrow">JOBSHIELD ANALYSIS REPORT</span>
                    <h1>Job Screening Results</h1>
                    <p>AI-powered job posting analysis</p>
                </div>
                <div class="report-icon">🛡️</div>
            </div>

            <div class="dashboard-columns">

                <div class="classification-panel {status_class}">
                    <span class="result-icon">{status_icon}</span>
                    <span class="eyebrow">MODEL CLASSIFICATION</span>
                    <h2>{status_title}</h2>
                    <p>{status_description}</p>

                    <div class="score-card">
                        <span>SVM Decision Score</span>
                        <strong>{score:+.4f}</strong>
                        <small>
                            A score above or equal to 0 indicates the
                            fraudulent class; below 0 indicates the
                            genuine class.
                        </small>
                    </div>
                </div>

                <div class="reason-panel">
                    <span class="eyebrow">MODEL INTERPRETATION</span>
                    <h2>Why did the model decide this?</h2>
                    <p>
                        Here are some job-posting details that influenced
                        the model's result, explained in simpler language.
                    </p>
                    {explanation_html}
                </div>

            </div>

            <div class="disclaimer">
                <strong>Important:</strong>
                This is an AI-based screening result, not a confirmation
                that a job is fraudulent or genuine. Feature contributions
                show how the model arrived at its score; they do not prove
                wrongdoing. Always verify the employer independently.
                The SVM decision score is not a probability or confidence
                percentage.
            </div>

        </div>
        """

        return result_html, gr.update(visible=True), ""

    except Exception as e:
        error_message = html.escape(str(e))

        return (
            f"""
            <div class="error-box">
                <h3>Analysis Error</h3>
                <p>{error_message}</p>
                <p>Please check the inputs and try again.</p>
            </div>
            """,
            gr.update(visible=True),
            ""
        )


# ---------------- SAMPLE JOB ----------------

def load_sample_job():
    return (
        "Software Developer",
        "We are an established software development company.",
        "We are looking for a Software Developer to join our engineering team. "
        "The candidate will work on web applications and software solutions.",
        "Knowledge of Python, SQL, problem solving and software development.",
        "Health insurance, paid leave and professional development opportunities.",
        "India",
        "Not disclosed",
        "Full-time",
        "Entry level",
        "Bachelor's Degree",
        "Information Technology",
        "Engineering",
        "No",
        "Yes",
        "Yes"
    )


# ---------------- CLEAR ALL ----------------

def clear_all():
    return (
        "", "", "", "", "",
        "", "",
        "", "", "", "", "",
        "No", "No", "No",
        "",
        gr.update(visible=False),
        ""
    )


# ---------------- CLOSE RESULT ----------------

def close_result():
    return (
        "",
        gr.update(visible=False),
        ""
    )


# ---------------- CSS ----------------

custom_css = """

/* MAIN BACKGROUND */

body, .gradio-container {
    background: linear-gradient(135deg, #06152e, #0b2850, #102f59) !important;
    color: #ffffff !important;
}

.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
}

footer {
    display: none !important;
}

/* HIDE API / SETTINGS ELEMENTS WHERE POSSIBLE */

.api-docs,
.api-info,
.built-with,
button[aria-label*="Settings"],
button[aria-label*="API"],
a[href*="/api"],
a[href*="docs"] {
    display: none !important;
}

/* ORIGINAL FULL-SCREEN JOBSHIELD INTRO ANIMATION — UNCHANGED */
#jobshield-intro {
    position: fixed;
    inset: 0;
    z-index: 999999;
    background: radial-gradient(circle at center, #142B50, #050B18 75%);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    overflow: hidden;
    animation: introDisappear 0.9s ease 5.5s forwards;
}

.intro-brand {
    position: relative;
    width: min(600px, 96vw);
    height: 300px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    animation: brandAppear 1.2s ease both;
}

.intro-brand h1 {
    position: relative;
    z-index: 3;
    color: #FFFFFF !important;
    font-size: clamp(35px, 8vw, 75px);
    font-weight: 900;
    letter-spacing: 5px;
    margin: 0;
    text-shadow: 0 0 25px #2563EB;
}

.intro-brand h2 {
    position: relative;
    z-index: 3;
    color: #60A5FA !important;
    font-size: clamp(30px, 6vw, 52px);
    letter-spacing: 10px;
    margin: 5px 0;
    text-shadow: 0 0 20px #2563EB;
}

.shield-orbit-svg {
    position: absolute;
    width: 100%;
    height: 100%;
    top: 0;
    left: 0;
    z-index: 4;
    overflow: visible;
    pointer-events: none;
}

.orbit-outline {
    fill: none;
    stroke: rgba(96,165,250,0.35);
    stroke-width: 1.5;
    stroke-dasharray: 7 8;
}

.intro-tagline {
    color: #FFFFFF !important;
    font-size: clamp(10px, 2vw, 16px);
    letter-spacing: 2px;
    text-align: center;
    margin-top: 5px;
    opacity: 0;
    animation: taglineAppear 1s ease 1.8s forwards;
}

#skip-intro {
    position: absolute;
    bottom: 35px;
    right: 30px;
    background: #2563EB;
    color: white;
    border: 1px solid #60A5FA;
    border-radius: 25px;
    padding: 10px 22px;
    cursor: pointer;
    font-size: 14px;
    z-index: 1000001;
}

#skip-intro:hover {
    background: #1D4ED8;
}

@keyframes brandAppear {
    from { opacity: 0; transform: scale(0.65); }
    to { opacity: 1; transform: scale(1); }
}

@keyframes taglineAppear {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes introDisappear {
    to {
        opacity: 0;
        visibility: hidden;
        pointer-events: none;
    }
}

@media (prefers-reduced-motion: reduce) {
    #jobshield-intro {
        animation-duration: 0.1s;
        animation-delay: 0s;
    }
}

/* HEADER */

.section-heading {
    text-align: center;
    margin: 20px 0 25px;
}

.section-heading h2 {
    color: #ffffff;
    font-size: 27px;
}

.section-heading p {
    color: #b8d1eb;
}

/* FORM */

#job-form {
    background: rgba(12, 39, 75, .55) !important;
    border: 1px solid rgba(115,190,255,.25) !important;
    border-radius: 20px !important;
    padding: 25px !important;
    box-shadow: 0 12px 35px rgba(0,0,0,.2);
}

/* FORM FIELD HEADINGS ONLY */
#job-form label,
#job-form label span {
    color: #111827 !important;
}

/* Keep helper text readable without recolouring dropdown choices */
#job-form p {
    color: #eaf5ff !important;
}

#job-form input,
#job-form textarea,
#job-form select {
    background: #102f55 !important;
    color: #ffffff !important;
    border: 1px solid #37658f !important;
    border-radius: 10px !important;
}

#job-form input::placeholder,
#job-form textarea::placeholder {
    color: #a9c5df !important;
}

#job-form input:focus,
#job-form textarea:focus {
    border-color: #4bbaff !important;
    box-shadow: 0 0 0 2px rgba(75,186,255,.15) !important;
}

/* BUTTONS */

.primary-btn button {
    background: linear-gradient(90deg, #0878d1, #20a8ed) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 800 !important;
    min-height: 52px !important;
    box-shadow: 0 5px 18px rgba(0,130,230,.25);
}

.sample-btn button {
    background: #174c78 !important;
    color: #ffffff !important;
    border: 1px solid #4a9bd0 !important;
    border-radius: 10px !important;
}

.clear-btn button {
    background: #243d5b !important;
    color: #ffffff !important;
    border: 1px solid #54718e !important;
    border-radius: 10px !important;
}

.close-btn button {
    background: #243d5b !important;
    color: #ffffff !important;
    border: 1px solid #54718e !important;
}

/* SCANNER — SHIELD STAYS STILL; MAGNIFIER ORBITS AROUND IT */

.scanner-area {
    text-align: center;
    padding: 30px 15px;
    color: #ffffff;
}

.scan-shield {
    width: 100px;
    height: 100px;
    margin: 22px auto 32px;
    border: 2px solid #35aaff;
    border-radius: 25px;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 30px rgba(30,160,255,.25);
    animation: shieldPulse 1.5s ease-in-out infinite;
}

.shield-symbol {
    font-size: 48px;
    position: relative;
    z-index: 2;
}

/* This wrapper moves the magnifying glass around an oval path. */
.magnifier-orbit {
    position: absolute;
    width: 150px;
    height: 122px;
    left: 50%;
    top: 50%;
    margin-left: -75px;
    margin-top: -61px;
    border: 1px dashed rgba(101, 213, 255, 0.28);
    border-radius: 50%;
    animation: magnifierOrbit 2.8s linear infinite;
    z-index: 3;
}

/* Counter-rotation keeps the magnifying glass upright while it orbits. */
.magnifier {
    width: 34px;
    height: 34px;
    border: 4px solid #65d5ff;
    border-radius: 50%;
    position: absolute;
    left: 50%;
    top: -17px;
    margin-left: -17px;
    background: rgba(11, 40, 80, 0.35);
    animation: magnifierCounterOrbit 2.8s linear infinite;
}

.magnifier:after {
    content: "";
    width: 17px;
    height: 4px;
    background: #65d5ff;
    position: absolute;
    right: -12px;
    bottom: -6px;
    transform: rotate(45deg);
    transform-origin: center;
    border-radius: 4px;
}

@keyframes magnifierOrbit {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes magnifierCounterOrbit {
    from { transform: rotate(0deg); }
    to { transform: rotate(-360deg); }
}

@keyframes shieldPulse {
    0%, 100% { box-shadow: 0 0 12px rgba(30,160,255,.2); }
    50% { box-shadow: 0 0 35px rgba(30,160,255,.65); }
}

.scan-progress {
    height: 6px;
    max-width: 420px;
    margin: 20px auto;
    background: #234766;
    border-radius: 10px;
    overflow: hidden;
}

.scan-progress-inner {
    width: 35%;
    height: 100%;
    background: #42c6ff;
    animation: scanProgress 1.3s ease-in-out infinite;
}

@keyframes scanProgress {
    from { transform: translateX(-120%); }
    to { transform: translateX(400%); }
}

/* RESULT DASHBOARD */

.dashboard {
    background: #0b2342;
    border: 1px solid #315b82;
    border-radius: 20px;
    padding: 28px;
    color: #ffffff;
    margin-top: 20px;
}

.dashboard-heading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #31516e;
    padding-bottom: 20px;
    margin-bottom: 24px;
}

.dashboard-heading h1 {
    margin: 7px 0;
    color: #ffffff;
}

.dashboard-heading p {
    color: #b5cce2;
}

.report-icon {
    font-size: 48px;
}

.eyebrow {
    color: #62c5ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.dashboard-columns {
    display: grid;
    grid-template-columns: 1fr 1.4fr;
    gap: 20px;
}

.classification-panel,
.reason-panel {
    border-radius: 16px;
    padding: 24px;
}

.fraud-result {
    background: #dceeff;
    color: #102d4b;
    border: 1px solid #80b8e9;
}

.genuine-result {
    background: #dff6e9;
    color: #12472e;
    border: 1px solid #82d1a4;
}

.classification-panel .eyebrow {
    color: #245d8c;
}

.classification-panel h2 {
    font-size: 25px;
    margin: 12px 0;
}

.classification-panel p {
    line-height: 1.6;
}

.result-icon {
    display: block;
    font-size: 36px;
    margin-bottom: 15px;
}

.score-card {
    margin-top: 25px;
    padding: 16px;
    background: rgba(255,255,255,.65);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.score-card strong {
    font-size: 28px;
}

.score-card small {
    line-height: 1.5;
}

.reason-panel {
    background: #102f52;
    border: 1px solid #315d82;
}

.reason-panel h2 {
    color: #ffffff;
    margin: 10px 0;
}

.reason-panel > p {
    color: #bfd4e8;
    line-height: 1.6;
}

.explanation-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 18px;
}

.explanation-card {
    padding: 15px;
    border-radius: 12px;
    background: #173c60;
    border: 1px solid #3b668b;
    min-width: 0;
}

.explanation-card h3 {
    font-size: 15px;
    color: #ffffff;
}

.explanation-card p {
    color: #c2d7e9;
    font-size: 12px;
    line-height: 1.5;
}

.explanation-card ul {
    list-style: none;
    padding: 0;
    margin: 12px 0 0;
}

.explanation-card li {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 0;
    border-bottom: 1px solid #315575;
    color: #edf7ff;
    font-size: 12px;
    overflow-wrap: anywhere;
}

/* FEATURE EXPLANATIONS: HIGH CONTRAST ON NAVY CARDS */
.explanation-card li span {
    color: #FFFFFF !important;
}

.explanation-card li strong {
    white-space: nowrap;
    color: #7bd4ff;
}

.disclaimer {
    background: #102e4c;
    border: 1px solid #315a7b;
    border-radius: 12px;
    margin-top: 22px;
    padding: 17px;
    color: #c6d9e9;
    line-height: 1.6;
    font-size: 13px;
}

.error-box {
    background: #ffe5e5;
    color: #781c1c;
    border: 1px solid #e7a0a0;
    padding: 20px;
    border-radius: 12px;
}

/* MOBILE */

@media (max-width: 800px) {
    .dashboard-columns,
    .explanation-grid {
        grid-template-columns: 1fr;
    }

    .dashboard {
        padding: 16px;
    }

    .orbit-title {
        font-size: 32px;
    }

    .orbit-container {
        transform: scale(.85);
    }
}

"""


# ---------------- BUILD GRADIO APP ----------------

with gr.Blocks() as demo:

    # ORIGINAL FULL-SCREEN INTRO ANIMATION — HTML UNCHANGED

    gr.HTML("""
    <div id="jobshield-intro">

        <div class="intro-brand">
            <h1>JOBSHIELD</h1>
            <h2>AI</h2>

            <svg class="shield-orbit-svg"
                 viewBox="0 0 600 300"
                 xmlns="http://www.w3.org/2000/svg">

                <ellipse
                    class="orbit-outline"
                    cx="300"
                    cy="150"
                    rx="220"
                    ry="105" />

                <path
                    id="shieldOrbitPath"
                    d="M 300,45
                       A 220,105 0 1,1 299.9,45"
                    fill="none" />

                <text
                    font-size="43"
                    text-anchor="middle"
                    dominant-baseline="middle"
                    filter="drop-shadow(0 0 12px #60A5FA)">

                    <animateMotion
                        dur="4s"
                        repeatCount="indefinite"
                        rotate="0">
                        <mpath href="#shieldOrbitPath"/>
                    </animateMotion>

                    🛡️
                </text>

            </svg>
        </div>

        <div class="intro-tagline">
            AI-POWERED FAKE JOB & INTERNSHIP DETECTION SYSTEM
        </div>

        <button id="skip-intro"
            onclick="
                const intro = document.getElementById('jobshield-intro');
                if (intro) {
                    intro.style.animation = 'none';
                    intro.style.display = 'none';
                }">
            Skip Intro →
        </button>

    </div>
    """)

    gr.HTML("""
    <div class="section-heading">
        <h2>AI-Powered Job & Internship Verification</h2>
        <p>Enter the job posting details to analyse its authenticity.</p>
    </div>
    """)

    # FORM

    with gr.Column(elem_id="job-form"):

        gr.Markdown("### Job Information")

        with gr.Row():
            title = gr.Textbox(
                label="Job Title",
                placeholder="Example: Software Developer"
            )
            location = gr.Textbox(
                label="Job Location",
                placeholder="Example: India"
            )

        company_profile = gr.Textbox(
            label="Company Profile",
            lines=3,
            placeholder="Enter the company background..."
        )

        description = gr.Textbox(
            label="Job Description",
            lines=5,
            placeholder="Enter the complete job description..."
        )

        requirements = gr.Textbox(
            label="Requirements",
            lines=3,
            placeholder="Enter job requirements..."
        )

        benefits = gr.Textbox(
            label="Benefits",
            lines=3,
            placeholder="Enter salary benefits and other facilities..."
        )

        gr.Markdown("### Additional Job Details")

        with gr.Row():
            salary_range = gr.Textbox(
                label="Salary Range",
                placeholder="Example: Not disclosed"
            )
            employment_type = gr.Textbox(
                label="Employment Type",
                placeholder="Example: Full-time"
            )

        with gr.Row():
            required_experience = gr.Textbox(
                label="Required Experience",
                placeholder="Example: Entry level"
            )
            required_education = gr.Textbox(
                label="Required Education",
                placeholder="Example: Bachelor's Degree"
            )

        with gr.Row():
            industry = gr.Textbox(
                label="Industry",
                placeholder="Example: Information Technology"
            )
            function = gr.Textbox(
                label="Function",
                placeholder="Example: Engineering"
            )

        gr.Markdown("### Company & Posting Indicators")

        with gr.Row():
            telecommuting = gr.Dropdown(
                choices=["Yes", "No"],
                value="No",
                label="Remote Work / Telecommuting"
            )

            has_company_logo = gr.Dropdown(
                choices=["Yes", "No"],
                value="Yes",
                label="Company Logo Available?"
            )

            has_questions = gr.Dropdown(
                choices=["Yes", "No"],
                value="Yes",
                label="Screening Questions Available?"
            )

        gr.Markdown("### Ready to verify this job?")

        with gr.Row():
            analyze_btn = gr.Button(
                "🛡️  ANALYZE JOB POSTING",
                elem_classes=["primary-btn"],
                variant="primary"
            )

        with gr.Row():
            sample_btn = gr.Button(
                "✦ Load Sample Job",
                elem_classes=["sample-btn"]
            )

            clear_btn = gr.Button(
                "↻ Clear All",
                elem_classes=["clear-btn"]
            )

    # SCANNER

    scanner = gr.HTML(value="")

    # RESULT PANEL

    with gr.Column(visible=False) as result_panel:

        result_html = gr.HTML(value="")

        close_btn = gr.Button(
            "✕ Close Results",
            elem_classes=["close-btn"]
        )

    # FOOTER

    gr.HTML("""
    <div style="
        text-align:center;
        padding:30px 10px;
        color:#9dbbd7;
        font-size:12px;
    ">
        JOBSHIELD AI · AI-POWERED FAKE JOB DETECTION SYSTEM
        <br>
        Built for safer job and internship discovery.
    </div>
    """)

    # INPUT COMPONENT LIST

    input_components = [
        title,
        company_profile,
        description,
        requirements,
        benefits,
        location,
        salary_range,
        employment_type,
        required_experience,
        required_education,
        industry,
        function,
        telecommuting,
        has_company_logo,
        has_questions
    ]

    # ANALYZE BUTTON

    analyze_btn.click(
        fn=start_scanning,
        inputs=None,
        outputs=scanner
    ).then(
        fn=check_job,
        inputs=input_components,
        outputs=[
            result_html,
            result_panel,
            scanner
        ]
    )

    # SAMPLE JOB BUTTON

    sample_btn.click(
        fn=load_sample_job,
        inputs=None,
        outputs=input_components
    )

    # CLEAR ALL BUTTON

    clear_btn.click(
        fn=clear_all,
        inputs=None,
        outputs=[
            *input_components,
            result_html,
            result_panel,
            scanner
        ]
    )

    # CLOSE RESULT BUTTON

    close_btn.click(
        fn=close_result,
        inputs=None,
        outputs=[
            result_html,
            result_panel,
            scanner
        ]
    )


# ---------------- LAUNCH ----------------
# Gradio 6 moved theme and CSS to launch().
# Do not pass show_api=False: it is not supported here.

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        theme=gr.themes.Base(),
        css=custom_css
    )




