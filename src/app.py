"""
app.py
Streamlit Frontend for the Medical Diagnosis Expert System
with Persistent CSV Diagnosis History Logging.
"""

import csv
import os
from datetime import datetime
import streamlit as st
from fpdf import FPDF
from knowledge_base import SYMPTOMS_CATALOG, MEDICAL_HISTORY_CATALOG, DIAGNOSIS_RULES
from inference_engine import WorkingMemory, ForwardChainingEngine

HISTORY_FILE = "diagnosis_history.csv"


def format_label(text: str) -> str:
    return text.replace("_", " ").title()


def save_to_history(wm: WorkingMemory, top_result):
    """Appends a confirmed diagnosis record to a local CSV file."""
    file_exists = os.path.isfile(HISTORY_FILE)
    with open(HISTORY_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Timestamp",
                "Patient ID",
                "Age",
                "Symptoms",
                "Medical History",
                "Top Diagnosis",
                "Confidence (%)",
                "Urgency",
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            wm.patient_name,
            wm.age,
            ", ".join(format_label(s) for s in wm.symptoms),
            ", ".join(format_label(h) for h in wm.medical_history) or "None",
            top_result.disease,
            top_result.confidence,
            top_result.urgency,
        ])


def load_history():
    """Reads saved diagnosis records from the CSV file."""
    if not os.path.isfile(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, mode="r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_diagnosis_pdf(wm, diagnoses):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(pdf.epw, 10, "MedLogic AI - Diagnosis Report", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    pdf.set_font("Helvetica", "", 11)
    pdf.cell(pdf.epw, 8, f"Patient: {wm.patient_name}  |  Age: {wm.age}", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(pdf.epw, 7, f"Symptoms: {', '.join(format_label(s) for s in wm.symptoms)}")
    pdf.multi_cell(pdf.epw, 7, f"Medical History: {', '.join(format_label(h) for h in wm.medical_history) or 'None'}")
    pdf.ln(5)

    for idx, res in enumerate(diagnoses[:5], start=1):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, f"#{idx} {res.disease} ({res.confidence}% - Urgency: {res.urgency})", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(pdf.epw, 6, f"Action: {res.recommendation}")
        pdf.ln(3)

    return bytes(pdf.output())

def main():
    st.set_page_config(
        page_title="MedLogic AI | Clinical Expert System",
        page_icon="🩺",
        layout="wide",
    )
    if "diagnoses" not in st.session_state:
        st.session_state["diagnoses"] = None

    st.title("🩺 MedLogic AI — Clinical Decision Support Expert System")
    st.caption(
        "Knowledge-Based Forward-Chaining Inference Engine for Differential Diagnosis"
    )
    st.warning(
        "**Academic & Clinical Decision Support Notice:** This expert system assists healthcare "
        "professionals with differential diagnosis using rule-based inference. It does not replace "
        "clinical judgment or diagnostic laboratory testing."
    )

    # Sidebar: Patient Intake & Working Memory Input
    with st.sidebar:
        st.header("1. Patient Intake")
        patient_name = st.text_input("Patient ID / Name", value="Patient #1042")
        age = st.number_input("Age", min_value=0, max_value=120, value=45)

        st.header("2. Presenting Symptoms")
        selected_symptoms = st.multiselect(
            f"Select observed symptoms ({len(SYMPTOMS_CATALOG)} available):",
            options=sorted(SYMPTOMS_CATALOG),
            format_func=format_label,
            placeholder="Type to search symptoms (e.g., Fever, Flank Pain)...",
        )

        st.header("3. Medical History")
        selected_history = st.multiselect(
            f"Select relevant medical history ({len(MEDICAL_HISTORY_CATALOG)} available):",
            options=sorted(MEDICAL_HISTORY_CATALOG),
            format_func=format_label,
            placeholder="Type to search risk factors..."
        )

        diagnose_btn = st.button("Diagnose Patient", type="primary", use_container_width=True)

    # Populate Working Memory
    wm = WorkingMemory(patient_name=patient_name, age=age)
    for s in selected_symptoms:
        wm.assert_fact("symptom", s)
    for h in selected_history:
        wm.assert_fact("history", h)
    
    if diagnose_btn and selected_symptoms:
        engine = ForwardChainingEngine()
        st.session_state["diagnoses"] = engine.diagnose(wm)
    
    # Main Workspace Tabs (Added Tab 4: Diagnosis History)
    tab_diag, tab_hist, tab_wm, tab_kb = st.tabs([
        "Differential Diagnosis",
        "Diagnosis History",
        "Working Memory State",
        "Knowledge Base Rules",
    ])

    with tab_diag:
        if not selected_symptoms:
            st.session_state["diagnoses"] = None
            st.info("Select patient symptoms and medical history from the left panel to begin inference.")
        elif st.session_state["diagnoses"] is None:
            st.info("Click **Diagnose Patient** (or **Run Inference Engine**) in the left sidebar to generate the diagnosis.")
        else:
            engine = ForwardChainingEngine()
            diagnoses = st.session_state["diagnoses"]

            if not diagnoses:
                st.error(
                    "No production rules met the minimum firing threshold (50% primary symptom match). "
                    "Gather additional clinical symptoms or broaden examination."
                )
            else:
                col_title, col_save = st.columns([3, 1])
                col_title.subheader(f"Differential Diagnosis Results for {wm.patient_name} (Age: {wm.age})")

                # Button to save top diagnosis to CSV history
                if col_save.button("💾 Save Diagnosis to History", use_container_width=True):
                    save_to_history(wm, diagnoses[0])
                    st.success(f"Saved {wm.patient_name}'s diagnosis ({diagnoses[0].disease}) to history!")

                for idx, res in enumerate(diagnoses, start=1):
                    urgency_color = {
                        "CRITICAL": "🔴",
                        "High": "🟠",
                        "Moderate-High": "🟡",
                        "Moderate": "🟡",
                        "Low-Moderate": "🟢",
                        "Low": "🟢",
                    }.get(res.urgency, "⚪")

                    with st.container(border=True):
                        col1, col2, col3 = st.columns([3, 1, 1])
                        col1.markdown(f"### #{idx} {res.disease}")
                        col1.caption(f"Category: {res.category} | Rule ID: {res.rule_id}")
                        col2.metric("Confidence (CF)", f"{res.confidence}%")
                        col3.markdown(f"**Urgency**\n\n{urgency_color} {res.urgency}")

                        st.markdown(f"**Recommended Clinical Action:** {res.recommendation}")

                        with st.expander("View Explanation Facility (Inference Trace)"):
                            st.markdown(res.reasoning_trace)
                pdf_bytes = generate_diagnosis_pdf(wm, diagnoses)
                st.download_button(
                    label="📄 Download Diagnosis Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"{wm.patient_name.replace(' ', '_')}_diagnosis.pdf",
                    mime="application/pdf",
                )

    with tab_hist:
        st.subheader("Saved Patient Diagnosis Log")
        records = load_history()

        if not records:
            st.info("No diagnoses saved yet. Run a diagnosis and click 'Save Diagnosis to History'.")
        else:
            st.dataframe(records, use_container_width=True)

            col_dl, col_clr = st.columns([1, 1])
            with open(HISTORY_FILE, "rb") as f:
                col_dl.download_button(
                    label="⬇️ Download History as CSV",
                    data=f,
                    file_name="patient_diagnosis_history.csv",
                    mime="text/csv",
                )

            if col_clr.button("🗑️ Clear History Log"):
                os.remove(HISTORY_FILE)
                st.rerun()

    with tab_wm:
        st.subheader("Current Working Memory Facts")
        st.write("Facts currently asserted into the inference engine:")
        st.json(
            {
                "patient_id": wm.patient_name,
                "age": wm.age,
                "asserted_symptoms": list(wm.symptoms),
                "asserted_medical_history": list(wm.medical_history),
            }
        )

    with tab_kb:
        st.subheader("Encoded Production Rules (Knowledge Base)")
        categories = ["All Categories"] + sorted({r["category"] for r in DIAGNOSIS_RULES})
        selected_cat = st.selectbox("Filter rules by medical specialty:", categories)
        
        filtered_rules = (
          DIAGNOSIS_RULES
          if selected_cat == "All Categories"
          else [r for r in DIAGNOSIS_RULES if r["category"] == selected_cat]
        )
        
        st.write(f"Showing **{len(filtered_rules)}** of **{len(DIAGNOSIS_RULES)}** total rules:")
        for r in filtered_rules:
            with st.expander(f"[{r['rule_id']}] IF symptoms match -> THEN {r['disease']}"):
                st.json(r)


if __name__ == "__main__":
    main()