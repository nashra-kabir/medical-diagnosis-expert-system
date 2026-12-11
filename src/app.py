"""
app.py
Streamlit Frontend for the Medical Diagnosis Expert System.
"""

import streamlit as st
from knowledge_base import SYMPTOMS_CATALOG, MEDICAL_HISTORY_CATALOG, DIAGNOSIS_RULES
from inference_engine import WorkingMemory, ForwardChainingEngine


def format_label(text: str) -> str:
    return text.replace("_", " ").title()


def main():
    st.set_page_config(
        page_title="MedLogic AI | Clinical Expert System",
        page_icon="🩺",
        layout="wide",
    )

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
            "Select observed symptoms:",
            options=SYMPTOMS_CATALOG,
            format_func=format_label,
        )

        st.header("3. Medical History")
        selected_history = st.multiselect(
            "Select relevant medical history:",
            options=MEDICAL_HISTORY_CATALOG,
            format_func=format_label,
        )

        diagnose_btn = st.button("Run Inference Engine", type="primary", use_container_width=True)

    # Populate Working Memory
    wm = WorkingMemory(patient_name=patient_name, age=age)
    for s in selected_symptoms:
        wm.assert_fact("symptom", s)
    for h in selected_history:
        wm.assert_fact("history", h)

    # Main Workspace Tabs
    tab_diag, tab_wm, tab_kb = st.tabs(
        ["Differential Diagnosis", "Working Memory State", "Knowledge Base Rules"]
    )

    with tab_diag:
        if not selected_symptoms:
            st.info("Select patient symptoms and medical history from the left panel to begin inference.")
        elif diagnose_btn or selected_symptoms:
            engine = ForwardChainingEngine()
            diagnoses = engine.diagnose(wm)

            if not diagnoses:
                st.error(
                    "No production rules met the minimum firing threshold (50% primary symptom match). "
                    "Gather additional clinical symptoms or broaden examination."
                )
            else:
                st.subheader(f"Differential Diagnosis Results for {wm.patient_name} (Age: {wm.age})")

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
        st.write(f"Total Rules Loaded: **{len(DIAGNOSIS_RULES)}**")
        for r in DIAGNOSIS_RULES:
            with st.expander(f"[{r['rule_id']}] IF symptoms match -> THEN {r['disease']}"):
                st.json(r)


if __name__ == "__main__":
    main()