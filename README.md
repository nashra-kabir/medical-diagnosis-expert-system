# Medical Diagnosis Expert System

## 1. Project Overview

The Medical Diagnosis Expert System is an Artificial Intelligence project designed to assist healthcare professionals in identifying possible medical conditions based on patient symptoms and medical history.

The system will use knowledge representation and logic programming techniques to store medical knowledge and apply logical reasoning rules. Based on the information provided, it will suggest possible conditions and explain the reasoning behind its results.

## 2. Problem Statement

Identifying possible medical conditions requires analyzing different patient symptoms and medical history. This project aims to develop an expert system that represents medical knowledge in an organized way and uses logical reasoning to suggest possible conditions based on patient information.

## 3. Project Objectives

- Develop a medical knowledge base.
- Represent medical conditions and symptoms using knowledge representation techniques.
- Create logical rules for analyzing patient information.
- Develop an inference mechanism to apply the rules.
- Generate possible condition suggestions.
- Explain the reasoning behind the system's results.
- Include appropriate safety warnings and limitations.

## 4. Main Components

1. Patient Information Module
2. Symptom Input Module
3. Medical Knowledge Base
4. Inference Engine
5. Possible Condition Suggestion Module
6. Explanation and Safety Warning Module

## 5. System Architecture

MedLogic AI follows a modular three-tier architecture inside `src/`, decoupling declarative knowledge, deductive reasoning, and the interactive web interface:

```text
Streamlit UI (src/app.py) [Button Trigger + st.session_state]
        │
        ▼
Working Memory (Normalized Patient Symptoms & History)
        │
        ├──────────────────────────────┐
        ▼                              │
Forward-Chaining Inference Engine ◄────┘── Knowledge Base (src/knowledge_base.py)
(src/inference_engine.py)                  • 60 Production Rules (R01–R60)
• Input Normalization                      • Standardized Symptom & History Catalogs
• Weighted Certainty Scoring
• Conflict Resolution & Confidence Tiers
        │
        ▼
Ranked Diagnoses & Explanation Facility
        │
        ├──► Interactive Dashboard Tabs (Diagnosis, Rules Explorer, Diagnosis History)
        └──► Persistent CSV Diagnosis History Log
```

## 6. Planned Technologies

**Python** is the core programming language powering the entire **MedLogic AI** application, supported by lightweight configuration, data, and documentation formats across the repository.

### Core Programming Language & Framework

- **Python:** Powers all application modules, including the 60-rule knowledge base (`src/knowledge_base.py`), the forward-chaining inference engine (`src/inference_engine.py`), the web interface (`src/app.py`), and the archived Colab prototype (`archive/expert_system.py`).
- **Streamlit:** Provides the interactive multi-tab clinical dashboard and session-state management.

### Configuration, Data & Documentation Formats

- **TOML:** Configures the Streamlit UI theme and toolbar mode in `.streamlit/config.toml`.
- **CSV:** Stores persistent patient diagnosis logs for the Diagnosis History tab.
- **LaTeX (with TikZ):** Used to typeset the IEEE double-column project report and vector architecture diagrams.
- **Markdown:** Used for repository documentation (`README.md`) and Pull Request summaries.

GitHub will be used for project version control and team collaboration.

## 7. Expected Outcome

The expected outcome is an educational, rule-based medical expert system that analyzes patient information and suggests possible medical conditions using stored knowledge and logical reasoning.

The system is intended as a decision-support prototype and will not replace professional medical diagnosis.

## 8. Project Status

### Work completed so far

- [x] Modular three-tier architecture implemented under `src/` (`knowledge_base.py`, `inference_engine.py`, `app.py`)
- [x] Initial Colab prototype archived safely in `archive/expert_system.py`
- [x] Knowledge base scaled to 60 multi-system production rules (`R01`–`R60`) with standardized symptom & history catalogs
- [x] Forward-chaining inference engine with input normalization, weighted certainty scoring, and confidence tier labels (`High`, `Moderate`, `Low`)
- [x] Interactive Streamlit dashboard with `st.session_state` button-triggered diagnosis and explanation facility
- [x] Persistent CSV diagnosis history logging and History tab
- [x] Final 8-page IEEE report, presentation slides, and video demo completed

## 9. Running the Application

From the repository root, create or activate the virtual environment, install the dependencies,
and start the Streamlit app:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```
