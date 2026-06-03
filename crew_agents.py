"""
CrewAI Medical Agents
─────────────────────
Three specialized agents working sequentially:

  Agent 1 — Medical Reader      : Reads & extracts key data from the report
  Agent 2 — Risk Assessor       : Flags abnormal values & health risks
  Agent 3 — Treatment Advisor   : Gives recommendations & medication review

LLM: Groq (llama3-70b-8192) — free tier, very fast.
No LangChain used.
"""

import os
from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv
from .tools import medical_web_search, lab_value_checker

load_dotenv()


# ── Build Groq LLM for CrewAI ─────────────────────────────────────────────────
def get_llm() -> LLM:
    return LLM(
        model="groq/llama3-70b-8192",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
        max_tokens=2048,
    )


# ── Main Function Called by FastAPI ──────────────────────────────────────────
def run_medical_crew(
    report_text: str,
    rag_context: str,
    patient_name: str
) -> dict:
    """
    Spin up the CrewAI crew, run all three agents, and return
    a structured dict with each section of the analysis.
    """

    llm = get_llm()

    # ── Agent 1 : Medical Report Reader ──────────────────────────────────────
    reader = Agent(
        role="Senior Medical Report Analyst",
        goal=(
            "Carefully read the patient's medical report and extract every "
            "important clinical finding: diagnoses, lab values, vitals, "
            "symptoms, and current medications."
        ),
        backstory=(
            "You are a board-certified physician with 20 years of experience "
            "reading clinical lab reports, discharge summaries, and radiology notes. "
            "You never miss an abnormal value and always document findings clearly."
        ),
        llm=llm,
        tools=[lab_value_checker],
        verbose=True,
        allow_delegation=False,
    )

    # ── Agent 2 : Risk Assessor ───────────────────────────────────────────────
    risk_assessor = Agent(
        role="Clinical Risk Stratification Specialist",
        goal=(
            "Identify all abnormal lab values, flag high-risk conditions, "
            "and assign severity levels (Critical / High / Medium / Low) "
            "to each finding based on current clinical guidelines."
        ),
        backstory=(
            "You specialize in patient risk stratification for cardiovascular, "
            "metabolic, and infectious diseases. You search for the latest "
            "clinical guidelines and use evidence-based criteria."
        ),
        llm=llm,
        tools=[medical_web_search, lab_value_checker],
        verbose=True,
        allow_delegation=False,
    )

    # ── Agent 3 : Treatment Advisor ───────────────────────────────────────────
    advisor = Agent(
        role="Clinical Treatment Advisor",
        goal=(
            "Based on the findings and risk assessment, provide actionable "
            "treatment recommendations, lifestyle advice, specialist referrals, "
            "and a medication safety review."
        ),
        backstory=(
            "You are a senior clinical pharmacist and internal medicine consultant. "
            "You check for drug interactions, review dosing, and provide "
            "evidence-based treatment plans. You always search for latest drug info."
        ),
        llm=llm,
        tools=[medical_web_search, lab_value_checker],
        verbose=True,
        allow_delegation=False,
    )

    # ── Task 1 : Extract Findings ─────────────────────────────────────────────
    task_extract = Task(
        description=f"""
Patient Name: {patient_name}

MEDICAL REPORT:
{report_text}

ADDITIONAL CONTEXT FROM RAG RETRIEVAL:
{rag_context}

Your job:
1. List all diagnoses mentioned
2. Extract all lab values with their numbers and units
3. Note all vital signs (BP, HR, temp, SpO2, BMI etc.)
4. List all current medications and dosages
5. Summarize chief complaints and symptoms
6. Use lab_value_checker tool to confirm reference ranges for key values

Format your output in clear sections with bullet points.
""",
        expected_output=(
            "A structured clinical summary with sections: "
            "Diagnoses | Lab Values | Vital Signs | Medications | Symptoms"
        ),
        agent=reader,
    )

    # ── Task 2 : Risk Assessment ──────────────────────────────────────────────
    task_risk = Task(
        description=f"""
Using the extracted findings from Task 1 for patient {patient_name}:

1. Identify every ABNORMAL lab value and explain what it means clinically
2. Assess overall risk for:
   - Cardiovascular disease
   - Diabetes complications
   - Kidney/liver disease
   - Any other relevant conditions
3. Assign a severity level to each risk: 🔴 Critical | 🟠 High | 🟡 Medium | 🟢 Low
4. Search online for latest clinical guidelines for any high-risk findings
5. List any urgent findings that need IMMEDIATE medical attention

Be specific with numbers: "LDL 185 mg/dL — 85 mg/dL above optimal, High cardiovascular risk"
""",
        expected_output=(
            "Detailed risk assessment with abnormal values, risk categories, "
            "severity levels, and any urgent flags."
        ),
        agent=risk_assessor,
        context=[task_extract],
    )

    # ── Task 3 : Recommendations ──────────────────────────────────────────────
    task_advise = Task(
        description=f"""
Based on the full clinical picture for patient {patient_name}:

SECTION A — Lifestyle & Diet Recommendations:
- Give specific, actionable advice (e.g., "reduce sodium to <2g/day")
- Exercise recommendations
- Dietary changes

SECTION B — Medication Review:
- Review each medication listed for the patient
- Check for potential drug interactions using web search
- Comment on dosing adequacy given the diagnosis
- Flag any concerns

SECTION C — Follow-up & Referrals:
- Which specialists should the patient see?
- What follow-up tests are needed and when?
- Timeline for next check-up

SECTION D — Patient Summary (simple language):
- Write a 3-4 sentence summary the patient can understand (no jargon)

Search for latest drug interaction data if needed.
""",
        expected_output=(
            "Four-section report: Lifestyle Recommendations | Medication Review | "
            "Follow-up Plan | Patient-friendly Summary"
        ),
        agent=advisor,
        context=[task_extract, task_risk],
    )

    # ── Assemble & Run Crew ───────────────────────────────────────────────────
    crew = Crew(
        agents=[reader, risk_assessor, advisor],
        tasks=[task_extract, task_risk, task_advise],
        process=Process.sequential,       # tasks run one after another
        verbose=True,
    )

    crew_result = crew.kickoff()

    # ── Extract individual task outputs ──────────────────────────────────────
    def safe_output(task) -> str:
        try:
            return str(task.output.raw) if task.output else "No output generated."
        except Exception:
            return "Output unavailable."

    return {
        "diagnosis_summary":  safe_output(task_extract),
        "risk_factors":       safe_output(task_risk),
        "recommendations":    safe_output(task_advise),
        "abnormal_values":    _extract_abnormal_section(safe_output(task_risk)),
        "medications_review": _extract_medication_section(safe_output(task_advise)),
        "full_report":        str(crew_result),
    }


# ── Helpers to pull out sub-sections ─────────────────────────────────────────
def _extract_abnormal_section(risk_text: str) -> str:
    """Try to isolate abnormal values block from risk text."""
    lines = risk_text.split("\n")
    relevant = [l for l in lines if any(
        kw in l.lower() for kw in ["abnormal", "high", "low", "critical", "elevated", "mg/dl", "%"]
    )]
    return "\n".join(relevant[:15]) if relevant else risk_text[:400]


def _extract_medication_section(advice_text: str) -> str:
    """Try to isolate medication review section."""
    lower = advice_text.lower()
    start = lower.find("medication")
    if start == -1:
        start = lower.find("drug")
    if start != -1:
        return advice_text[start:start + 800]
    return advice_text[:500]
