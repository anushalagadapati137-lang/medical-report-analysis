"""
Agent Tools
───────────
Pure Python tools — NO LangChain.
• medical_web_search  : Serper API live web search
• groq_llm_call       : Direct Groq API call (helper used inside agents)
"""

import os
import requests
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()


# ── 1. Medical Web Search Tool (Serper) ──────────────────────────────────────
@tool("Medical Web Search")
def medical_web_search(query: str) -> str:
    """
    Search the web for medical information, drug details,
    lab reference ranges, or clinical guidelines.
    Input: a specific medical question or term.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return "Serper API key not configured."

    url = "https://google.serper.dev/search"
    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json"
    }
    payload = {
        "q": f"medical {query} clinical guidelines",
        "num": 4,
        "gl": "us",
        "hl": "en"
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        output_lines = []

        # Answer box (quick fact)
        if "answerBox" in data:
            box = data["answerBox"]
            output_lines.append(f"Quick Answer: {box.get('answer') or box.get('snippet', '')}")

        # Organic results
        for item in data.get("organic", [])[:3]:
            title   = item.get("title", "")
            snippet = item.get("snippet", "")
            link    = item.get("link", "")
            output_lines.append(f"• {title}\n  {snippet}\n  Source: {link}")

        return "\n\n".join(output_lines) if output_lines else "No results found."

    except requests.exceptions.Timeout:
        return "Search timed out. Please try again."
    except Exception as e:
        return f"Search error: {str(e)}"


# ── 2. Lab Value Checker Tool ─────────────────────────────────────────────────
@tool("Lab Value Reference Checker")
def lab_value_checker(lab_name: str) -> str:
    """
    Look up normal reference ranges for a specific lab test or biomarker.
    Input: the lab test name (e.g. 'HbA1c', 'LDL cholesterol', 'creatinine').
    """
    # Common built-in reference ranges (works offline too)
    RANGES = {
        "glucose":          "Fasting: 70–99 mg/dL | Pre-diabetes: 100–125 | Diabetic: ≥126",
        "hba1c":            "Normal: <5.7% | Pre-diabetes: 5.7–6.4% | Diabetes: ≥6.5%",
        "ldl":              "Optimal: <100 mg/dL | Near optimal: 100–129 | High: ≥160",
        "hdl":              "Low (risk): <40 mg/dL (men), <50 (women) | Optimal: >60",
        "triglycerides":    "Normal: <150 mg/dL | Borderline: 150–199 | High: 200–499",
        "cholesterol":      "Desirable: <200 mg/dL | Borderline: 200–239 | High: ≥240",
        "creatinine":       "Men: 0.74–1.35 mg/dL | Women: 0.59–1.04 mg/dL",
        "hemoglobin":       "Men: 13.5–17.5 g/dL | Women: 12.0–15.5 g/dL",
        "wbc":              "Normal: 4,500–11,000 cells/mcL",
        "platelets":        "Normal: 150,000–400,000/mcL",
        "tsh":              "Normal: 0.4–4.0 mIU/L",
        "sodium":           "Normal: 135–145 mEq/L",
        "potassium":        "Normal: 3.5–5.0 mEq/L",
        "blood pressure":   "Normal: <120/80 | Elevated: 120–129/<80 | Stage 1 HTN: 130–139/80–89",
        "bmi":              "Underweight: <18.5 | Normal: 18.5–24.9 | Overweight: 25–29.9 | Obese: ≥30",
    }

    key = lab_name.lower().strip()
    for lab, ref in RANGES.items():
        if lab in key or key in lab:
            return f"Reference range for {lab_name}:\n{ref}"

    # Fallback to live search
    return medical_web_search(f"normal reference range for {lab_name} blood test")
