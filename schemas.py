from pydantic import BaseModel
from typing import Optional

# ── Request Models ────────────────────────────────────────────────────────────

class TextAnalysisRequest(BaseModel):
    report_text: str
    patient_name: Optional[str] = "Patient"

class HealthCheckResponse(BaseModel):
    status: str
    groq: bool
    cohere: bool
    serper: bool

# ── Response Model ────────────────────────────────────────────────────────────

class AnalysisResponse(BaseModel):
    patient_name: str
    diagnosis_summary: str
    abnormal_values: str
    risk_factors: str
    recommendations: str
    medications_review: str
    rag_context_used: str
    full_report: str
