"""
FastAPI Backend — AI Medical Report Analysis Assistant
──────────────────────────────────────────────────────
Endpoints:
  GET  /              → welcome
  GET  /health        → API key status check
  POST /analyze/text  → analyze pasted text
  POST /analyze/pdf   → analyze uploaded PDF
"""

import os
import io
import PyPDF2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from models.schemas import TextAnalysisRequest, AnalysisResponse, HealthCheckResponse
from rag.rag_engine import retrieve_context
from agents.crew_agents import run_medical_crew

load_dotenv()

# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Medical Report Analysis Assistant",
    description="RAG + CrewAI + Groq LLM — No LangChain",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
def root():
    return {
        "message": "🏥 AI Medical Report Analysis Assistant is running!",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthCheckResponse, tags=["Health"])
def health_check():
    """Check which API keys are configured."""
    return HealthCheckResponse(
        status="healthy",
        groq=bool(os.getenv("GROQ_API_KEY", "").strip()),
        cohere=bool(os.getenv("COHERE_API_KEY", "").strip()),
        serper=bool(os.getenv("SERPER_API_KEY", "").strip()),
    )


@app.post("/analyze/text", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_text(request: TextAnalysisRequest):
    """
    Analyze a medical report submitted as plain text.
    Steps: RAG retrieval → CrewAI agents → structured response.
    """
    if len(request.report_text.strip()) < 30:
        raise HTTPException(status_code=400, detail="Report text too short.")

    try:
        # Step 1 — RAG: get relevant chunks from the report
        rag_context = retrieve_context(
            report_text=request.report_text,
            query="diagnosis abnormal lab values risk factors medications treatment",
        )

        # Step 2 — CrewAI: run 3 agents
        result = run_medical_crew(
            report_text=request.report_text,
            rag_context=rag_context,
            patient_name=request.patient_name or "Patient",
        )

        return AnalysisResponse(
            patient_name=request.patient_name or "Patient",
            rag_context_used=rag_context[:500] + "…",   # trim for response size
            **result,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/pdf", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_pdf(
    file: UploadFile = File(..., description="PDF medical report"),
    patient_name: str = Form(default="Patient"),
):
    """
    Upload a PDF medical report for analysis.
    Extracts text from PDF, then runs RAG + CrewAI pipeline.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    try:
        # Step 0 — Extract text from PDF
        content = await file.read()
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))

        report_text = ""
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                report_text += text + "\n"

        if len(report_text.strip()) < 30:
            raise HTTPException(
                status_code=400,
                detail="Could not extract readable text from PDF. Try a text-based PDF."
            )

        # Step 1 — RAG
        rag_context = retrieve_context(
            report_text=report_text,
            query="diagnosis abnormal lab values risk factors medications treatment",
        )

        # Step 2 — CrewAI
        result = run_medical_crew(
            report_text=report_text,
            rag_context=rag_context,
            patient_name=patient_name,
        )

        return AnalysisResponse(
            patient_name=patient_name,
            rag_context_used=rag_context[:500] + "…",
            **result,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF analysis failed: {str(e)}")
