"""
Kestrel Home Service-Request Routing API (FastAPI).
Runs 100% locally with zero paid API keys.
"""
from pathlib import Path
from typing import Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from routing_utils import (
    CLARIFYING_PROMPT,
    CONFIDENCE_THRESHOLD,
    CURRENT_TEAMS,
    explain_prediction,
    prepare_features_df,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_bundle.joblib"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Kestrel Home Service-Request Router",
    description="Routes incoming D2C & service-partner requests to the 7 Kestrel teams with plain-English reasons.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact model_bundle.joblib not found. Run 'python train_and_predict.py' first.",
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


VALID_CHANNELS = ("whatsapp", "chat", "ivr", "email")
VALID_PRODUCTS = (
    "Water Purifier",
    "Air Fryer",
    "Mixer Grinder",
    "Induction Cooktop",
    "Room Heater",
    "Ceiling Fan",
    "Robot Vacuum",
)
VALID_WARRANTIES = ("in_warranty", "out_of_warranty", "shield")


class RouteRequest(BaseModel):
    request_id: Optional[str] = Field(default="SR-NEW", examples=["SR510822"])
    channel: Literal["whatsapp", "chat", "ivr", "email"] = Field(..., examples=["whatsapp"])
    product_family: Literal[
        "Water Purifier",
        "Air Fryer",
        "Mixer Grinder",
        "Induction Cooktop",
        "Room Heater",
        "Ceiling Fan",
        "Robot Vacuum",
    ] = Field(..., examples=["Water Purifier"])
    warranty_status: Literal["in_warranty", "out_of_warranty", "shield"] = Field(
        ..., examples=["in_warranty"]
    )
    request_text: str = Field(
        ...,
        min_length=1,
        examples=["water purifier not dispensing water, already paid installation fee via upi"],
    )
    clarification_reply: Optional[str] = Field(
        default=None,
        examples=["need technician to repair leaking pipe"],
    )

    @field_validator("channel", "warranty_status", mode="before")
    @classmethod
    def _normalize_lower(cls, v):
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("product_family", mode="before")
    @classmethod
    def _normalize_product(cls, v):
        if isinstance(v, str):
            cleaned = v.strip().lower()
            for p in VALID_PRODUCTS:
                if p.lower() == cleaned:
                    return p
        return v

    @field_validator("request_text")
    @classmethod
    def _non_empty_text(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("request_text cannot be empty or whitespace-only")
        return cleaned


class TeamScore(BaseModel):
    team: str
    probability: float


class RouteResponse(BaseModel):
    request_id: str
    team: str
    confidence: float
    needs_clarification: bool
    clarifying_question: Optional[str] = None
    reasons: List[str]
    top_alternatives: List[TeamScore]


@app.get("/")
def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return {"message": "Kestrel Router API is running. Visit /docs for OpenAPI."}
    return FileResponse(str(index_file))


@app.get("/health")
def health():
    try:
        bundle = get_bundle()
        model_loaded = all(k in bundle for k in ("feats", "lr", "svc"))
        return {
            "status": "ok" if model_loaded else "degraded",
            "model_loaded": model_loaded,
            "paid_api_required": False,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
        }
    except Exception as exc:
        return {
            "status": "degraded",
            "model_loaded": False,
            "paid_api_required": False,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "detail": str(getattr(exc, "detail", exc)),
        }


@app.get("/teams")
def list_teams():
    return {"teams": CURRENT_TEAMS}


@app.post("/route", response_model=RouteResponse)
def route_request(payload: RouteRequest):
    bundle = get_bundle()
    feats = bundle["feats"]
    lr = bundle["lr"]
    svc = bundle["svc"]
    threshold = float(bundle.get("confidence_threshold", CONFIDENCE_THRESHOLD))

    combined_text = payload.request_text.strip()
    if payload.clarification_reply and payload.clarification_reply.strip():
        combined_text = f"{combined_text} {payload.clarification_reply.strip()}"

    row = pd.DataFrame(
        [
            {
                "request_id": payload.request_id or "SR-NEW",
                "channel": payload.channel.strip().lower(),
                "product_family": payload.product_family.strip(),
                "warranty_status": payload.warranty_status.strip().lower(),
                "request_text": combined_text,
            }
        ]
    )
    row_prep = prepare_features_df(row)
    X = feats.transform(row_prep)
    probs = (0.5 * lr.predict_proba(X) + 0.5 * svc.predict_proba(X))[0]
    classes = lr.classes_

    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    pred_team = str(classes[best_idx])
    confidence = float(probs[best_idx])
    needs_clarification = confidence < threshold

    reasons = explain_prediction(row_prep, feats, lr, pred_team, confidence)
    top_alternatives = [
        TeamScore(team=str(classes[i]), probability=round(float(probs[i]), 4))
        for i in order[:3]
    ]

    return RouteResponse(
        request_id=payload.request_id or "SR-NEW",
        team=pred_team,
        confidence=round(confidence, 4),
        needs_clarification=needs_clarification,
        clarifying_question=CLARIFYING_PROMPT if needs_clarification else None,
        reasons=reasons,
        top_alternatives=top_alternatives,
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

