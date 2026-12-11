from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.model_service import ModelService
from backend.training_service import TrainingService
from backend.upload import UploadError, normalize_debate
from training.train import TrainConfig


DEFAULT_DB = Path(__file__).resolve().parent / "data" / "annotations.db"
DB_PATH = Path(os.environ.get("DPE_DB_PATH", DEFAULT_DB))


class AnnotationInput(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=2000)


class Annotation(AnnotationInput):
    debate_id: str
    username: str
    updated_at: str


class PredictionInput(BaseModel):
    debate_id: str = Field(min_length=1, max_length=100)
    username: str = Field(min_length=1, max_length=200)


class TrainingInput(BaseModel):
    learning_rate: float = Field(default=0.001, ge=0.00001, le=0.05)
    epochs: int = Field(default=60, ge=5, le=200)
    hidden_units: int = Field(default=128, ge=8, le=256)
    hidden_layers: int = Field(default=1, ge=1, le=4)
    activation: str = Field(default="tanh", pattern="^(relu|tanh|gelu)$")
    batch_size: int = Field(default=128, ge=16, le=256)
    dropout: float = Field(default=0.3, ge=0.0, le=0.7)
    weight_decay: float = Field(default=0.01, ge=0.0, le=0.1)


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with closing(connect()) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS annotations (
                debate_id TEXT NOT NULL,
                username TEXT NOT NULL,
                label TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (debate_id, username)
            )
            """
        )
        connection.commit()


app = FastAPI(
    title="Debate Persuasion Explorer API",
    description=(
        "Backend for Debate Persuasion Explorer: Switch/Stay prediction with the HW2 MLP, the HW3 "
        "issue-attention model, and the HW4 Siamese belief encoder side by side; debate upload; "
        "interactive training with a live monitor; and SQLite storage for voter annotations."
    ),
    version="4.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

model_service = ModelService()
training_service = TrainingService(model_service)


@app.on_event("startup")
def startup() -> None:
    initialize_database()


@app.get("/api/health")
def health() -> dict[str, str]:
    initialize_database()
    return {
        "status": "ok",
        "database": str(DB_PATH),
        "model": "ready" if model_service.ready else "missing",
    }


@app.get("/api/model")
def model_info() -> dict:
    return model_service.info()


@app.post("/api/predict")
def predict(payload: PredictionInput) -> dict:
    try:
        return model_service.predict(payload.debate_id, payload.username)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/debates/upload")
def upload_debate(payload: Any = Body(...)) -> dict:
    """Validate an uploaded debate (format: backend/upload.py) and keep it for predictions."""

    try:
        debate, warnings = normalize_debate(payload, model_service.known_categories())
    except UploadError as error:
        raise HTTPException(
            status_code=422, detail={"message": "The file is not a valid debate.", "problems": error.problems}
        ) from error
    model_service.add_upload(debate)
    return {"debate": debate, "warnings": warnings}


@app.get("/api/training/status")
def training_status() -> dict:
    return training_service.status()


@app.post("/api/training/start", status_code=202)
def start_training(payload: TrainingInput) -> dict:
    try:
        return training_service.start(TrainConfig(**payload.model_dump()))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/api/annotations", response_model=list[Annotation])
def list_annotations(debate_id: str = Query(min_length=1, max_length=100)) -> list[dict]:
    with closing(connect()) as connection:
        rows = connection.execute(
            "SELECT debate_id, username, label, note, updated_at FROM annotations WHERE debate_id = ? ORDER BY username",
            (debate_id,),
        ).fetchall()
    return [dict(row) for row in rows]


@app.put("/api/annotations/{debate_id}/{username}", response_model=Annotation)
def upsert_annotation(debate_id: str, username: str, annotation: AnnotationInput) -> dict:
    if len(debate_id) > 100 or len(username) > 200:
        raise HTTPException(status_code=400, detail="Identifier is too long")
    updated_at = datetime.now(UTC).isoformat()
    with closing(connect()) as connection:
        connection.execute(
            """
            INSERT INTO annotations (debate_id, username, label, note, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(debate_id, username) DO UPDATE SET
                label = excluded.label,
                note = excluded.note,
                updated_at = excluded.updated_at
            """,
            (debate_id, username, annotation.label, annotation.note, updated_at),
        )
        connection.commit()
    return {
        "debate_id": debate_id,
        "username": username,
        "label": annotation.label,
        "note": annotation.note,
        "updated_at": updated_at,
    }


@app.delete("/api/annotations/{debate_id}/{username}")
def delete_annotation(debate_id: str, username: str) -> dict[str, bool]:
    with closing(connect()) as connection:
        cursor = connection.execute(
            "DELETE FROM annotations WHERE debate_id = ? AND username = ?",
            (debate_id, username),
        )
        connection.commit()
    return {"deleted": cursor.rowcount > 0}
