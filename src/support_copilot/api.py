import logging
import os
from types import SimpleNamespace

import joblib
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import load_config
from .intentrouting import route
from .logging_setup import setup_logging
from .db import save_prediction
from .metrics import INPUTS, LATENCY, PREDICTIONS

config = load_config()
setup_logging(config["log_level"])
logger = logging.getLogger(__name__)
alias = os.environ.get("SUPPORT_MODEL_ALIAS")
if alias:
    from .registry import load_service

    service = load_service(config, alias)
    MODEL_VERSION = service["version"]
else:
    service_path = config["model_path"].with_suffix(".service.joblib")
    service = joblib.load(service_path)
    MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")
logger.info("Loaded model version %s, alias %s", MODEL_VERSION, alias)

app = FastAPI(title="Task 15 Support Copilot")


class ChatMessage(BaseModel):
    question: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return {"version": MODEL_VERSION, "alias": alias, "run_id": service.get("run_id"),
            "handover_cutoff": service["threshold"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/predict")
def predict(message: ChatMessage):
    with LATENCY.time():
        question_words = len(message.question.split())
        intents, confidences = route(service["router"], [message.question])
        intent = str(intents[0])
        confidence = float(confidences[0])

        conversation = SimpleNamespace(question=message.question, customer_id=None)
        reply = service["copilot"].reply(
            conversation, intent, confidence, threshold=service["threshold"]
        )
        logger.info(
            "prediction model_version=%s intent=%s confidence=%.3f action=%s reason=%s question_words=%d",
            MODEL_VERSION, intent, confidence, reply["action"], reply["reason"], question_words,
        )
        save_prediction(
            MODEL_VERSION, question_words, intent, confidence,
            reply["action"], reply["reason"],
        )

    PREDICTIONS.inc()
    INPUTS.observe(question_words)
    return {
        "model_version": MODEL_VERSION,
        "intent": intent,
        "confidence": confidence,
        "action": reply["action"],
        "reason": reply["reason"],
        "answer": reply.get("text"),
    }