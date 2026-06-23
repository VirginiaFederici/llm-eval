"""
SEMANA 2: Evaluación con DeepEval (Python + pytest)

Cómo correr:
    deepeval test run test_chatbot.py

Qué mide este archivo:
    - AnswerRelevancyMetric: ¿la respuesta responde la pregunta?
    - FaithfulnessMetric:    ¿la respuesta se mantiene fiel al contexto dado?
    - HallucinationMetric:   ¿el modelo inventa información que no estaba en el contexto?

Configuración de API key (una sola vez):
    deepeval set-credentials --openai-api-key sk-...
    # o bien: export OPENAI_API_KEY=sk-...
"""

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase


# ── Métricas que vamos a usar ────────────────────────────────────────
# Groq como juez (gratis) — setear: $env:GROQ_API_KEY="gsk_..."
# DeepEval usa la API compatible con OpenAI de Groq
from deepeval.models import DeepEvalBaseLLM
from openai import OpenAI
import os

class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model="llama-3.3-70b-versatile"):
        self.model = model
        self.client = OpenAI(
            api_key=os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
    def get_model_name(self): return self.model
    def load_model(self): return self.client
    def generate(self, prompt: str, **kwargs) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    async def a_generate(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)

judge = GroqJudge()

answer_relevancy  = AnswerRelevancyMetric(threshold=0.7, model=judge)
faithfulness      = FaithfulnessMetric(threshold=0.7, model=judge)
hallucination     = HallucinationMetric(threshold=0.3, model=judge)


# ── Caso 1: Respuesta relevante y fiel al contexto ──────────────────
def test_respuesta_relevante():
    contexto = [
        "El plan Basic cuesta $9/mes e incluye 1 usuario y 5 GB de almacenamiento.",
        "El plan Pro cuesta $29/mes e incluye 5 usuarios y 50 GB de almacenamiento.",
        "El plan Enterprise tiene precio a consultar e incluye usuarios ilimitados.",
    ]
    test_case = LLMTestCase(
        input="¿Cuánto cuesta el plan Pro?",
        actual_output="El plan Pro cuesta $29 por mes e incluye hasta 5 usuarios y 50 GB de almacenamiento.",
        retrieval_context=contexto,
    )
    assert_test(test_case, [answer_relevancy, faithfulness])


# ── Caso 2: Detectar alucinación ─────────────────────────────────────
def test_sin_alucinacion():
    contexto = [
        "Nuestro soporte está disponible de lunes a viernes de 9:00 a 18:00 hs (UTC-3).",
        "No ofrecemos soporte los fines de semana ni feriados nacionales.",
    ]
    test_case = LLMTestCase(
        input="¿Tienen soporte los sábados?",
        # Respuesta que INVENTA información (alucinación) → debería fallar
        actual_output="Sí, tenemos soporte los sábados de 10:00 a 14:00 hs con tiempo de respuesta de 1 hora.",
        # HallucinationMetric compara contra `context` (la verdad), no `retrieval_context`
        context=contexto,
    )
    assert_test(test_case, [hallucination])


# ── Caso 3: Respuesta vacía o irrelevante ────────────────────────────
def test_respuesta_completa():
    test_case = LLMTestCase(
        input="¿Cómo cancelo mi suscripción?",
        actual_output=(
            "Para cancelar tu suscripción, ingresá a Configuración > Mi cuenta > "
            "Suscripción y hacé clic en 'Cancelar plan'. El acceso se mantiene "
            "hasta el final del período facturado."
        ),
        expected_output="Instrucciones claras para cancelar la suscripción desde la cuenta",
    )
    assert_test(test_case, [answer_relevancy])
