"""
SEMANA 2 (bonus): Crear tu PROPIA métrica con G-Eval

A diferencia de AnswerRelevancy/Faithfulness/Hallucination (que vienen
predefinidas), G-Eval te deja DESCRIBIR el criterio en lenguaje natural
y el LLM-juez lo evalúa.

Cómo correr:
    deepeval test run test_geval.py
"""

import os

import pytest
from openai import OpenAI
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM


# ── El mismo juez Groq gratis que usamos en test_chatbot.py ──────────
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


# ── NUESTRA métrica personalizada ────────────────────────────────────
# Acá está toda la magia: definimos QUÉ evaluar con palabras, no con código.
amabilidad = GEval(
    name="Amabilidad",
    criteria=(
        "Evaluá si la respuesta es amable, empática y cordial con el usuario. "
        "Una buena respuesta saluda o reconoce al usuario, usa un tono cálido "
        "y ofrece ayuda. Penalizá respuestas cortantes, frías o robóticas."
    ),
    # Qué partes del caso mira el juez para evaluar:
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,  # de 0 a 1: arriba de 0.7 lo consideramos "amable"
)


# ── Caso A: respuesta AMABLE (debería PASAR) ─────────────────────────
def test_respuesta_amable():
    test_case = LLMTestCase(
        input="No me anda la app, estoy desesperada",
        actual_output=(
            "¡Lamento mucho que estés teniendo problemas! Tranquila, te ayudo a "
            "resolverlo. ¿Podrías contarme qué mensaje de error te aparece? "
            "Vamos a solucionarlo juntas."
        ),
    )
    assert_test(test_case, [amabilidad])


# ── Caso B: respuesta CORTANTE (la métrica debería reprobarla) ───────
def test_respuesta_cortante():
    test_case = LLMTestCase(
        input="No me anda la app, estoy desesperada",
        actual_output="Reiniciá la app. Si no funciona, reinstalala.",
    )
    with pytest.raises(AssertionError, match="Amabilidad"):
        assert_test(test_case, [amabilidad])
