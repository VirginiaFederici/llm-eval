"""
Correr UNA métrica sobre VARIOS casos 🔁

La idea: en vez de un solo caso, armamos una LISTA y un bucle `for`
que evalúa cada uno. Agregar un caso = agregar una línea a la lista.

Cómo correr:
    python varios_casos.py
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM

load_dotenv(Path(__file__).parent.parent / ".env")


# ── Juez Groq (sin espías, salida limpia) ────────────────────────────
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

amabilidad = GEval(
    name="Amabilidad",
    criteria="Evaluá si la respuesta es amable, empática y cordial. Penalizá tonos fríos o cortantes.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,
)


# ── ACÁ ESTÁ LA CASUÍSTICA: una lista de casos ───────────────────────
# Para agregar un caso nuevo, sumá una línea más a esta lista. ¡Eso es todo!
casos = [
    LLMTestCase(
        input="No me anda la app, estoy desesperada",
        actual_output="Reiniciá la app. Si no funciona, reinstalala.",
    ),
    LLMTestCase(
        input="No me anda la app, estoy desesperada",
        actual_output="¡Uy, lamento eso! Tranquila, lo resolvemos juntas. ¿Qué error te aparece?",
    ),
    LLMTestCase(
        input="¿Cómo cambio mi contraseña?",
        actual_output="Andá a Configuración > Seguridad > Cambiar contraseña. ¡Avisame si necesitás una mano!",
    ),
    LLMTestCase(
        input="Gracias por la ayuda",
        actual_output="Solicitud procesada. Ticket cerrado.",
    ),
]


# ── El bucle: recorre cada caso, lo evalúa y muestra el resultado ─────
for i, caso in enumerate(casos, start=1):
    amabilidad.measure(caso)                      # ← evalúa este caso
    pasa = "✅ PASA" if amabilidad.score >= amabilidad.threshold else "❌ FALLA"

    print("\n" + "=" * 70)
    print(f"CASO {i}")
    print(f"  Usuario : {caso.input}")
    print(f"  Bot     : {caso.actual_output}")
    print(f"  Score   : {amabilidad.score}  →  {pasa}")
    print(f"  Razón   : {amabilidad.reason}")
