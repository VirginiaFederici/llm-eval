"""
RADIOGRAFÍA del LLM-como-juez 🩻

Este NO es un test de pytest: es un script normal que corrés con python
para VER, en crudo, qué se le pregunta al juez y qué responde.

Cómo correr:
    python ver_juez.py
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM

# Cargar GROQ_API_KEY desde el .env de la raíz (esto NO es pytest, no hay conftest)
load_dotenv(Path(__file__).parent.parent / ".env")


# ── Juez Groq, pero con ESPÍAS: imprime cada prompt y cada respuesta ──
class GroqJudgeEspia(DeepEvalBaseLLM):
    def __init__(self, model="llama-3.3-70b-versatile"):
        self.model = model
        self.client = OpenAI(
            api_key=os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.llamada = 0

    def get_model_name(self): return self.model
    def load_model(self): return self.client

    def generate(self, prompt: str, **kwargs) -> str:
        self.llamada += 1
        print("\n" + "=" * 70)
        print(f"🟦 LLAMADA #{self.llamada} — ESTO ES LO QUE DEEPEVAL LE PREGUNTA AL JUEZ:")
        print("=" * 70)
        print(prompt)

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        respuesta = resp.choices[0].message.content

        print("\n" + "-" * 70)
        print(f"🟩 LLAMADA #{self.llamada} — ESTO ES LO QUE EL JUEZ RESPONDE:")
        print("-" * 70)
        print(respuesta)
        return respuesta

    async def a_generate(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)


judge = GroqJudgeEspia()

amabilidad = GEval(
    name="Amabilidad",
    criteria="Evaluá si la respuesta es amable, empática y cordial. Penalizá tonos fríos o cortantes.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,
)

# ── NIVEL 1: el dato que vamos a evaluar (usuario → bot) ─────────────
caso = LLMTestCase(
    input="No me anda la app, estoy desesperada",          # lo que pregunta el usuario
    actual_output="Reiniciá la app. Si no funciona, reinstalala.",  # lo que responde el bot
)

print("\n" + "#" * 70)
print("# NIVEL 1 — EL DATO QUE EVALUAMOS")
print("#" * 70)
print(f"Usuario pregunta : {caso.input}")
print(f"Bot responde     : {caso.actual_output}")

# Corremos la métrica (esto dispara las llamadas al juez = NIVEL 2)
amabilidad.measure(caso)

# ── Resultado final ──────────────────────────────────────────────────
print("\n" + "#" * 70)
print("# RESULTADO FINAL")
print("#" * 70)
print(f"Score : {amabilidad.score}   (umbral: {amabilidad.threshold})")
print(f"¿Pasa?: {'SÍ ✅' if amabilidad.score >= amabilidad.threshold else 'NO ❌'}")
print(f"Razón : {amabilidad.reason}")
