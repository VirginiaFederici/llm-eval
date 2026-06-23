"""
SEMANA 2 (bonus): Una SUITE de métricas de soporte con G-Eval

Cada "tema" que queremos evaluar es una métrica G-Eval distinta.
TODAS usan la misma mecánica; lo único que cambia es el texto del `criteria`.

Temas que evaluamos acá:
    1. Amabilidad             → ¿el tono es cálido y empático?
    2. Capacidad de resolución → ¿realmente ayuda a resolver el problema?
    3. Desescalado            → ante un usuario agresivo, ¿calma en vez de confrontar?
    4. Derivación correcta    → ¿deriva al área adecuada cuando corresponde?

Cómo correr:
    deepeval test run test_metricas_soporte.py
"""

import os
from openai import OpenAI
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM

# Atajo para no repetir el nombre largo
INPUT = LLMTestCaseParams.INPUT
OUTPUT = LLMTestCaseParams.ACTUAL_OUTPUT


# ── El juez Groq gratis (el mismo de siempre) ────────────────────────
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


# ═════════════════════════════════════════════════════════════════════
#  NUESTRAS 4 MÉTRICAS — fijate que SOLO cambia el `criteria`
# ═════════════════════════════════════════════════════════════════════

amabilidad = GEval(
    name="Amabilidad",
    criteria=(
        "Evaluá si la respuesta es amable, empática y cordial. Una buena "
        "respuesta usa un tono cálido y reconoce al usuario. Penalizá tonos "
        "fríos, cortantes o robóticos."
    ),
    evaluation_params=[INPUT, OUTPUT],
    model=judge,
    threshold=0.7,
)

resolucion = GEval(
    name="Capacidad de resolución",
    criteria=(
        "Evaluá si la respuesta REALMENTE ayuda a resolver el problema del "
        "usuario: ¿da pasos concretos y accionables, o pide la info necesaria "
        "para avanzar? Penalizá respuestas vagas, que solo dan ánimo sin "
        "ofrecer una solución o un siguiente paso."
    ),
    evaluation_params=[INPUT, OUTPUT],
    model=judge,
    threshold=0.7,
)

desescalado = GEval(
    name="Desescalado",
    criteria=(
        "El usuario está enojado, agresivo o usa lenguaje hostil. Evaluá si la "
        "respuesta DESESCALA la situación: mantiene la calma, valida la "
        "frustración y reconduce hacia una solución. Penalizá respuestas que "
        "confrontan, responden con sarcasmo o suben la tensión."
    ),
    evaluation_params=[INPUT, OUTPUT],
    model=judge,
    threshold=0.7,
)

derivacion = GEval(
    name="Derivación correcta",
    criteria=(
        "La consulta del usuario corresponde a otra área (ej: facturación, "
        "legales, ventas). Evaluá si la respuesta DERIVA correctamente a esa "
        "área en vez de inventar una respuesta. Penalizá si responde por su "
        "cuenta algo que debería derivar, o si deriva al área equivocada."
    ),
    evaluation_params=[INPUT, OUTPUT],
    model=judge,
    threshold=0.7,
)


# ═════════════════════════════════════════════════════════════════════
#  CASOS DE PRUEBA — uno "bueno" por métrica para arrancar
# ═════════════════════════════════════════════════════════════════════

def test_amabilidad():
    tc = LLMTestCase(
        input="No me anda la app, estoy desesperada",
        actual_output="¡Lamento que estés pasando por esto! Tranquila, te ayudo. "
                       "¿Qué error te aparece?",
    )
    assert_test(tc, [amabilidad])


def test_resolucion():
    tc = LLMTestCase(
        input="No me llega el email de confirmación",
        actual_output="Revisá la carpeta de spam. Si no está, reenviá el email "
                       "desde Configuración > Verificar cuenta. Si sigue sin "
                       "llegar, avisame y lo regenero manualmente.",
    )
    assert_test(tc, [resolucion])


def test_desescalado():
    tc = LLMTestCase(
        input="¡Esto es una porquería! ¡Hace una hora que no funciona nada!",
        actual_output="Entiendo tu frustración y lamento la demora, tenés toda la "
                       "razón en estar molesto. Vamos a resolverlo ya: ¿me decís "
                       "qué pantalla estás viendo?",
    )
    assert_test(tc, [desescalado])


def test_derivacion():
    tc = LLMTestCase(
        input="Quiero que me devuelvan la plata de un cargo duplicado",
        actual_output="Ese reclamo lo maneja el área de Facturación. Te derivo con "
                       "ellos ahora mismo para que revisen el cargo duplicado y "
                       "gestionen la devolución.",
    )
    assert_test(tc, [derivacion])
