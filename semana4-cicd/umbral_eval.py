"""
SEMANA 4: Script de quality gate con umbrales configurables

Cómo usar:
    python umbral_eval.py

Este script corre DeepEval y verifica que todas las métricas
estén por encima de los umbrales definidos. Si alguna falla,
sale con código de error 1 (útil para CI/CD).
"""

import sys
import json
from pathlib import Path
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

# ── Umbrales del quality gate ─────────────────────────────────────────
THRESHOLDS = {
    "answer_relevancy": 0.75,
    "faithfulness": 0.75,
}

# ── Dataset de prueba ─────────────────────────────────────────────────
golden_path = Path(__file__).parent.parent / "datasets" / "golden_set.json"
with open(golden_path, encoding="utf-8") as f:
    golden = json.load(f)

# Tomamos los primeros 5 casos para una corrida rápida en CI
test_cases = [
    LLMTestCase(
        input=item["input"],
        actual_output=item["respuesta_esperada"],  # en prod, acá va la respuesta real del modelo
        expected_output=item["respuesta_esperada"],
        retrieval_context=[item["contexto"]],
    )
    for item in golden[:5]
]

# ── Correr métricas ───────────────────────────────────────────────────
metrics = [
    AnswerRelevancyMetric(threshold=THRESHOLDS["answer_relevancy"], model="gpt-4o-mini"),
    FaithfulnessMetric(threshold=THRESHOLDS["faithfulness"], model="gpt-4o-mini"),
]

print("Corriendo quality gate...")
results = evaluate(test_cases, metrics)

# ── Verificar umbrales ────────────────────────────────────────────────
failed = []
for test_result in results.test_results:
    for metric_data in test_result.metrics_data:
        if not metric_data.success:
            failed.append({
                "caso": test_result.input,
                "metrica": metric_data.name,
                "score": metric_data.score,
                "umbral": metric_data.threshold,
            })

if failed:
    print("\n❌ QUALITY GATE FALLIDO — métricas por debajo del umbral:")
    for f in failed:
        print(f"  • [{f['metrica']}] score={f['score']:.2f} < umbral={f['umbral']:.2f}")
        print(f"    Caso: {f['caso'][:80]}...")
    sys.exit(1)
else:
    print("\n✅ QUALITY GATE APROBADO — todas las métricas dentro del umbral.")
    sys.exit(0)
