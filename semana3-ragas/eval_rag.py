"""
SEMANA 3: Evaluación de un pipeline RAG con RAGAS

Instalación:
    pip install ragas langchain-openai

Cómo correr:
    python eval_rag.py

Métricas que mide RAGAS:
    - context_precision:    ¿El contexto recuperado es relevante para la pregunta?
    - context_recall:       ¿El contexto recuperado contiene toda la info necesaria?
    - faithfulness:         ¿La respuesta se basa solo en el contexto, sin inventar?
    - answer_relevancy:     ¿La respuesta realmente responde la pregunta?

Puntuación: de 0 a 1. Apuntá a > 0.7 en todas las métricas.
"""

import os
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)


# ── Dataset de evaluación ─────────────────────────────────────────────
# Estructura:
#   question:          la pregunta del usuario
#   answer:            la respuesta generada por tu RAG
#   contexts:          los fragmentos que el retriever recuperó
#   ground_truth:      la respuesta correcta esperada (para context_recall)

data = {
    "question": [
        "¿Qué incluye el plan Pro?",
        "¿Tienen soporte en español?",
        "¿Cuánto tiempo tarda en procesarse un reembolso?",
        "¿Puedo exportar mis datos?",
    ],
    "answer": [
        "El plan Pro incluye 5 usuarios, 50 GB de almacenamiento y soporte prioritario.",
        "Sí, ofrecemos soporte en español, inglés y portugués.",
        "Los reembolsos se procesan en un plazo de 5 a 10 días hábiles.",
        "Sí, podés exportar todos tus datos en formato CSV o JSON desde Configuración > Exportar.",
    ],
    "contexts": [
        [
            "El plan Pro cuesta $29/mes e incluye 5 usuarios, 50 GB de almacenamiento y soporte prioritario por email.",
            "El plan Basic cuesta $9/mes e incluye 1 usuario y 5 GB.",
        ],
        [
            "Nuestro equipo de soporte habla español, inglés y portugués.",
            "El soporte está disponible de lunes a viernes de 9 a 18 hs UTC-3.",
        ],
        [
            "Los reembolsos se acreditan en 5 a 10 días hábiles dependiendo del banco emisor.",
            "Para solicitar un reembolso, contactá a soporte con el número de orden.",
        ],
        [
            "Podés exportar todos tus datos desde Configuración > Mi cuenta > Exportar datos.",
            "Los formatos disponibles para exportación son CSV y JSON.",
        ],
    ],
    "ground_truth": [
        "El plan Pro incluye 5 usuarios, 50 GB y soporte prioritario.",
        "El soporte está disponible en español, inglés y portugués.",
        "Los reembolsos tardan entre 5 y 10 días hábiles.",
        "Sí, se puede exportar en CSV o JSON desde la configuración.",
    ],
}

dataset = Dataset.from_dict(data)

# ── Correr la evaluación ──────────────────────────────────────────────
# Requiere OPENAI_API_KEY en las variables de entorno
# export OPENAI_API_KEY=sk-...   (Linux/Mac)
# $env:OPENAI_API_KEY="sk-..."  (PowerShell)

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Groq como juez LLM (gratis) — setear: $env:GROQ_API_KEY="gsk_..."
groq_llm = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    openai_api_key=os.environ.get("GROQ_API_KEY"),
    openai_api_base="https://api.groq.com/openai/v1",
)

# Embeddings: usa OpenAI si tenés key, si no comentá esta línea
# y RAGAS usará el modelo por defecto
embeddings = OpenAIEmbeddings() if os.environ.get("OPENAI_API_KEY") else None

print("Evaluando pipeline RAG con RAGAS...")
print("=" * 50)

eval_kwargs = dict(llm=groq_llm)
if embeddings:
    eval_kwargs["embeddings"] = embeddings

result = evaluate(
    dataset,
    metrics=[
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    ],
    **eval_kwargs,
)

print(result)
print("\n── Resumen de métricas ──────────────────────────")
df = result.to_pandas()
print(df[["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]].to_string(index=False))

print("\n── Promedio general ─────────────────────────────")
for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
    avg = df[metric].mean()
    estado = "✓ BIEN" if avg >= 0.7 else "✗ A MEJORAR"
    print(f"  {metric:<25} {avg:.2f}  {estado}")
