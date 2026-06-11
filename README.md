# Aprender a Evaluar LLMs — Workspace de Práctica

Workspace de aprendizaje progresivo para dominar la evaluación de modelos de lenguaje.

## Setup inicial

```powershell
# 1. Activar el entorno virtual
.venv\Scripts\activate

# 2. Copiar y completar las API keys
cp .env.example .env
# Editar .env y agregar tu OPENAI_API_KEY (o OPENROUTER_API_KEY)

# 3. Verificar las herramientas
hermes --version     # agente de terminal
promptfoo --version  # eval YAML-based
python -c "import deepeval; print('deepeval OK')"
python -c "import ragas; print('ragas OK')"
```

## Estructura del proyecto

```
llm eval/
├── .venv/                        ← entorno virtual Python 3.11
├── .env.example                  ← plantilla de API keys
├── requirements.txt              ← dependencias Python
│
├── datasets/
│   └── golden_set.json           ← 15 ejemplos curados de Q&A de soporte
│
├── semana1-promptfoo/
│   └── promptfooconfig.yaml      ← comparar 2 prompts en 5 casos de prueba
│
├── semana2-deepeval/
│   ├── conftest.py               ← configuración pytest
│   └── test_chatbot.py           ← 3 tests: relevance, faithfulness, hallucination
│
├── semana3-ragas/
│   └── eval_rag.py               ← evaluar pipeline RAG con 4 métricas
│
└── semana4-cicd/
    ├── umbral_eval.py            ← quality gate con umbrales configurables
    └── .github/workflows/
        └── llm-eval.yml          ← GitHub Actions con 3 jobs de eval
```

## Roadmap de 5 semanas

### Semana 1 — Primer eval con Promptfoo
```powershell
cd semana1-promptfoo
$env:OPENAI_API_KEY="sk-..."
promptfoo eval
promptfoo view    # abre reporte visual en el browser
```
**Aprenderás:** qué es un assertion, cómo comparar prompts, qué es `llm-rubric`.

---

### Semana 2 — Métricas con DeepEval
```powershell
.venv\Scripts\activate
cd semana2-deepeval
deepeval test run test_chatbot.py
```
**Aprenderás:** AnswerRelevancy, Faithfulness, Hallucination. Cómo usar pytest para evals.

---

### Semana 3 — Evaluar RAG con RAGAS
```powershell
.venv\Scripts\activate
cd semana3-ragas
python eval_rag.py
```
**Aprenderás:** context_precision, context_recall, faithfulness, answer_relevancy. Cómo detectar si tu retriever falla.

---

### Semana 4 — CI/CD con quality gates
```powershell
.venv\Scripts\activate
python semana4-cicd\umbral_eval.py
```
**Aprenderás:** cómo hacer que el CI falle si la calidad baja. Ver `.github/workflows/llm-eval.yml`.

---

### Semana 5 — Observabilidad en producción
Herramientas a explorar:
- [Arize Phoenix](https://phoenix.arize.com/) — trazas + evals, open source
- [Braintrust](https://www.braintrust.dev/) — dashboard colaborativo, tier gratuito 1M spans

---

## Hermes Agent — tu asistente de terminal

Hermes quedó instalado en tu sistema. Para usarlo:

```powershell
# Configurar tu proveedor de LLM (solo la primera vez)
hermes setup

# Iniciar el agente con interfaz visual
hermes --tui

# Retomar la última sesión
hermes --continue
```

Usalo para pedirle que te explique código, te ayude a escribir casos de prueba,
o que genere ejemplos de datasets para tus evaluaciones.

---

## Golden Dataset

El archivo `datasets/golden_set.json` tiene 15 ejemplos curados de Q&A de soporte
(precios, cuenta, facturación, técnico, seguridad, integraciones, datos).

Úsalo como base para:
- Tus primeras evaluaciones en DeepEval
- El quality gate del CI
- Comparaciones de prompts en Promptfoo

Para agregar más casos, seguí el mismo formato JSON.

## Recursos para aprender más

- [Documentación de Promptfoo](https://www.promptfoo.dev/docs/)
- [Documentación de DeepEval](https://docs.confident-ai.com/)
- [Documentación de RAGAS](https://docs.ragas.io/)
- [LLM Evals en 2026 — guía completa](https://deepfounder.ai/llm-evals-2026-evaluation-pipeline-ai-applications/)
