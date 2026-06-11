"""
Configuración de pytest para DeepEval.
Este archivo es necesario para que DeepEval intercepte los resultados de los tests.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar .env desde la raíz del proyecto
load_dotenv(Path(__file__).parent.parent / ".env")
