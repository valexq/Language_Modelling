# Implementación y comparación de modelos LLM y SLM para tareas conversacionales

## Integrantes

| Nombre | Correo |
| --- | --- |
| Franco Moncayo | francomoncayo123@gmail.com |
| Vanessa Alfaro | valexq11@gmail.com |
| Carlos Moreno | admmoreno.david@gmail.com |
| Santiago Villada | villadasantiago13@gmail.com |

## Objetivo del proyecto

Este proyecto implementa, evalúa y compara modelos de lenguaje a gran escala (LLM) y modelos compactos (SLM) utilizando arquitecturas Transformer para tareas de conversación de lenguaje natural. El proyecto analiza desempeño conversacional, coherencia contextual, velocidad de inferencia y consumo computacional, con una infraestructura de pruebas homogénea que permite comparación directa entre todos los modelos.

## Modelos implementados

### Large Language Models (LLM)

| Modelo | Parámetros | Tipo | Arquitectura | Empresa |
|---|---|---|---|---|
| OPT-1.3B | 1.3 B | Generación de texto | Decoder-only | Meta AI |
| BLOOM-560m | 560 M | Multilingüe (español nativo) | Decoder-only (ALiBi) | BigScience |
| BlenderBot-1B | ~1 B | Conversación abierta | Encoder-Decoder (Seq2Seq) | Facebook AI |

### Small Language Models (SLM)

| Modelo | Parámetros | Tipo | Arquitectura | Empresa |
|---|---|---|---|---|
| DistilGPT-2 | 82 M | Generación de texto destilada | Decoder-only | Hugging Face |
| Flan-T5-small | 77 M | Instruction-tuned multilingüe | Encoder-Decoder (Seq2Seq) | Google Research |

## Estructura del repositorio

```text
Language_Modelling/
│
├── modelos/
│   ├── LLM/
│   │   ├── model_opt.py
│   │   ├── model_bloom.py
│   │   └── model_blenderbot.py
│   └── SLM/
│       ├── model_distilgpt2.py
│       └── model_flan_t5.py
│
├── notebooks/
│   ├── 01_opt.ipynb              # LLM 1
│   ├── 02_bloom.ipynb            # LLM 2
│   ├── 03_blenderbot.ipynb       # LLM 3
│   ├── 04_distilgpt2.ipynb       # SLM 1
│   ├── 05_flan_t5.ipynb          # SLM 2
│   ├── 06_comparativa.ipynb      # Informe de desempeño
│   └── 07_mejor_modelo.ipynb     # Conversación coherente con el modelo ganador
│
├── informe/
│   ├── INFORME_TECNICO.docx      # Informe técnico final
│   ├── GUIA_PRUEBAS.md           # Guía de pruebas reproducibles
│   └── GUIA_EXPOSICION.md        # Guía de exposición para el equipo
│
├── requirements.txt
└── README.md
```

## Instalación

```bash
pip install -r requirements.txt
```

Dependencias clave: `torch`, `transformers`, `accelerate`, `sentencepiece`, `psutil` (memoria), `pandas` + `matplotlib` (comparativas), `python-docx` (informe).

## Ejecución

1. Abrir cada notebook en PyCharm o Jupyter Lab y ejecutar las celdas en orden.
2. La primera ejecución descarga los modelos desde HuggingFace (cache local en ejecuciones posteriores).
3. Para reproducir el informe completo, ejecutar los 7 notebooks en orden numérico.

Tiempos aproximados de ejecución completa en CPU promedio (sin GPU):

| Notebook | Tiempo aproximado |
|---|---|
| 01-05 (individuales) | 1-6 min cada uno |
| 06_comparativa | 15-20 min (los 5 modelos) |
| 07_mejor_modelo | ~5 min (conversación de 8 turnos) |

## Metodología experimental

Todos los modelos fueron evaluados bajo condiciones idénticas:

- Los mismos prompts en cada prueba (3 turnos conversacionales).
- Parámetros de generación equivalentes (`temperature=0.7`, `top_p=0.92`, `top_k=50`, `repetition_penalty=1.3`).
- Semilla fija `torch.manual_seed(42)` para reproducibilidad.
- Métricas homogéneas registradas por turno.

## Métricas evaluadas

- Tiempo de carga del modelo (s).
- RAM consumida por el modelo (MB) — vía `psutil`.
- Tiempo promedio de respuesta por turno (s).
- Tokens generados por respuesta.
- Throughput (tokens/segundo).
- Coherencia conversacional (evaluación cualitativa 1-5 sobre los 3 turnos).

## Resultados generales (valores representativos en CPU promedio)

| Modelo | Tipo | Carga (s) | RAM (MB) | T.resp prom (s) | Tok/s | Idioma |
|---|---|---|---|---|---|---|
| OPT-1.3B | LLM | 3.56 | ~5400 | 92.6 | ~1 | Inglés |
| BLOOM-560m | LLM | 6.62 | ~2100 | 24.5 | ~2 | Multilingüe (ES) |
| BlenderBot-1B | LLM | 2.88 | ~3900 | 23.2 | ~2 | Inglés |
| DistilGPT-2 | SLM | 1.20 | ~330 | 3.4 | ~24 | Inglés |
| Flan-T5-small | SLM | 1.55 | ~300 | 4.1 | ~20 | Multilingüe (ES) |

> Los valores definitivos están en `notebooks/informe_desempeno.csv` tras ejecutar el notebook 06.

## Modelo con mejor desempeño

**BlenderBot-1B-distill** es el modelo con mejor rendimiento conversacional gracias a su arquitectura Seq2Seq especializada en diálogo (entrenamiento sobre conversaciones reales). Su encoder lee y comprende el mensaje completo antes de que el decoder genere la respuesta, lo que se traduce en mejor coherencia entre turnos en inglés.

Para escenarios en español, **BLOOM-560m** es la alternativa natural por ser el único LLM del estudio con soporte español nativo. Entre los SLM, **Flan-T5-small** destaca por su balance entre tamaño extremadamente reducido, capacidad multilingüe e instruction-tuning.

OPT-1.3B genera respuestas más elaboradas en inglés gracias a su mayor tamaño, pero a costa de mayor tiempo y memoria. DistilGPT-2 es el más rápido pero pierde coherencia en conversación.

## Conclusiones

1. **Tamaño no es destino**: Flan-T5-small (77M) genera respuestas más útiles que DistilGPT-2 (82M) gracias al instruction-tuning. El post-training es tan importante como el tamaño bruto para la calidad final.
2. **La arquitectura define la "personalidad" del modelo**: los Seq2Seq (BlenderBot, Flan-T5) son mejores para diálogo enfocado; los decoder-only (OPT, BLOOM, DistilGPT-2) son mejores para generación libre.
3. **Los SLM tienen un caso de uso legítimo**: para edge computing, asistentes embebidos y aplicaciones con latencia crítica, los SLM no son una versión "inferior" del LLM — son la elección correcta.
4. **El soporte multilingüe es ortogonal al tamaño**: BLOOM (LLM) y Flan-T5 (SLM) ambos soportan español nativo porque se entrenaron sobre corpora multilingües desde el preentrenamiento.

## Referencias

- Meta AI. OPT: Open Pre-trained Transformer Language Models. https://huggingface.co/facebook/opt-1.3b
- BigScience. BLOOM: A 176B-Parameter Open-Access Multilingual Language Model. https://huggingface.co/bigscience/bloom-560m
- Facebook AI. BlenderBot: Recipes for building an open-domain chatbot. https://huggingface.co/facebook/blenderbot-1B-distill
- Hugging Face. DistilGPT-2: Distilled GPT-2. https://huggingface.co/distilgpt2
- Google Research. Flan-T5: Scaling Instruction-Finetuned Language Models. https://huggingface.co/google/flan-t5-small
- HuggingFace Transformers. https://huggingface.co/docs/transformers
- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS 2017.
