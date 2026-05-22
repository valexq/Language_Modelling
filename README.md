# Implementación y comparación de modelos LLM(Large language model) y SLM(Small language model) 

## Integrantes

| Nombre | Correos |
| --- | --- |
| Franco Moncayo | francomoncayo123@gmail.com
| Vanessa Alfaro | valexq11@gmail.com
| Carlos Moreno| admmoreno.david@gmail.com
| Santiago Villada | villadasantiago13@gmail.com

## Objetivo del proyecto

Este proyecto implementa, evalua y compara modelos de lenguaje a gran escala(LLM) y modelos compactos(SLM) utilizando arquitecturas Transformer para tareas de conversación de lenguaje natural
El proyecto analiza desempeño conversacional, coherencia contextual, velocidad de inferencia y consumo computacional.
## Modelos implementados

### Large Language Models (LLM)

| Modelo | Parámetros | Tipo | Empresa |
|---|---|---|---|
| OPT-1.3B | 1.3B | Generación de texto | Meta AI |
| BLOOM-560m | 560M | Multilingüe (español nativo) | BigScience |
| BlenderBot-1B | ~1B | Conversación abierta | Facebook AI |

### Small Language Models (SLM)

| Modelo | Parámetros | Tipo | Empresa |
|---|---|---|---|


## Estructura del repositorio

```text
Proyecto/
│
├── modelos/
│   ├── LLM/
│   │   ├── model_opt.py
│   │   ├── model_bloom.py
│   │   └── model_blenderbot.py
│   └── SLM/
│       
│
├── notebooks/
│   ├── 01_opt.ipynb
│   ├── 02_bloom.ipynb
│   ├── 03_blenderbot.ipynb
│   ├── 04_qwen.ipynb
│   └── 05_phi2.ipynb
│
├── informe/
│
└── README.md
```

## Instalación

```bash
pip install torch transformers accelerate sentencepiece
```

## Ejecución

Abrir cada notebook en PyCharm y ejecutar las celdas en orden.
La primera ejecución descarga el modelo desde HuggingFace automáticamente.

## Metodología experimental

Todos los modelos fueron evaluados con:

- Los mismos prompts en cada prueba
- Parámetros de generación equivalentes
- Conversaciones de 5 turnos multi-turno
- Métricas homogéneas registradas por turno

Parámetros utilizados:
temperature = 0.7
top_p       = 0.92
top_k       = 50
max_length  = 100

## Métricas evaluadas

- Tiempo de carga del modelo
- Tiempo promedio de respuesta por turno
- Tokens generados por respuesta
- Velocidad de generación (tokens/segundo)
- Coherencia conversacional
- Mantenimiento de contexto entre turnos

## Resultados generales

| Modelo | Tiempo carga (s) | T. prom. respuesta (s) | Tokens | Idioma |
|---|---|---|---|---|
| OPT-1.3B | 3.56 | 92.628 | 272 | Inglés |
| BLOOM-560m | 6.62 | 24.535 | 166 | Español / Inglés |
| BlenderBot-1B | 2.88 | 23.16 | 73 | Inglés |

## Modelo con mejor rendimiento

**BLOOM-560m** es el modelo con mejor balance general: es el más ligero (~1.1 GB), el más rápido en inferencia, y el único con soporte nativo en español. Sin embargo, al momento de mantener una conversación interactiva el modelo no es muy preciso o especializado respecto a lo que se pregunta sin un contexto.
OPT-1.3B genera respuestas más elaboradas en inglés gracias a su mayor tamaño, pero a costa de mayor tiempo y memoria.
BlenderBot-1B es el más especializado en conversación gracias a su arquitectura Seq2Seq, aunque da respuestas más cortas y vagas.

## Conclusiones



## Referencias

- Meta AI. OPT: Open Pre-trained Transformer Language Models. https://huggingface.co/facebook/opt-1.3b
- BigScience. BLOOM: A 176B-Parameter Open-Access Multilingual Language Model. https://huggingface.co/bigscience/bloom-560m
- Facebook AI. BlenderBot: Recipes for building an open-domain chatbot. https://huggingface.co/facebook/blenderbot-1B-distill
- HuggingFace Transformers. https://huggingface.co/docs/transformers
