"""
SLM #2 — Flan-T5-small (Google Research)
----------------------------------------
Flan-T5 es T5 (Text-to-Text Transfer Transformer) afinado con instruction-tuning
sobre cientos de tareas distintas (la familia 'FLAN').

  - Arquitectura : Encoder-Decoder (Seq2Seq, igual familia que BlenderBot)
  - Parámetros   : ~77 M  (small)
  - Idioma       : Multilingüe (entrenado en mC4 + Flan: inglés, español, francés…)
  - Tarea        : Cualquier tarea expresada en lenguaje natural ('text-to-text')

¿Por qué es interesante en un trabajo SLM vs LLM?
- Es el contraparte SLM directo de BlenderBot (ambos Seq2Seq), permitiendo
  contrastar cómo escala una misma arquitectura.
- A pesar de ser muy pequeño, supera a GPT-2 (1.5B) en muchas tareas zero-shot
  gracias al instruction-tuning. Demuestra que tamaño ≠ calidad cuando hay
  buen post-training.
- Acepta español de forma nativa por su corpus mC4, lo que da paralelismo
  con BLOOM-560m dentro del grupo de SLM.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import time
import os
import psutil


class FlanT5Model:

    MODEL_NAME = "google/flan-t5-small"
    MAX_CONTEXT_TOKENS = 512   # T5 acepta hasta 512 tokens de entrada
    MAX_TURNOS_HISTORIAL = 3
    SEED = 42

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.conversacion = []
        self.historial = []
        self.tiempo_carga = 0.0
        self.memoria_mb = 0.0
        self.idioma = "es"   # 'es' para español, 'en' para inglés

    @staticmethod
    def _rss_mb() -> float:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    def cargar(self):
        print(f"[Flan-T5-small] Cargando '{self.MODEL_NAME}'...")
        print("[Flan-T5-small] Primera ejecución: descarga ~300 MB de HuggingFace.")
        torch.manual_seed(self.SEED)
        rss_antes = self._rss_mb()
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        self.tiempo_carga = time.time() - t0
        self.memoria_mb = round(self._rss_mb() - rss_antes, 1)
        print(f"[Flan-T5-small] Modelo listo en {self.tiempo_carga:.2f} s | RAM modelo: {self.memoria_mb} MB\n")
        return self.tiempo_carga

    def set_idioma(self, idioma: str):
        self.idioma = idioma
        print(f"[Flan-T5-small] Idioma: {'Español' if idioma == 'es' else 'English'}\n")

    def _construir_prompt(self, mensaje: str) -> str:
        """
        T5 fue entrenado con prompts en formato de tarea natural.
        Construimos un prompt conversacional que incluye los turnos previos
        como contexto y le pedimos explícitamente que responda.
        """
        if self.idioma == "es":
            instr_inicial = "Responde de forma clara y útil en español a la pregunta del usuario."
            etiq_user = "Usuario"
            etiq_bot  = "Asistente"
        else:
            instr_inicial = "Answer the user clearly and helpfully."
            etiq_user = "User"
            etiq_bot  = "Assistant"

        historial_txt = ""
        for turno in self.conversacion[-self.MAX_TURNOS_HISTORIAL:]:
            historial_txt += f"{etiq_user}: {turno['usuario']}\n{etiq_bot}: {turno['respuesta']}\n"

        prompt = (
            f"{instr_inicial}\n"
            f"{historial_txt}"
            f"{etiq_user}: {mensaje}\n"
            f"{etiq_bot}:"
        )
        return prompt

    def responder(
        self,
        mensaje: str,
        temperatura: float = 0.7,
        top_p: float = 0.92,
        top_k: int = 50,
        max_new_tokens: int = 120,
    ) -> dict:
        if self.model is None:
            raise RuntimeError("Llama a cargar() primero.")

        t0 = time.time()
        prompt = self._construir_prompt(mensaje)

        # Encoder: lee toda la entrada
        inputs = self.tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=self.MAX_CONTEXT_TOKENS
        )

        # Decoder: genera la respuesta. En Seq2Seq, max_new_tokens controla
        # solo la salida del decoder (no incluye el prompt).
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperatura,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )

        respuesta = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        respuesta = " ".join(respuesta.split())  # limpiar espacios

        tiempo = time.time() - t0
        tokens_gen = int(output_ids.shape[-1])
        tokens_por_seg = round(tokens_gen / tiempo, 2) if tiempo > 0 else 0.0

        self.conversacion.append({"usuario": mensaje, "respuesta": respuesta})
        self.historial.append({
            "turno": len(self.historial) + 1,
            "usuario": mensaje,
            "modelo": respuesta,
            "tiempo_s": round(tiempo, 3),
            "tokens_generados": tokens_gen,
            "tokens_por_seg": tokens_por_seg,
        })

        return {
            "respuesta": respuesta,
            "tiempo_respuesta": round(tiempo, 3),
            "tokens_generados": tokens_gen,
            "tokens_por_seg": tokens_por_seg,
        }

    def reiniciar(self):
        self.conversacion = []
        self.historial = []
        print("[Flan-T5-small] Conversación reiniciada.\n")

    def metricas(self) -> dict:
        if not self.historial:
            print("Sin historial.")
            return {}
        tiempos  = [t["tiempo_s"] for t in self.historial]
        tokens   = [t["tokens_generados"] for t in self.historial]
        tps      = [t.get("tokens_por_seg", 0) for t in self.historial]
        palabras = [len(t["modelo"].split()) for t in self.historial]
        stats = {
            "modelo"             : self.MODEL_NAME,
            "categoria"          : "SLM",
            "arquitectura"       : "Encoder-Decoder (Seq2Seq, instruction-tuned)",
            "idioma_configurado" : self.idioma,
            "turnos"             : len(self.historial),
            "tiempo_carga_s"     : round(self.tiempo_carga, 2),
            "memoria_mb"         : self.memoria_mb,
            "tiempo_prom_resp_s" : round(sum(tiempos) / len(tiempos), 3),
            "tiempo_total_s"     : round(sum(tiempos), 3),
            "tokens_prom"        : round(sum(tokens) / len(tokens), 1),
            "tokens_total"       : sum(tokens),
            "tokens_por_seg_prom": round(sum(tps) / len(tps), 2),
            "palabras_prom_resp" : round(sum(palabras) / len(palabras), 1),
        }

        print("   MÉTRICAS DE DESEMPEÑO — Flan-T5-small")
        for k, v in stats.items():
            print(f"   {k:<28}: {v}")
        return stats

    def mostrar_conversacion(self):
        if not self.historial:
            print("Sin historial.")
            return
        print("   HISTORIAL — Flan-T5-small")
        for t in self.historial:
            print(f"\n  [Turno {t['turno']}]")
            print(f"  Usuario : {t['usuario']}")
            print(f"  Modelo  : {t['modelo']}")
            print(f"  Tiempo  : {t['tiempo_s']} s  |  Tokens: {t['tokens_generados']}")

    def conversacion_interactiva(self):
        print("  CHAT CON Flan-T5-small (SLM — Seq2Seq, 77M, multilingüe)")
        print("  Comandos: salir | reiniciar | metricas | historial")
        while True:
            try:
                entrada = input("Tú          : ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not entrada:
                continue
            cmd = entrada.lower()
            if cmd == "salir":
                self.metricas()
                break
            elif cmd == "reiniciar":
                self.reiniciar()
            elif cmd == "metricas":
                self.metricas()
            elif cmd == "historial":
                self.mostrar_conversacion()
            else:
                r = self.responder(entrada)
                print(f"Flan-T5     : {r['respuesta']}")
                print(f"              [ {r['tiempo_respuesta']} s |  {r['tokens_generados']} tokens]\n")


if __name__ == "__main__":
    bot = FlanT5Model()
    bot.cargar()
    bot.set_idioma("es")
    bot.conversacion_interactiva()
