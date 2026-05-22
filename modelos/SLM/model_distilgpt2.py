"""
SLM #1 — DistilGPT-2 (Hugging Face)
-----------------------------------
DistilGPT-2 es la versión destilada (knowledge distillation) de GPT-2 small.
Conserva ~95% de la calidad de GPT-2 small con solo el 60% de los parámetros
y ~2x más rápido en inferencia.

  - Arquitectura : Decoder-only Transformer (igual familia que OPT y BLOOM)
  - Parámetros   : ~82 M
  - Idioma       : Inglés (corpus WebText)
  - Tarea        : Generación de texto causal

Sirve como referencia SLM "histórica" del enfoque GPT-clásico — comparable
directamente con OPT y BLOOM (también decoder-only) pero ~16x más pequeño
que OPT-1.3B y ~7x más pequeño que BLOOM-560m.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
import os
import psutil


class DistilGPT2Model:

    MODEL_NAME = "distilgpt2"
    MAX_PROMPT_TOKENS = 512   # context window de GPT-2 es 1024; dejamos margen
    MAX_TURNOS_HISTORIAL = 3
    SEED = 42

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.conversacion = []
        self.historial = []
        self.tiempo_carga = 0.0
        self.memoria_mb = 0.0

    @staticmethod
    def _rss_mb() -> float:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    def cargar(self):
        print(f"[DistilGPT-2] Cargando '{self.MODEL_NAME}'...")
        print("[DistilGPT-2] Primera ejecución: descarga ~330 MB de HuggingFace.")
        torch.manual_seed(self.SEED)
        rss_antes = self._rss_mb()
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        # GPT-2 no define pad_token; usamos eos como pad para evitar warnings.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        self.tiempo_carga = time.time() - t0
        self.memoria_mb = round(self._rss_mb() - rss_antes, 1)
        print(f"[DistilGPT-2] Modelo listo en {self.tiempo_carga:.2f} s | RAM modelo: {self.memoria_mb} MB\n")
        return self.tiempo_carga

    def _construir_prompt(self, mensaje: str) -> str:
        prompt = ""
        for turno in self.conversacion[-self.MAX_TURNOS_HISTORIAL:]:
            prompt += f"Human: {turno['usuario']}\nAI: {turno['respuesta']}\n"
        prompt += f"Human: {mensaje}\nAI:"
        return prompt

    def responder(
        self,
        mensaje: str,
        temperatura: float = 0.7,
        top_p: float = 0.92,
        top_k: int = 50,
        max_new_tokens: int = 80,
    ) -> dict:
        if self.model is None:
            raise RuntimeError("Llama a cargar() primero.")

        t0 = time.time()
        prompt = self._construir_prompt(mensaje)

        inputs = self.tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=self.MAX_PROMPT_TOKENS
        )
        len_prompt = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                do_sample=True,
                temperature=temperatura,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
            )

        nuevos_tokens = output[0][len_prompt:]
        respuesta = self.tokenizer.decode(nuevos_tokens, skip_special_tokens=True).strip()

        # Cortar si el modelo empieza a simular al usuario o nueva ronda
        for corte in ["Human:", "AI:", "\nHuman", "\nAI"]:
            if corte in respuesta:
                respuesta = respuesta.split(corte)[0].strip()

        tiempo = time.time() - t0
        tokens_gen = int(len(nuevos_tokens))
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
        print("[DistilGPT-2] Conversación reiniciada.\n")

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
            "arquitectura"       : "Decoder-only (GPT-2 destilado)",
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

        print("   MÉTRICAS DE DESEMPEÑO — DistilGPT-2")
        for k, v in stats.items():
            print(f"   {k:<28}: {v}")
        return stats

    def mostrar_conversacion(self):
        if not self.historial:
            print("Sin historial.")
            return
        print("   HISTORIAL — DistilGPT-2")
        for t in self.historial:
            print(f"\n  [Turno {t['turno']}]")
            print(f"  Usuario : {t['usuario']}")
            print(f"  Modelo  : {t['modelo']}")
            print(f"  Tiempo  : {t['tiempo_s']} s  |  Tokens: {t['tokens_generados']}")

    def conversacion_interactiva(self):
        print("  CHAT CON DistilGPT-2 (SLM — decoder-only, 82M)")
        print("  Comandos: salir | reiniciar | metricas | historial")
        while True:
            try:
                entrada = input("Tú        : ").strip()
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
                print(f"DistilGPT-2: {r['respuesta']}")
                print(f"             [ {r['tiempo_respuesta']} s |  {r['tokens_generados']} tokens]\n")


if __name__ == "__main__":
    bot = DistilGPT2Model()
    bot.cargar()
    bot.conversacion_interactiva()
