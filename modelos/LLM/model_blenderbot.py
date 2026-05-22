"""
LLM #3 - Facebook BlenderBot-1B-distill (Seq2Seq)
Encoder-decoder especializado en conversacion. Arquitectura tipo T5/BART.
~1B parametros, ingles.
"""

import torch
from transformers import BlenderbotForConditionalGeneration, BlenderbotTokenizer
import time
import os
import psutil


class BlenderBotModel:

    MODEL_NAME = "facebook/blenderbot-1B-distill"
    MAX_CONTEXT_TOKENS = 128
    MAX_TURNOS_HISTORIAL = 3
    SEED = 42

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.historial_texto = []
        self.historial = []
        self.tiempo_carga = 0.0
        self.memoria_mb = 0.0

    @staticmethod
    def _rss_mb():
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    def cargar(self):
        print(f"[BlenderBot] Cargando '{self.MODEL_NAME}'...")
        print("[BlenderBot] Primera ejecucion: descarga ~1.9 GB de HuggingFace.")
        torch.manual_seed(self.SEED)
        rss_antes = self._rss_mb()
        t0 = time.time()
        self.tokenizer = BlenderbotTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = BlenderbotForConditionalGeneration.from_pretrained(self.MODEL_NAME)
        self.model.generation_config.max_new_tokens = None
        self.model.generation_config.max_length = None
        self.model.eval()
        self.tiempo_carga = time.time() - t0
        self.memoria_mb = round(self._rss_mb() - rss_antes, 1)
        print(f"[BlenderBot] Modelo listo en {self.tiempo_carga:.2f} s | RAM: {self.memoria_mb} MB\n")
        return self.tiempo_carga

    def _construir_contexto(self, mensaje):
        turnos = self.historial_texto[-self.MAX_TURNOS_HISTORIAL:]
        contexto_prev = "  ".join(turnos) if turnos else ""
        return (contexto_prev + "  " + mensaje) if contexto_prev else mensaje

    def responder(self, mensaje, max_length_salida=128, num_beams=1, temperatura=0.7):
        if self.model is None:
            raise RuntimeError("Llama a cargar() primero.")
        t0 = time.time()
        contexto = self._construir_contexto(mensaje)
        inputs = self.tokenizer(contexto, return_tensors="pt",
                                truncation=True, max_length=self.MAX_CONTEXT_TOKENS)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_length=max_length_salida,
                num_beams=num_beams, do_sample=(num_beams == 1),
                temperature=temperatura if num_beams == 1 else 1.0,
            )
        respuesta = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        tiempo = time.time() - t0
        tokens_gen = int(output_ids.shape[-1])
        tps = round(tokens_gen / tiempo, 2) if tiempo > 0 else 0.0
        self.historial_texto.append(mensaje)
        self.historial_texto.append(respuesta)
        self.historial.append({
            "turno": len(self.historial) + 1, "usuario": mensaje, "modelo": respuesta,
            "tiempo_s": round(tiempo, 3), "tokens_generados": tokens_gen, "tokens_por_seg": tps,
        })
        return {"respuesta": respuesta, "tiempo_respuesta": round(tiempo, 3),
                "tokens_generados": tokens_gen, "tokens_por_seg": tps}

    def reiniciar(self):
        self.historial_texto = []
        self.historial = []
        print("[BlenderBot] Conversacion reiniciada.\n")

    def metricas(self):
        if not self.historial:
            print("Sin historial."); return {}
        tiempos = [t["tiempo_s"] for t in self.historial]
        tokens = [t["tokens_generados"] for t in self.historial]
        tps = [t.get("tokens_por_seg", 0) for t in self.historial]
        palabras = [len(t["modelo"].split()) for t in self.historial]
        stats = {
            "modelo": self.MODEL_NAME, "categoria": "LLM",
            "arquitectura": "Encoder-Decoder (Seq2Seq)",
            "turnos": len(self.historial),
            "tiempo_carga_s": round(self.tiempo_carga, 2),
            "memoria_mb": self.memoria_mb,
            "tiempo_prom_resp_s": round(sum(tiempos)/len(tiempos), 3),
            "tiempo_total_s": round(sum(tiempos), 3),
            "tokens_prom": round(sum(tokens)/len(tokens), 1),
            "tokens_total": sum(tokens),
            "tokens_por_seg_prom": round(sum(tps)/len(tps), 2),
            "palabras_prom_resp": round(sum(palabras)/len(palabras), 1),
        }
        print("   METRICAS DE DESEMPENO - BlenderBot-1B")
        for k, v in stats.items():
            print(f"   {k:<28}: {v}")
        return stats

    def mostrar_conversacion(self):
        if not self.historial:
            print("Sin historial."); return
        print("   HISTORIAL - BlenderBot-1B-distill")
        for t in self.historial:
            print(f"\n  [Turno {t['turno']}]")
            print(f"  Usuario : {t['usuario']}")
            print(f"  Modelo  : {t['modelo']}")
            print(f"  Tiempo  : {t['tiempo_s']} s  |  Tokens: {t['tokens_generados']}")

    def conversacion_interactiva(self):
        print("  CHAT CON BlenderBot-1B (Seq2Seq)")
        print("  Comandos: salir | reiniciar | metricas | historial")
        while True:
            try:
                entrada = input("Tu          : ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not entrada: continue
            cmd = entrada.lower()
            if cmd == "salir": self.metricas(); break
            elif cmd == "reiniciar": self.reiniciar()
            elif cmd == "metricas": self.metricas()
            elif cmd == "historial": self.mostrar_conversacion()
            else:
                r = self.responder(entrada)
                print(f"BlenderBot  : {r['respuesta']}")
                print(f"              [{r['tiempo_respuesta']} s |  {r['tokens_generados']} tokens]\n")


if __name__ == "__main__":
    bot = BlenderBotModel(); bot.cargar(); bot.conversacion_interactiva()
