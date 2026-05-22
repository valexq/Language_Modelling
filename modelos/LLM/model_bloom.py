import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time


class BLOOMModel:

    MODEL_NAME = "bigscience/bloom-560m"
    MAX_PROMPT_TOKENS = 500
    MAX_TURNOS_HISTORIAL = 3

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.conversacion = []
        self.historial = []
        self.tiempo_carga = 0.0
        self.idioma = "es"   # 'es' para español, 'en' para inglés

    # ------------------------------------------------------------------
    # CARGA
    # ------------------------------------------------------------------
    def cargar(self):
        print(f"[BLOOM-560m] Cargando '{self.MODEL_NAME}'...")
        print("[BLOOM-560m] Primera ejecución: descarga ~1.1 GB de HuggingFace.")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        self.tiempo_carga = time.time() - t0
        print(f"[BLOOM-560m] Modelo listo en {self.tiempo_carga:.2f} s\n")
        return self.tiempo_carga

    def _construir_prompt(self, mensaje: str) -> str:
        if self.idioma == "es":
            etiq_user = "Usuario"
            etiq_bot  = "Asistente"
        else:
            etiq_user = "Human"
            etiq_bot  = "AI"

        prompt = ""
        for turno in self.conversacion[-self.MAX_TURNOS_HISTORIAL:]:
            prompt += f"{etiq_user}: {turno['usuario']}\n{etiq_bot}: {turno['respuesta']}\n"
        prompt += f"{etiq_user}: {mensaje}\n{etiq_bot}:"
        return prompt

    def responder(
        self,
        mensaje: str,
        temperatura: float = 0.7,
        top_p: float = 0.92,
        top_k: int = 50,
        max_new_tokens: int = 100,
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
            )

        nuevos_tokens = output[0][len_prompt:]
        respuesta = self.tokenizer.decode(nuevos_tokens, skip_special_tokens=True).strip()

        # Evitar que simule al usuario
        for corte in ["Usuario:", "Human:", "\nUsuario", "\nHuman"]:
            if corte in respuesta:
                respuesta = respuesta.split(corte)[0].strip()

        respuesta = " ".join(respuesta.split())  # limpiar espacios

        tiempo = time.time() - t0
        tokens_gen = int(len(nuevos_tokens))

        self.conversacion.append({"usuario": mensaje, "respuesta": respuesta})
        self.historial.append({
            "turno": len(self.historial) + 1,
            "usuario": mensaje,
            "modelo": respuesta,
            "tiempo_s": round(tiempo, 3),
            "tokens_generados": tokens_gen,
        })

        return {
            "respuesta": respuesta,
            "tiempo_respuesta": round(tiempo, 3),
            "tokens_generados": tokens_gen,
        }

    def set_idioma(self, idioma: str):
        """Cambia el idioma del prompt. Opciones: 'es', 'en'"""
        self.idioma = idioma
        print(f"[BLOOM-560m] Idioma cambiado a: {'Español' if idioma == 'es' else 'English'}\n")

    def reiniciar(self):
        self.conversacion = []
        self.historial = []
        print("[BLOOM-560m] Conversación reiniciada.\n")

    def metricas(self) -> dict:
        if not self.historial:
            print("Sin historial.")
            return {}
        tiempos  = [t["tiempo_s"] for t in self.historial]
        tokens   = [t["tokens_generados"] for t in self.historial]
        palabras = [len(t["modelo"].split()) for t in self.historial]
        stats = {
            "modelo"             : self.MODEL_NAME,
            "idioma_configurado" : self.idioma,
            "turnos"             : len(self.historial),
            "tiempo_carga_s"     : round(self.tiempo_carga, 2),
            "tiempo_prom_resp_s" : round(sum(tiempos) / len(tiempos), 3),
            "tiempo_total_s"     : round(sum(tiempos), 3),
            "tokens_prom"        : round(sum(tokens) / len(tokens), 1),
            "tokens_total"       : sum(tokens),
            "palabras_prom_resp" : round(sum(palabras) / len(palabras), 1),
        }

        print("   MÉTRICAS DE DESEMPEÑO — BLOOM-560m")

        for k, v in stats.items():
            print(f"   {k:<28}: {v}")

        return stats

    def mostrar_conversacion(self):
        if not self.historial:
            print("Sin historial.")
            return

        print("   HISTORIAL — BLOOM-560m")

        for t in self.historial:
            print(f"\n  [Turno {t['turno']}]")
            print(f"  Usuario : {t['usuario']}")
            print(f"  Modelo  : {t['modelo']}")
            print(f"  Tiempo  : {t['tiempo_s']} s  |  Tokens: {t['tokens_generados']}")


    def conversacion_interactiva(self):

        print("  CHAT CON BLOOM-560m (multilingüe — soporta español)")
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
                print(f"BLOOM-560m : {r['respuesta']}")
                print(f"             [ {r['tiempo_respuesta']} s | 🔤 {r['tokens_generados']} tokens]\n")


if __name__ == "__main__":
    bot = BLOOMModel()
    bot.cargar()
    bot.set_idioma("es")
    bot.conversacion_interactiva()
