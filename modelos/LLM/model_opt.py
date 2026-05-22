import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time


class OPTModel:


    MODEL_NAME = "facebook/opt-1.3b"
    MAX_PROMPT_TOKENS = 800
    MAX_TURNOS_HISTORIAL = 4

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.conversacion = []
        self.historial = []
        self.tiempo_carga = 0.0


    def cargar(self):
        print(f"[OPT-1.3B] Cargando '{self.MODEL_NAME}'...")
        print("[OPT-1.3B] Primera ejecución: descarga ~2.6 GB de HuggingFace.")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        self.tiempo_carga = time.time() - t0
        print(f"[OPT-1.3B] Modelo listo en {self.tiempo_carga:.2f} s\n")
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
                repetition_penalty=1.3,   # penaliza repetir las mismas frases
                no_repeat_ngram_size=3,   # impide repetir secuencias de 3 tokens exactas
            )

        # OPT suele incluir el prompt en la salida — extraemos solo lo nuevo
        nuevos_tokens = output[0][len_prompt:]
        respuesta = self.tokenizer.decode(nuevos_tokens, skip_special_tokens=True).strip()

        # Cortar si el modelo empieza a simular al usuario o a sí mismo
        for corte in ["Human:", "AI:", "\nHuman", "\nAI"]:
            if corte in respuesta:
                respuesta = respuesta.split(corte)[0].strip()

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


    def reiniciar(self):
        self.conversacion = []
        self.historial = []
        print("[OPT-1.3B] Conversación reiniciada.\n")

    def metricas(self) -> dict:
        if not self.historial:
            print("Sin historial.")
            return {}
        tiempos  = [t["tiempo_s"] for t in self.historial]
        tokens   = [t["tokens_generados"] for t in self.historial]
        palabras = [len(t["modelo"].split()) for t in self.historial]
        stats = {
            "modelo"             : self.MODEL_NAME,
            "turnos"             : len(self.historial),
            "tiempo_carga_s"     : round(self.tiempo_carga, 2),
            "tiempo_prom_resp_s" : round(sum(tiempos) / len(tiempos), 3),
            "tiempo_total_s"     : round(sum(tiempos), 3),
            "tokens_prom"        : round(sum(tokens) / len(tokens), 1),
            "tokens_total"       : sum(tokens),
            "palabras_prom_resp" : round(sum(palabras) / len(palabras), 1),
        }

        print("   MÉTRICAS DE DESEMPEÑO — OPT-1.3B")

        for k, v in stats.items():
            print(f"   {k:<28}: {v}")

        return stats

    def mostrar_conversacion(self):
        if not self.historial:
            print("Sin historial.")
            return

        print("   HISTORIAL — OPT-1.3B")

        for t in self.historial:
            print(f"\n  [Turno {t['turno']}]")
            print(f"  Usuario : {t['usuario']}")
            print(f"  Modelo  : {t['modelo']}")
            print(f"  Tiempo  : {t['tiempo_s']} s  |  Tokens: {t['tokens_generados']}")


    def conversacion_interactiva(self):

        print("  CHAT CON Meta OPT-1.3B")
        print("  Comandos: salir | reiniciar | metricas | historial")

        while True:
            try:
                entrada = input("Tú     : ").strip()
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
                print(f"OPT-1.3B: {r['respuesta']}")
                print(f"          [ {r['tiempo_respuesta']} s |  {r['tokens_generados']} tokens]\n")


if __name__ == "__main__":
    bot = OPTModel()
    bot.cargar()
    bot.conversacion_interactiva()