
import torch
from transformers import BlenderbotForConditionalGeneration, BlenderbotTokenizer
import time


class BlenderBotModel:


    MODEL_NAME = "facebook/blenderbot-1B-distill"
    MAX_CONTEXT_TOKENS = 128  # límite del modelo para el contexto
    MAX_TURNOS_HISTORIAL = 3

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.historial_texto = []   # turnos previos para contexto
        self.historial = []         # métricas
        self.tiempo_carga = 0.0


    def cargar(self):
        print(f"[BlenderBot] Cargando '{self.MODEL_NAME}'...")
        print("[BlenderBot] Primera ejecución: descarga ~1.9 GB de HuggingFace.")
        t0 = time.time()
        self.tokenizer = BlenderbotTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = BlenderbotForConditionalGeneration.from_pretrained(self.MODEL_NAME)
        # El generation_config descargado de HuggingFace trae max_new_tokens y max_length
        # simultáneamente, lo que genera el warning de conflicto. Los limpiamos aquí
        # para que el control de longitud quede exclusivamente en cada llamada a generate().
        self.model.generation_config.max_new_tokens = None
        self.model.generation_config.max_length = None
        self.model.eval()
        self.tiempo_carga = time.time() - t0
        print(f"[BlenderBot] Modelo listo en {self.tiempo_carga:.2f} s\n")
        return self.tiempo_carga


    def _construir_contexto(self, mensaje: str) -> str:
        turnos = self.historial_texto[-self.MAX_TURNOS_HISTORIAL:]
        contexto_prev = "  ".join(turnos) if turnos else ""

        if contexto_prev:
            return contexto_prev + "  " + mensaje
        return mensaje


    def responder(
        self,
        mensaje: str,
        max_length_salida: int = 128,
        num_beams: int = 1,
        temperatura: float = 0.7,
    ) -> dict:

        if self.model is None:
            raise RuntimeError("Llama a cargar() primero.")

        t0 = time.time()

        # Construir contexto con historial
        contexto = self._construir_contexto(mensaje)

        # Tokenizar el contexto — este es el input del ENCODER
        inputs = self.tokenizer(
            contexto,
            return_tensors="pt",
            truncation=True,
            max_length=self.MAX_CONTEXT_TOKENS,
        )

        # Generar respuesta con el DECODER (Seq2Seq)
        # max_length aquí controla la longitud de la salida del decoder,
        # NO de input+output combinados como en decoder-only.
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=max_length_salida,   # fix: Seq2Seq usa max_length en el decoder
                num_beams=num_beams,
                do_sample=(num_beams == 1),
                temperature=temperatura if num_beams == 1 else 1.0,
            )

        # Decodificar la respuesta generada por el decoder
        respuesta = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        tiempo = time.time() - t0
        tokens_gen = int(output_ids.shape[-1])

        # Agregar al historial de contexto (usuario y bot intercalados)
        self.historial_texto.append(mensaje)
        self.historial_texto.append(respuesta)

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
        self.historial_texto = []
        self.historial = []
        print("[BlenderBot] Conversación reiniciada.\n")

    def metricas(self) -> dict:
        if not self.historial:
            print("Sin historial.")
            return {}
        tiempos  = [t["tiempo_s"] for t in self.historial]
        tokens   = [t["tokens_generados"] for t in self.historial]
        palabras = [len(t["modelo"].split()) for t in self.historial]
        stats = {
            "modelo"             : self.MODEL_NAME,
            "arquitectura"       : "Encoder-Decoder (Seq2Seq)",
            "turnos"             : len(self.historial),
            "tiempo_carga_s"     : round(self.tiempo_carga, 2),
            "tiempo_prom_resp_s" : round(sum(tiempos) / len(tiempos), 3),
            "tiempo_total_s"     : round(sum(tiempos), 3),
            "tokens_prom"        : round(sum(tokens) / len(tokens), 1),
            "tokens_total"       : sum(tokens),
            "palabras_prom_resp" : round(sum(palabras) / len(palabras), 1),
        }

        print("   MÉTRICAS DE DESEMPEÑO — BlenderBot-1B")

        for k, v in stats.items():
            print(f"   {k:<28}: {v}")

        return stats

    def mostrar_conversacion(self):
        if not self.historial:
            print("Sin historial.")
            return

        print("   HISTORIAL — BlenderBot-1B-distill")

        for t in self.historial:
            print(f"\n  [Turno {t['turno']}]")
            print(f"  Usuario : {t['usuario']}")
            print(f"  Modelo  : {t['modelo']}")
            print(f"  Tiempo  : {t['tiempo_s']} s  |  Tokens: {t['tokens_generados']}")
        print("=" * 52 + "\n")

    def conversacion_interactiva(self):

        print("  CHAT CON BlenderBot-1B (Seq2Seq — open-domain)")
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
                print(f"BlenderBot  : {r['respuesta']}")
                print(f"              [{r['tiempo_respuesta']} s |  {r['tokens_generados']} tokens]\n")


if __name__ == "__main__":
    bot = BlenderBotModel()
    bot.cargar()
    bot.conversacion_interactiva()