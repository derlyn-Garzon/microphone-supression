import unittest
import io
import json
import os
import numpy as np
import scipy.io.wavfile as wavfile
from noise_suppressor import NoiseSuppressor
from api_server import app, LOG_FILE

class TestNoiseReductionApp(unittest.TestCase):
    def setUp(self):
        # Crear un cliente de pruebas para Flask
        self.app = app.test_client()
        self.app.testing = True

        # Limpiar logs antes de correr cada test
        if os.path.exists(LOG_FILE):
            try:
                os.remove(LOG_FILE)
            except Exception:
                pass

    def tearDown(self):
        # Limpiar logs de prueba
        if os.path.exists(LOG_FILE):
            try:
                os.remove(LOG_FILE)
            except Exception:
                pass

    def test_noise_suppressor_pcm_bytes_length(self):
        """
        Verifica que el procesador PCM retorne exactamente la misma cantidad de bytes recibidos
        (ya que la trama estéreo de 16 bits debe mantener su formato intacto).
        """
        suppressor = NoiseSuppressor(sr=48000, channels=2, enabled=True)
        # Generar 20ms de audio estéreo 16-bit (3840 muestras de 2 bytes c/u = 7680 bytes)
        input_samples = 3840
        raw_input = np.random.randint(-1000, 1000, input_samples, dtype=np.int16).tobytes()

        self.assertEqual(len(raw_input), 7680)

        raw_output = suppressor.suppress_pcm_chunk(raw_input)
        self.assertEqual(len(raw_output), len(raw_input))

    def test_noise_suppressor_reduction_effect(self):
        """
        Verifica que el supresor efectivamente reduzca la amplitud/energía de una señal que contiene ruido blanco puro.
        """
        suppressor = NoiseSuppressor(sr=16000, channels=1, enabled=True)
        # Generar un ruido blanco de alta energía
        noise = np.random.normal(0, 0.5, 8000).astype(np.float32)
        noise_int16 = (noise * 32768.0).astype(np.int16).tobytes()

        # Procesar varias veces para que el buffer de historial se estabilice y estime el ruido
        processed = b""
        chunk_size = 1000 # bytes
        for i in range(0, len(noise_int16), chunk_size):
            chunk = noise_int16[i:i+chunk_size]
            processed += suppressor.suppress_pcm_chunk(chunk)

        # Convertir señal procesada a array
        processed_array = np.frombuffer(processed, dtype=np.int16)
        original_array = np.frombuffer(noise_int16, dtype=np.int16)

        # Calcular Root-Mean-Square (RMS) para medir la energía/amplitud
        original_rms = np.sqrt(np.mean(original_array.astype(np.float64)**2))
        processed_rms = np.sqrt(np.mean(processed_array.astype(np.float64)**2))

        # La señal procesada debe tener sustancialmente menor energía (ruido atenuado)
        self.assertLess(processed_rms, original_rms)
        print(f"Energía Original (RMS): {original_rms:.2f} | Energía Filtrada (RMS): {processed_rms:.2f}")

    def test_api_status(self):
        """Verifica que el endpoint de estado retorne 200 y contenga la configuración."""
        response = self.app.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("status", data)
        self.assertIn("noise_suppressor", data)
        self.assertIn("discord_bot", data)

    def test_api_config(self):
        """Verifica que se pueda actualizar la configuración del supresor de ruido vía API."""
        payload = {
            "enabled": False,
            "stationary": False,
            "prop_decrease": 0.75
        }
        response = self.app.post(
            "/api/config",
            data=json.dumps(payload),
            content_type="application/json"
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertFalse(data["noise_suppressor"]["enabled"])
        self.assertFalse(data["noise_suppressor"]["stationary"])
        self.assertEqual(data["noise_suppressor"]["prop_decrease"], 0.75)

        # Restaurar configuración original
        self.app.post(
            "/api/config",
            data=json.dumps({"enabled": True, "stationary": True, "prop_decrease": 1.0}),
            content_type="application/json"
        )

    def test_api_suppress_raw_pcm(self):
        """Verifica el endpoint de supresión directa de PCM crudo."""
        # 1000 bytes de PCM
        raw_pcm = np.random.randint(-100, 100, 500, dtype=np.int16).tobytes()
        response = self.app.post(
            "/api/suppress-raw",
            data=raw_pcm,
            content_type="application/octet-stream"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.data), len(raw_pcm))

    def test_api_suppress_wav_file(self):
        """Verifica el endpoint de supresión de archivos WAV."""
        # Crear un archivo WAV simulado en memoria
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        # Voz de 440Hz + mucho ruido blanco
        voice = 0.5 * np.sin(2 * np.pi * 440 * t)
        noise = 0.25 * np.random.normal(0, 1.0, sr)
        noisy_signal = (voice + noise)
        noisy_signal_int16 = np.clip(noisy_signal * 32768.0, -32768, 32767).astype(np.int16)

        wav_buffer = io.BytesIO()
        wavfile.write(wav_buffer, sr, noisy_signal_int16)
        wav_buffer.seek(0)

        # Hacer POST a /api/suppress con el archivo WAV
        response = self.app.post(
            "/api/suppress",
            data={"file": (wav_buffer, "test_noisy_audio.wav")},
            content_type="multipart/form-data"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "audio/wav")

        # Leer el WAV de retorno y comprobar que tenga la misma frecuencia de muestreo
        output_buffer = io.BytesIO(response.data)
        out_sr, out_data = wavfile.read(output_buffer)
        self.assertEqual(out_sr, sr)
        self.assertEqual(len(out_data), len(noisy_signal_int16))

    def test_api_index_html(self):
        """Verifica que la ruta raíz sirve el HTML del frontend con código 200."""
        response = self.app.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"DeNoise Gateway", response.data)
        self.assertIn(b"Grabar Audio Directamente desde la App", response.data)
        self.assertIn(b"record-btn", response.data)
        self.assertIn(b"download-orig-btn", response.data)
        self.assertIn(b"download-clean-btn", response.data)

    def test_error_handling_and_logging_with_solutions(self):
        """
        Verifica que al provocar un error el manejador global
        lo capture, lo guarde en LOG_FILE con su correspondiente
        solución recomendada y esté accesible a través de /api/logs.
        """
        # Simular ValueError
        payload = {"error_type": "value_error"}
        response = self.app.post(
            "/api/test-error",
            data=json.dumps(payload),
            content_type="application/json"
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertEqual(data["exception_type"], "ValueError")

        # Recuperar logs
        logs_response = self.app.get("/api/logs")
        self.assertEqual(logs_response.status_code, 200)
        logs = json.loads(logs_response.data)
        self.assertGreater(len(logs), 0)

        last_log = logs[-1]
        self.assertEqual(last_log["exception_type"], "ValueError")
        self.assertIn("Solución: Verifique que todos los campos", last_log["solution"])

        # Verificar limpieza de logs
        clear_response = self.app.get("/api/logs?clear=true")
        self.assertEqual(clear_response.status_code, 200)
        self.assertEqual(json.loads(clear_response.data), [])

    def test_log_client_error_endpoint(self):
        """
        Verifica que el endpoint /api/log-client-error registre correctamente
        los errores generados en el lado del cliente (como Failed to fetch).
        """
        payload = {
            "error": "TypeError: Failed to fetch",
            "type": "Failed to fetch",
            "context": "test recording upload"
        }
        response = self.app.post(
            "/api/log-client-error",
            data=json.dumps(payload),
            content_type="application/json"
        )
        self.assertEqual(response.status_code, 200)

        # Consultar logs para validar el mapeo y la solución
        logs_response = self.app.get("/api/logs")
        self.assertEqual(logs_response.status_code, 200)
        logs = json.loads(logs_response.data)
        self.assertGreater(len(logs), 0)

        last_log = logs[-1]
        self.assertEqual(last_log["exception_type"], "Failed to fetch")
        self.assertIn("El navegador no pudo conectarse con la API", last_log["solution"])

    def test_api_suppress_corrupt_wav(self):
        """
        Verifica que subir un archivo que no es un WAV válido a /api/suppress
        retorne un error HTTP 400 limpio con un mensaje descriptivo en lugar de un error 500.
        """
        corrupt_bytes = b"NOT_A_WAV_FILE_DATA_AT_ALL"
        response = self.app.post(
            "/api/suppress",
            data={"file": (io.BytesIO(corrupt_bytes), "corrupt_audio.wav")},
            content_type="multipart/form-data"
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)
        self.assertIn("no es un WAV válido", data["error"])

if __name__ == "__main__":
    unittest.main()
