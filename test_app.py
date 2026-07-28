import unittest
import io
import json
import numpy as np
import scipy.io.wavfile as wavfile
from noise_suppressor import NoiseSuppressor
from api_server import app

class TestNoiseReductionApp(unittest.TestCase):
    def setUp(self):
        # Crear un cliente de pruebas para Flask
        self.app = app.test_client()
        self.app.testing = True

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

    def test_error_logging_with_instructions(self):
        """Verifica que al ocurrir un error se guarde el log en api_error_log.txt."""
        import os
        from unittest.mock import patch

        log_file = "api_error_log.txt"
        if os.path.exists(log_file):
            os.remove(log_file)

        from noise_suppressor import save_error_log_with_instructions

        # Guardar un error simulado
        try:
            raise ValueError("Error simulado de prueba")
        except ValueError as e:
            save_error_log_with_instructions("Prueba Unitaria", e)

        self.assertTrue(os.path.exists(log_file))
        with open(log_file, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("Prueba Unitaria", content)
        self.assertIn("ValueError: Error simulado de prueba", content)
        self.assertIn("pip install noisereduce discord.py pynacl davey flask requests numpy scipy soundfile librosa", content)

        # Eliminar el archivo de log creado en la prueba
        if os.path.exists(log_file):
            os.remove(log_file)

if __name__ == "__main__":
    unittest.main()
