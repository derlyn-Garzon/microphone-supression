import numpy as np
import noisereduce as nr

class NoiseSuppressor:
    def __init__(self, sr=48000, channels=2, stationary=True, prop_decrease=1.0, enabled=True):
        """
        Clase para suprimir el ruido ambiental de señales de audio.

        :param sr: Frecuencia de muestreo (default: 48000 Hz, usado por Discord)
        :param channels: Cantidad de canales (default: 2, estéreo)
        :param stationary: True para ruido estacionario (ej. ventiladores, zumbidos),
                           False para ruido no estacionario (ej. sonidos de fondo cambiantes)
        :param prop_decrease: Proporción en la que se reduce el ruido (0.0 a 1.0)
        :param enabled: Determina si la supresión de ruido está activa o no
        """
        self.sr = sr
        self.channels = channels
        self.stationary = stationary
        self.prop_decrease = prop_decrease
        self.enabled = enabled

        # Buffer de historial para mantener contexto temporal en flujos de audio streaming.
        # La reducción de ruido mediante compuerta espectral (spectral gating) requiere de
        # suficientes muestras para realizar la transformada rápida de Fourier (FFT) adecuadamente.
        self.history_buffer = np.zeros((0,), dtype=np.float32)
        # Mantendremos 1 segundo de historial para que el análisis de ruido sea preciso
        self.history_size = sr * 1

    def reset(self):
        """Reinicia el buffer de historial de audio."""
        self.history_buffer = np.zeros((0,), dtype=np.float32)

    def suppress_pcm_chunk(self, pcm_data: bytes) -> bytes:
        """
        Suprime el ruido de un fragmento de audio en formato PCM crudo de 16 bits firmado.

        :param pcm_data: Bytes de PCM de 16 bits (signed int16)
        :return: Bytes de PCM de 16 bits filtrados
        """
        if not self.enabled or not pcm_data:
            return pcm_data

        # Convertir bytes a un array de numpy int16
        data_int16 = np.frombuffer(pcm_data, dtype=np.int16)

        if len(data_int16) == 0:
            return pcm_data

        # Si es estéreo, procesamos convirtiéndolo temporalmente a mono
        if self.channels == 2:
            # Formatear a (N, 2)
            data_stereo = data_int16.reshape(-1, 2)
            # Promediar canales para pasar a mono, normalizando a float32 [-1.0, 1.0]
            data_mono = data_stereo.mean(axis=1).astype(np.float32) / 32768.0
        else:
            data_mono = data_int16.astype(np.float32) / 32768.0

        # Concatenar con el historial acumulado
        combined = np.concatenate([self.history_buffer, data_mono])

        # Mantener el buffer dentro de los límites
        if len(combined) > self.history_size:
            self.history_buffer = combined[-self.history_size:]
        else:
            self.history_buffer = combined

        # Elegir un tamaño FFT apropiado según la cantidad de muestras acumuladas
        n_fft = 512 if len(combined) < 1024 else 1024

        try:
            # Ejecutar reducción de ruido
            reduced_combined = nr.reduce_noise(
                y=combined,
                sr=self.sr,
                stationary=self.stationary,
                prop_decrease=self.prop_decrease,
                n_fft=n_fft
            )
            # Extraer solo la porción correspondiente al fragmento de audio nuevo
            reduced_chunk = reduced_combined[-len(data_mono):]
        except Exception:
            # Si ocurre algún fallo matemático por falta de muestras, devolver el original
            reduced_chunk = data_mono

        # Re-escalar a int16 con clipping de seguridad
        reduced_chunk_int16 = np.clip(reduced_chunk * 32768.0, -32768.0, 32767.0).astype(np.int16)

        # Si el formato original es estéreo, duplicamos el canal mono limpio para mantener balance
        if self.channels == 2:
            stereo_clean = np.column_stack((reduced_chunk_int16, reduced_chunk_int16)).flatten()
            return stereo_clean.tobytes()
        else:
            return reduced_chunk_int16.tobytes()

    def suppress_wav_array(self, wav_data: np.ndarray, sr: int = None) -> np.ndarray:
        """
        Suprime el ruido de un array numpy completo (por ejemplo, cargado de un archivo WAV).

        :param wav_data: Array de audio (unidimensional o bidimensional)
        :param sr: Frecuencia de muestreo (opcional)
        :return: Array de audio limpio
        """
        if not self.enabled:
            return wav_data

        sample_rate = sr if sr is not None else self.sr
        try:
            return nr.reduce_noise(
                y=wav_data,
                sr=sample_rate,
                stationary=self.stationary,
                prop_decrease=self.prop_decrease
            )
        except Exception:
            return wav_data
