import numpy as np
import traceback
import os

try:
    import noisereduce as nr
except ImportError:
    nr = None

def save_error_log_with_instructions(error_context: str, exception_obj: Exception):
    """
    Guarda un registro detallado del error junto con instrucciones de instalación
    y resolución de problemas en el archivo 'api_error_log.txt'.
    """
    log_path = "api_error_log.txt"
    tb_str = "".join(traceback.format_exception(type(exception_obj), exception_obj, exception_obj.__traceback__))

    instructions = f"""================================================================================
REGISTRO DE ERROR Y GUÍA DE INSTALACIÓN / RESOLUCIÓN DE PROBLEMAS
================================================================================
Fecha/Contexto: {error_context}
Error Detectado: {type(exception_obj).__name__}: {str(exception_obj)}

--- DETALLE DEL TRACEBACK ---
{tb_str}

--- INSTRUCCIONES DE INSTALACIÓN Y RESOLUCIÓN DE ERRORES ---

Si experimentas problemas de importación (ModuleNotFoundError) o errores durante
la ejecución del código, sigue detenidamente los pasos indicados a continuación.

1. REQUISITOS DEL ENTORNO DE PYTHON:
   - Se recomienda utilizar Python 3.10, 3.11 o 3.12.
   - Es altamente aconsejable usar un entorno virtual (venv o conda) para evitar
     conflictos con otras librerías del sistema.
     Crear entorno virtual:
       python -m venv venv
     Activar entorno virtual:
       En Linux/macOS: source venv/bin/activate
       En Windows (PowerShell): .\\venv\\Scripts\\Activate.ps1
       En Windows (CMD): venv\\Scripts\\activate.bat

2. INSTALACIÓN DE DEPENDENCIAS REQUERIDAS:
   Asegúrate de ejecutar la instalación de todas las dependencias críticas mediante pip:

   pip install noisereduce discord.py pynacl davey flask requests numpy scipy soundfile librosa

3. ERRORES COMUNES Y SOLUCIONES:

   A) ModuleNotFoundError: No module named 'noisereduce' o similar
      - Causa: La librería no está instalada en el entorno actual de ejecución.
      - Solución: Verifica que el entorno virtual esté activo (`(venv)` al inicio de tu terminal)
        y vuelve a ejecutar el comando de instalación. Si usas VS Code u otro IDE, asegúrate
        de haber seleccionado el intérprete de Python correcto correspondiente al entorno virtual.

   B) Errores relacionados con 'pynacl' (PyNaCl) o 'davey' al conectar a Discord
      - Causa: En algunas plataformas (especialmente Windows sin herramientas de compilación de C++),
        las librerías que requieren compilación en C como PyNaCl pueden fallar durante 'pip install'.
      - Solución:
        - En Windows: Instala las "Herramientas de compilación de C++ para Visual Studio" (Build Tools).
        - En Linux (Debian/Ubuntu): Instala las herramientas de desarrollo básicas ejecutando:
          sudo apt-get install build-essential python3-dev
        - O bien, intenta instalar ruedas (wheels) precompiladas:
          pip install --only-binary :all: pynacl

   C) Errores con la carga de archivos de audio (libsndfile / soundfile)
      - Causa: 'soundfile' depende de la biblioteca del sistema 'libsndfile'. En algunos sistemas
        Linux o entornos dockerizados mínimos, esta biblioteca de sistema no se incluye de forma nativa.
      - Solución:
        - En Debian/Ubuntu: sudo apt-get install libsndfile1
        - En macOS (Homebrew): brew install libsndfile

   D) Error al ejecutar las pruebas automatizadas
      - Comando correcto: python -m unittest test_app.py
      - Si las pruebas no pasan debido a discrepancias matemáticas, verifica que la señal PCM de
        entrada no esté vacía y que cumpla con los 16-bits signed estéreo a 48kHz nativos de Discord.

4. COMPROBACIÓN DE SALUD (HEALTH CHECK):
   Puedes iniciar únicamente la API de supresión de ruido (sin el bot de Discord) para verificar
   que Flask y el motor de procesamiento 'noisereduce' funcionen de forma aislada corriendo:
     python api_server.py
   Y luego enviando un GET a http://localhost:5000/api/status.
================================================================================
"""
    try:
        # Escribir o añadir al archivo de logs
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(instructions + "\n")
    except Exception as e:
        print(f"No se pudo escribir en el archivo de log: {e}")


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
            if nr is None:
                raise ImportError("La librería 'noisereduce' no está importada.")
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
        except Exception as e:
            # Guardar log con instrucciones de instalación en caso de error
            save_error_log_with_instructions("suppress_pcm_chunk en NoiseSuppressor", e)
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
            if nr is None:
                raise ImportError("La librería 'noisereduce' no está importada.")
            return nr.reduce_noise(
                y=wav_data,
                sr=sample_rate,
                stationary=self.stationary,
                prop_decrease=self.prop_decrease
            )
        except Exception as e:
            save_error_log_with_instructions("suppress_wav_array en NoiseSuppressor", e)
            return wav_data
