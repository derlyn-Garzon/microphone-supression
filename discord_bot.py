import asyncio
import logging
import discord
from discord.ext import commands
from noise_suppressor import NoiseSuppressor

# Configurar logs
logger = logging.getLogger("DiscordBot")
logging.basicConfig(level=logging.INFO)

class NoiseSuppressedAudioSource(discord.AudioSource):
    """
    Wrapper de AudioSource de discord.py que intercepta el flujo de audio PCM,
    aplica reducción de ruido en tiempo real y entrega el flujo filtrado a Discord.
    """
    def __init__(self, original_source: discord.AudioSource, suppressor: NoiseSuppressor):
        self.original = original_source
        self.suppressor = suppressor

    def read(self) -> bytes:
        # discord.py espera fragmentos de 20ms de audio PCM estéreo de 16 bits y 48 kHz
        # Esto equivale a 3840 bytes por fragmento.
        raw_chunk = self.original.read()
        if not raw_chunk:
            return b""

        # Procesar y suprimir el ruido del fragmento
        return self.suppressor.suppress_pcm_chunk(raw_chunk)

    def is_opus(self) -> bool:
        return False

    def cleanup(self):
        if self.original:
            self.original.cleanup()


class SimulatedMicrophoneSource(discord.AudioSource):
    """
    Un AudioSource que simula un micrófono local generando una señal de "voz" (seno de 440Hz)
    mezclado con ruido blanco de alta frecuencia.
    Sirve para realizar pruebas sin depender de hardware físico de audio o de ffmpeg.
    """
    def __init__(self, duration_sec: float = 60.0, sample_rate: int = 48000, add_noise: bool = True):
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec
        self.add_noise = add_noise
        self.total_samples = int(duration_sec * sample_rate)
        self.current_sample = 0

    def read(self) -> bytes:
        # 20ms de audio -> 48000 * 0.02 = 960 muestras por canal
        samples_per_frame = int(self.sample_rate * 0.02)

        if self.current_sample >= self.total_samples:
            return b""

        # Ajustar si nos pasamos del final
        actual_samples = min(samples_per_frame, self.total_samples - self.current_sample)
        if actual_samples <= 0:
            return b""

        # Tiempos de las muestras
        t = (self.current_sample + np_range(actual_samples)) / self.sample_rate
        self.current_sample += actual_samples

        # Señal de "Voz" (Tono puro a 440 Hz)
        voice_signal = 0.5 * sin_wave(2 * 3.14159 * 440 * t)

        # Ruido de alta frecuencia / Ruido ambiente simulado
        if self.add_noise:
            # Ruido blanco constante
            noise_signal = 0.25 * noise_wave(actual_samples)
            combined_signal = voice_signal + noise_signal
        else:
            combined_signal = voice_signal

        # Escalar a int16 [-32768, 32767]
        combined_signal = np_clip(combined_signal * 32768.0, -32768.0, 32767.0).astype(int16_type())

        # Duplicar canales para crear flujo estéreo (N, 2)
        stereo_signal = byte_stereo(combined_signal)
        return stereo_signal

    def is_opus(self) -> bool:
        return False

# Funciones de utilidad numpy para evitar importar numpy completo si no se desea,
# pero aquí usamos numpy ya que lo tenemos instalado.
def np_range(n):
    import numpy as np
    return np.arange(n)

def sin_wave(phase):
    import numpy as np
    return np.sin(phase)

def noise_wave(size):
    import numpy as np
    return np.random.normal(0, 1.0, size)

def np_clip(arr, min_val, max_val):
    import numpy as np
    return np.clip(arr, min_val, max_val)

def int16_type():
    import numpy as np
    return np.int16

def byte_stereo(arr):
    import numpy as np
    return np.column_stack((arr, arr)).flatten().tobytes()


# Inicializar Bot de Discord
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

# Instancia global del supresor de ruido
suppressor = NoiseSuppressor(sr=48000, channels=2)

@bot.event
async def on_ready():
    logger.info(f"Bot de Discord listo. Conectado como: {bot.user.name} ({bot.user.id})")

@bot.command(name="join")
async def join_vc(ctx):
    """El bot se une al canal de voz del usuario."""
    if ctx.author.voice:
        channel = ctx.author.voice.channel
        await channel.connect()
        await ctx.send(f"Conectado a {channel.name}")
    else:
        await ctx.send("¡Debes estar conectado a un canal de voz primero!")

@bot.command(name="leave")
async def leave_vc(ctx):
    """El bot se desconecta del canal de voz."""
    if ctx.voice_client:
        await ctx.voice_client.disconnect()
        await ctx.send("Desconectado del canal de voz.")
    else:
        await ctx.send("No estoy en ningún canal de voz.")

@bot.command(name="stream_simulated")
async def stream_simulated(ctx, noise_enabled: str = "on"):
    """
    Inicia la simulación de micrófono (reproduce un tono con ruido ambiente).
    Permite probar el funcionamiento de la supresión de ruido.
    `noise_enabled` puede ser 'on' u 'off'.
    """
    if not ctx.voice_client:
        await ctx.invoke(join_vc)

    if not ctx.voice_client:
        return

    add_noise = noise_enabled.lower() == "on"

    # Detener reproducción previa si existe
    if ctx.voice_client.is_playing():
        ctx.voice_client.stop()

    # Fuente base simulada
    base_source = SimulatedMicrophoneSource(duration_sec=120.0, add_noise=add_noise)
    # Envolver en el supresor de ruido
    clean_source = NoiseSuppressedAudioSource(base_source, suppressor)

    ctx.voice_client.play(clean_source)
    status_msg = "activada" if suppressor.enabled else "desactivada"
    noise_msg = "con ruido de fondo simulado" if add_noise else "sin ruido de fondo"
    await ctx.send(f"Transmitiendo audio simulado ({noise_msg}). Supresión de ruido: **{status_msg}**.")

@bot.command(name="toggle_suppression")
async def toggle_suppression(ctx):
    """Activa o desactiva la supresión de ruido en tiempo real."""
    suppressor.enabled = not suppressor.enabled
    estado = "activada" if suppressor.enabled else "desactivada"
    await ctx.send(f"La supresión de ruido ambiental ha sido **{estado}**.")
