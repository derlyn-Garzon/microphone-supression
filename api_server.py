import os
import io
import threading
import asyncio
import logging
from flask import Flask, request, jsonify, send_file, render_template
import numpy as np
import scipy.io.wavfile as wavfile
import discord

from noise_suppressor import NoiseSuppressor
from discord_bot import bot, suppressor

# Configurar logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("APIServer")

app = Flask(__name__, template_folder="templates")

# Instancia del loop de asyncio que utilizará el bot de Discord
discord_loop = None

@app.route("/", methods=["GET"])
def serve_index():
    """
    Sirve el archivo frontend Single Page Application (SPA).
    """
    try:
        return render_template("index.html")
    except Exception as e:
        # Fallback si no está el template en su carpeta, lo enviamos directamente
        return send_file("templates/index.html")

@app.route("/api/status", methods=["GET"])
def get_status():
    """
    Obtiene el estado actual de la aplicación, el supresor de ruido y el bot de Discord.
    """
    bot_connected = bot.is_ready()
    voice_connections = []

    if bot_connected:
        for vc in bot.voice_clients:
            voice_connections.append({
                "guild_id": vc.guild.id,
                "guild_name": vc.guild.name,
                "channel_id": vc.channel.id,
                "channel_name": vc.channel.name,
                "is_playing": vc.is_playing()
            })

    return jsonify({
        "status": "online",
        "noise_suppressor": {
            "enabled": suppressor.enabled,
            "stationary": suppressor.stationary,
            "prop_decrease": suppressor.prop_decrease,
            "sr": suppressor.sr,
            "channels": suppressor.channels
        },
        "discord_bot": {
            "online": bot_connected,
            "username": bot.user.name if bot_connected else None,
            "active_connections": voice_connections
        }
    })

@app.route("/api/config", methods=["POST"])
def update_config():
    """
    Actualiza dinámicamente la configuración del supresor de ruido.
    Cuerpo JSON esperado:
    {
        "enabled": true/false,
        "stationary": true/false,
        "prop_decrease": 0.0 - 1.0
    }
    """
    data = request.get_json() or {}

    if "enabled" in data:
        suppressor.enabled = bool(data["enabled"])
    if "stationary" in data:
        suppressor.stationary = bool(data["stationary"])
    if "prop_decrease" in data:
        try:
            suppressor.prop_decrease = float(data["prop_decrease"])
        except ValueError:
            return jsonify({"error": "prop_decrease debe ser un número flotante"}), 400

    return jsonify({
        "message": "Configuración del supresor de ruido actualizada exitosamente",
        "noise_suppressor": {
            "enabled": suppressor.enabled,
            "stationary": suppressor.stationary,
            "prop_decrease": suppressor.prop_decrease
        }
    })

@app.route("/api/suppress", methods=["POST"])
def suppress_audio():
    """
    Endpoint para limpiar ruido de un archivo de audio WAV.
    Soporta la carga de un archivo WAV a través de form-data con el campo 'file'.
    Retorna el archivo WAV limpio sin ruido de fondo.
    """
    if "file" not in request.files:
        return jsonify({"error": "No se proporcionó ningún archivo en el parámetro 'file'"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nombre de archivo vacío"}), 400

    try:
        # Leer el archivo WAV desde memoria
        file_bytes = file.read()
        sr, audio_data = wavfile.read(io.BytesIO(file_bytes))

        # El supresor de ruido espera formato flotante o int16
        # Si el audio es estéreo, procesar cada canal o convertirlo según NoiseSuppressor
        cleaned_data = suppressor.suppress_wav_array(audio_data, sr=sr)

        # Escribir el audio resultante en un buffer WAV en memoria
        output_buffer = io.BytesIO()
        wavfile.write(output_buffer, sr, cleaned_data)
        output_buffer.seek(0)

        return send_file(
            output_buffer,
            mimetype="audio/wav",
            as_attachment=True,
            download_name="cleaned_" + file.filename
        )

    except Exception as e:
        logger.exception("Error al procesar el archivo de audio")
        return jsonify({"error": f"Fallo al procesar el archivo de audio: {str(e)}"}), 500

@app.route("/api/suppress-raw", methods=["POST"])
def suppress_raw_pcm():
    """
    Endpoint de ultra-baja latencia para limpiar fragmentos de audio PCM de 16 bits.
    Acepta bytes crudos de PCM (signed 16-bit, estéreo 48kHz por defecto) y retorna los bytes limpios directamente.
    """
    raw_pcm_data = request.data
    if not raw_pcm_data:
        return jsonify({"error": "No se recibieron bytes de PCM en el cuerpo del request"}), 400

    try:
        cleaned_pcm = suppressor.suppress_pcm_chunk(raw_pcm_data)
        return cleaned_pcm, 200, {"Content-Type": "application/octet-stream"}
    except Exception as e:
        return jsonify({"error": f"Error al procesar PCM crudo: {str(e)}"}), 500


# --- Endpoints de integración con Discord ---

def run_async_coro(coro):
    """Ejecuta una corrutina de forma segura en el loop del bot de Discord."""
    if discord_loop is None or not discord_loop.is_running():
        raise RuntimeError("El bot de Discord no está en ejecución.")
    future = asyncio.run_coroutine_threadsafe(coro, discord_loop)
    return future.result()

@app.route("/api/discord/connect", methods=["POST"])
def discord_connect():
    """
    Ordena al bot de Discord conectarse a un canal de voz específico.
    Cuerpo JSON esperado:
    {
        "guild_id": 123456789,
        "channel_id": 987654321
    }
    """
    if not bot.is_ready():
        return jsonify({"error": "El bot de Discord no está en línea o no ha iniciado sesión."}), 503

    data = request.get_json() or {}
    guild_id = data.get("guild_id")
    channel_id = data.get("channel_id")

    if not channel_id:
        return jsonify({"error": "El parámetro 'channel_id' es obligatorio."}), 400

    async def join_channel_coro():
        # Buscar el canal de voz
        channel = bot.get_channel(int(channel_id))
        if not channel:
            # Si no se encuentra en caché, intentar traerlo
            try:
                channel = await bot.fetch_channel(int(channel_id))
            except Exception:
                pass

        if not channel or not isinstance(channel, discord.VoiceChannel):
            return {"error": "Canal de voz no encontrado o inválido."}, 404

        # Conectarse al canal de voz
        try:
            # Si ya hay una conexión activa en ese servidor, mover el bot
            guild = channel.guild
            existing_vc = discord.utils.get(bot.voice_clients, guild=guild)
            if existing_vc:
                await existing_vc.move_to(channel)
                return {"message": f"Bot movido al canal de voz: {channel.name}"}, 200
            else:
                await channel.connect()
                return {"message": f"Bot conectado exitosamente al canal de voz: {channel.name}"}, 200
        except Exception as e:
            return {"error": f"No se pudo conectar al canal de voz: {str(e)}"}, 500

    try:
        res_data, status_code = run_async_coro(join_channel_coro())
        return jsonify(res_data), status_code
    except Exception as e:
        return jsonify({"error": f"Error de comunicación con Discord: {str(e)}"}), 500

@app.route("/api/discord/disconnect", methods=["POST"])
def discord_disconnect():
    """
    Desconecta el bot del canal de voz en un guild específico.
    Cuerpo JSON esperado:
    {
        "guild_id": 123456789
    }
    """
    if not bot.is_ready():
        return jsonify({"error": "El bot de Discord no está en línea."}), 503

    data = request.get_json() or {}
    guild_id = data.get("guild_id")

    if not guild_id:
        return jsonify({"error": "El parámetro 'guild_id' es obligatorio."}), 400

    async def leave_channel_coro():
        guild = bot.get_guild(int(guild_id))
        if not guild:
            return {"error": f"Servidor (guild) con ID {guild_id} no encontrado."}, 404

        vc = discord.utils.get(bot.voice_clients, guild=guild)
        if not vc:
            return {"error": "El bot no está conectado a ningún canal de voz en este servidor."}, 400

        await vc.disconnect()
        return {"message": "Bot desconectado exitosamente del canal de voz."}, 200

    try:
        res_data, status_code = run_async_coro(leave_channel_coro())
        return jsonify(res_data), status_code
    except Exception as e:
        return jsonify({"error": f"Error de comunicación con Discord: {str(e)}"}), 500


@app.route("/api/discord/stream", methods=["POST"])
def discord_stream():
    """
    Inicia la transmisión de un audio simulado con o sin ruido de fondo en el canal actual.
    Cuerpo JSON esperado:
    {
        "guild_id": 123456789,
        "noise": "on" / "off"
    }
    """
    if not bot.is_ready():
        return jsonify({"error": "El bot de Discord no está en línea."}), 503

    data = request.get_json() or {}
    guild_id = data.get("guild_id")
    noise = data.get("noise", "on")

    if not guild_id:
        return jsonify({"error": "El parámetro 'guild_id' es obligatorio."}), 400

    async def stream_audio_coro():
        from discord_bot import SimulatedMicrophoneSource, NoiseSuppressedAudioSource

        guild = bot.get_guild(int(guild_id))
        if not guild:
            return {"error": f"Servidor con ID {guild_id} no encontrado."}, 404

        vc = discord.utils.get(bot.voice_clients, guild=guild)
        if not vc:
            return {"error": "El bot debe estar conectado a un canal de voz antes de transmitir audio."}, 400

        if vc.is_playing():
            vc.stop()

        add_noise = noise.lower() == "on"
        base_source = SimulatedMicrophoneSource(duration_sec=300.0, add_noise=add_noise)
        clean_source = NoiseSuppressedAudioSource(base_source, suppressor)

        vc.play(clean_source)
        return {
            "message": f"Transmisión iniciada en {vc.channel.name}",
            "noise_simulated": add_noise,
            "noise_suppressed": suppressor.enabled
        }, 200

    try:
        res_data, status_code = run_async_coro(stream_audio_coro())
        return jsonify(res_data), status_code
    except Exception as e:
        return jsonify({"error": f"Error al iniciar la transmisión: {str(e)}"}), 500


# --- Lanzamiento y ejecución concurrente ---

def start_discord_bot(token):
    """Ejecuta el bot de Discord dentro del bucle de eventos actual."""
    global discord_loop
    discord_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(discord_loop)

    # Asignar explícitamente el loop al bot si la versión lo requiere
    bot.loop = discord_loop

    logger.info("Iniciando bot de Discord...")
    try:
        discord_loop.run_until_complete(bot.start(token))
    except Exception as e:
        logger.error(f"Error al arrancar el bot de Discord: {e}")
    finally:
        discord_loop.close()

if __name__ == "__main__":
    # Buscar token de Discord en el entorno
    token = os.environ.get("DISCORD_TOKEN")

    if token:
        # Ejecutar el bot de Discord en un hilo de fondo secundario
        bot_thread = threading.Thread(target=start_discord_bot, args=(token,), daemon=True)
        bot_thread.start()
        logger.info("El hilo del bot de Discord ha sido iniciado en segundo plano.")
    else:
        logger.warning("DISCORD_TOKEN no configurado en las variables de entorno.")
        logger.warning("El bot de Discord no se iniciará, pero los servicios de la API REST de supresión de ruido directo siguen disponibles.")

    # Ejecutar servidor Flask en el hilo principal
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Iniciando API REST de Supresión de Ruido en el puerto {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
