import os
import io
import json
import datetime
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

app = Flask(__name__)

# Archivo de logs con errores y soluciones
LOG_FILE = "error_solutions.log"

# Mapeo detallado de excepciones y sus soluciones
ERROR_SOLUTIONS_MAP = {
    "ValueError": (
        "Se detectó un valor con tipo o rango incorrecto. "
        "Solución: Verifique que todos los campos enviados en el request sean del formato esperado. "
        "Por ejemplo, 'prop_decrease' debe ser un número flotante válido entre 0.0 y 1.0."
    ),
    "KeyError": (
        "Falta un parámetro o clave obligatoria en el cuerpo de la petición. "
        "Solución: Revise la estructura JSON o del formulario enviado. Asegúrese de incluir todas "
        "las claves necesarias indicadas en la documentación de la API (ej. 'guild_id', 'channel_id')."
    ),
    "FileNotFoundError": (
        "No se pudo encontrar el archivo especificado en la ruta provista. "
        "Solución: Verifique que el archivo exista antes de intentar abrirlo, "
        "o que la ruta/nombre del archivo enviado en el parámetro sea el correcto."
    ),
    "RuntimeError": (
        "Ocurrió un error en tiempo de ejecución del bot de Discord o el loop de asyncio. "
        "Solución: Asegúrese de que el Bot de Discord esté en ejecución configurando correctamente "
        "la variable de entorno DISCORD_TOKEN. El bot debe iniciarse antes de llamar a estos endpoints."
    ),
    "discord.DiscordException": (
        "La API de Discord rechazó la conexión o la petición enviada. "
        "Solución: Revise que los IDs de servidor (guild_id) y de canal (channel_id) sean válidos. "
        "Asegúrese también de que el bot tenga los permisos necesarios en el canal de voz ("
        "conectar, hablar, ver canal) y que el token de Discord no haya expirado."
    ),
    "discord.errors.LoginFailure": (
        "El token de Discord provisto no es válido o está desactualizado. "
        "Solución: Genere un token de bot válido en el Discord Developer Portal e impórtelo mediante "
        "'export DISCORD_TOKEN=\"tu_token\"' antes de arrancar el servidor."
    ),
    "Failed to fetch": (
        "El navegador no pudo conectarse con la API del servidor de supresión de ruido (Failed to fetch). "
        "Solución: Esto sucede normalmente cuando el servidor Flask se detiene, la conexión de red falla, "
        "o el puerto de la API es inaccesible. Verifique en su consola/terminal que el servidor ('api_server.py') "
        "esté activo y corriendo en el puerto correspondiente (ej. 5000), y que no existan bloqueos de firewall o red."
    ),
    "NotAllowedError": (
        "Permiso de acceso al micrófono denegado por el navegador. "
        "Solución: Haga clic en el ícono de candado en la barra de direcciones del navegador "
        "y asegúrese de permitir el uso de 'Micrófono' para este sitio web. Luego reinicie la página."
    ),
    "NotFoundError": (
        "No se encontró ningún micrófono conectado en este dispositivo. "
        "Solución: Conecte un micrófono físico o active un dispositivo de entrada de audio válido "
        "en la configuración de sonido de su sistema operativo."
    ),
    "Exception": (
        "Se presentó un error general inesperado en el sistema. "
        "Solución: Revise el mensaje de la excepción para obtener más detalles y contacte con soporte "
        "técnico si el problema persiste. Asegúrese de que todas las dependencias del sistema "
        "(noisereduce, pynacl, librosa, scipy) estén correctamente instaladas."
    )
}

def log_error_and_solution(exc, context=""):
    """
    Registra el error en un archivo JSON de log (error_solutions.log) estructurado
    con su respectiva solución asociada para que el frontend pueda leerlo fácilmente.
    """
    exc_type = type(exc).__name__
    exc_msg = str(exc)

    # Buscar una solución adaptada al tipo de excepción por coincidencia de subcadena
    solution = None
    for key, sol in ERROR_SOLUTIONS_MAP.items():
        if key.lower() in exc_type.lower() or key.lower() in exc_msg.lower():
            solution = sol
            break

    if not solution:
        # Intento de matching por subclases si es algo de discord
        if isinstance(exc, discord.DiscordException):
            solution = ERROR_SOLUTIONS_MAP.get("discord.DiscordException")
        else:
            solution = ERROR_SOLUTIONS_MAP.get("Exception")

    log_entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "exception_type": exc_type,
        "message": exc_msg,
        "context": context,
        "solution": solution
    }

    try:
        # Leer logs anteriores si existen
        logs = []
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                try:
                    logs = json.load(f)
                    if not isinstance(logs, list):
                        logs = []
                except Exception:
                    logs = []

        logs.append(log_entry)

        # Guardar la lista actualizada de logs
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=4, ensure_ascii=False)

        logger.info(f"Error registrado con solución en {LOG_FILE}: {exc_type} - {exc_msg}")
    except Exception as e:
        logger.error(f"Fallo crítico al guardar log de error en archivo: {e}")

# Instancia del loop de asyncio que utilizará el bot de Discord
discord_loop = None

@app.errorhandler(Exception)
def handle_global_exception(e):
    """
    Manejador global de excepciones para registrar errores inesperados
    en la API y asociarles su solución correspondiente.
    """
    # Excluir excepciones de HTTP internas de Flask que son normales (como 404)
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code

    log_error_and_solution(e, context=f"Manejador global de Flask interceptó error en ruta: {request.path}")

    # Retornar respuesta formateada al cliente
    exc_type = type(e).__name__
    solution = ERROR_SOLUTIONS_MAP.get(exc_type, ERROR_SOLUTIONS_MAP["Exception"])
    return jsonify({
        "error": str(e),
        "exception_type": exc_type,
        "solution": solution
    }), 500

@app.route("/", methods=["GET"])
def index():
    """
    Sirve la interfaz frontend interactiva.
    """
    return render_template("index.html")

@app.route("/api/logs", methods=["GET"])
def get_logs():
    """
    Retorna la lista de errores y soluciones registrados en el archivo error_solutions.log.
    Soporta opcionalmente el parámetro '?clear=true' para vaciar la bitácora.
    """
    clear = request.args.get("clear", "false").lower() == "true"
    if clear:
        try:
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                json.dump([], f)
            return jsonify([])
        except Exception as e:
            log_error_and_solution(e, context="Limpieza de logs")
            return jsonify({"error": f"No se pudo limpiar el archivo de logs: {e}"}), 500

    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception as e:
            logger.error(f"Error al leer archivo de logs: {e}")
            logs = []
    return jsonify(logs)

@app.route("/api/log-client-error", methods=["POST"])
def log_client_error():
    """
    Recibe un error que ocurrió del lado del cliente (frontend) y lo registra
    en la bitácora con su solución recomendada.
    """
    data = request.get_json() or {}
    error_msg = data.get("error", "Error desconocido en el frontend")
    error_type = data.get("type", "ClientError")
    context = data.get("context", "Frontend UI Execution")

    # Creamos un objeto Excepción ficticio o manejamos directamente la estructura
    # para usar nuestro motor de mapeo de soluciones
    class ClientException(Exception):
        pass

    ClientException.__name__ = error_type
    exc = ClientException(error_msg)
    log_error_and_solution(exc, context=context)

    return jsonify({"message": "Error del cliente registrado con éxito."}), 200


@app.route("/api/test-error", methods=["POST"])
def test_error():
    """
    Endpoint de prueba para simular intencionalmente un tipo de excepción
    y verificar que el sistema de logs y soluciones actúe de manera correcta.
    """
    data = request.get_json() or {}
    err_type = data.get("error_type", "value_error")

    try:
        if err_type == "value_error":
            raise ValueError("El valor de tasa de reducción provisto '1.5' es inválido.")
        elif err_type == "discord_exception":
            raise discord.DiscordException("No se pudo establecer conexión con los servidores de voz de Discord.")
        elif err_type == "file_not_found":
            raise FileNotFoundError("El archivo de audio temporal 'temp_34291.wav' no existe.")
        elif err_type == "runtime_error":
            raise RuntimeError("El loop de ejecución de asyncio del bot se detuvo de manera inesperada.")
        else:
            raise Exception("Excepción genérica del sistema simulada.")
    except Exception as e:
        log_error_and_solution(e, context="Endpoint de prueba de error")
        return jsonify({
            "error": str(e),
            "exception_type": type(e).__name__,
            "message": "Error simulado y guardado correctamente."
        }), 400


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
        except ValueError as e:
            log_error_and_solution(e, context="update_config - conversion float")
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
        err = KeyError("No se proporcionó ningún archivo en el parámetro 'file'")
        log_error_and_solution(err, context="suppress_audio")
        return jsonify({"error": str(err)}), 400

    file = request.files["file"]
    if file.filename == "":
        err = ValueError("Nombre de archivo vacío")
        log_error_and_solution(err, context="suppress_audio")
        return jsonify({"error": str(err)}), 400

    try:
        # Leer el archivo WAV desde memoria
        file_bytes = file.read()
        try:
            sr, audio_data = wavfile.read(io.BytesIO(file_bytes))
        except Exception as wav_err:
            # Capturar cabeceras de WAV corruptas o formatos no WAV subidos
            err_msg = f"El archivo subido no es un WAV válido o está corrupto: {str(wav_err)}"
            raise ValueError(err_msg)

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

    except ValueError as val_err:
        log_error_and_solution(val_err, context="suppress_audio WAV parsing")
        return jsonify({"error": str(val_err)}), 400
    except Exception as e:
        log_error_and_solution(e, context="suppress_audio processing")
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
        err = ValueError("No se recibieron bytes de PCM en el cuerpo del request")
        log_error_and_solution(err, context="suppress_raw_pcm")
        return jsonify({"error": str(err)}), 400

    try:
        cleaned_pcm = suppressor.suppress_pcm_chunk(raw_pcm_data)
        return cleaned_pcm, 200, {"Content-Type": "application/octet-stream"}
    except Exception as e:
        log_error_and_solution(e, context="suppress_raw_pcm processing")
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
        err = RuntimeError("El bot de Discord no está en línea o no ha iniciado sesión.")
        log_error_and_solution(err, context="discord_connect")
        return jsonify({"error": str(err)}), 503

    data = request.get_json() or {}
    guild_id = data.get("guild_id")
    channel_id = data.get("channel_id")

    if not channel_id:
        err = KeyError("El parámetro 'channel_id' es obligatorio.")
        log_error_and_solution(err, context="discord_connect")
        return jsonify({"error": str(err)}), 400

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
        if status_code != 200:
            err = discord.DiscordException(res_data.get("error", "Error desconocido"))
            log_error_and_solution(err, context="discord_connect join_channel_coro")
        return jsonify(res_data), status_code
    except Exception as e:
        log_error_and_solution(e, context="discord_connect async execution")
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
        err = RuntimeError("El bot de Discord no está en línea.")
        log_error_and_solution(err, context="discord_disconnect")
        return jsonify({"error": str(err)}), 503

    data = request.get_json() or {}
    guild_id = data.get("guild_id")

    if not guild_id:
        err = KeyError("El parámetro 'guild_id' es obligatorio.")
        log_error_and_solution(err, context="discord_disconnect")
        return jsonify({"error": str(err)}), 400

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
        if status_code != 200:
            err = discord.DiscordException(res_data.get("error", "Error al desconectar"))
            log_error_and_solution(err, context="discord_disconnect leave_channel_coro")
        return jsonify(res_data), status_code
    except Exception as e:
        log_error_and_solution(e, context="discord_disconnect async execution")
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
        err = RuntimeError("El bot de Discord no está en línea.")
        log_error_and_solution(err, context="discord_stream")
        return jsonify({"error": str(err)}), 503

    data = request.get_json() or {}
    guild_id = data.get("guild_id")
    noise = data.get("noise", "on")

    if not guild_id:
        err = KeyError("El parámetro 'guild_id' es obligatorio.")
        log_error_and_solution(err, context="discord_stream")
        return jsonify({"error": str(err)}), 400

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
        if status_code != 200:
            err = discord.DiscordException(res_data.get("error", "Error al iniciar transmisión"))
            log_error_and_solution(err, context="discord_stream stream_audio_coro")
        return jsonify(res_data), status_code
    except Exception as e:
        log_error_and_solution(e, context="discord_stream async execution")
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
