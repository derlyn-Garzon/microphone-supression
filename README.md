# Aplicación de Supresión de Ruido Ambiente para Micrófono con Integración de Discord

Esta aplicación elimina el ruido ambiental de un flujo de micrófono en tiempo real para que solo se escuche la voz de la persona y proporciona una API REST completa para integrarla con Discord.

La solución está desarrollada en **Python** y consta de tres componentes principales:
1. **Módulo de Supresión de Ruido (`noise_suppressor.py`)**: Utiliza compuerta espectral avanzada (mediante la librería `noisereduce`) para atenuar de manera inteligente los ruidos continuos (ventiladores, aire acondicionado, zumbidos) y no estacionarios en flujos PCM y archivos de audio WAV.
2. **Bot de Discord (`discord_bot.py`)**: Se conecta a canales de voz de Discord y utiliza un wrapper de transmisión personalizado (`NoiseSuppressedAudioSource`) de `discord.AudioSource`. Permite transmitir audio de micrófono simulado limpio o interceptar y filtrar cualquier audio antes de transmitirlo.
3. **Servidor API REST (`api_server.py`)**: Expone endpoints HTTP de alto rendimiento y baja latencia para:
   - Limpiar archivos de audio WAV cargados mediante `multipart/form-data`.
   - Limpiar flujos binarios de PCM crudo (signed 16-bit, estéreo 48kHz).
   - Controlar de forma remota las conexiones de voz del Bot de Discord (conectar, desconectar, alternar supresión, iniciar streams).
   - Configurar dinámicamente los parámetros de la compuerta de reducción de ruido (sensibilidad, modo estacionario vs no-estacionario, etc.).

---

## Características Técnicas

* **Formato de Audio Nativo**: Diseñado para integrarse perfectamente con los requerimientos de Discord (PCM estéreo de 16-bits, 48kHz con bloques de 20ms).
* **Supresión de Ruido Adaptativa**: Soporta algoritmos estacionarios (ruidos continuos constantes) y no estacionarios (ruidos fluctuantes).
* **Arquitectura Concurrente**: El servidor Flask y el bucle asíncrono de `discord.py` se ejecutan concurrentemente con comunicación segura entre hilos (`asyncio.run_coroutine_threadsafe`).
* **Modo de Simulación**: Incluye un generador de señales de micrófono que simula voz (tono puro de 440Hz) mezclada con ruido ambiente de alta frecuencia para facilitar pruebas automáticas y manuales sin hardware real.

---

## Requisitos de Instalación

1. Clonar el repositorio.
2. Instalar las dependencias de Python:
   ```bash
   pip install noisereduce discord.py pynacl davey flask requests numpy scipy soundfile librosa
   ```

---

## Cómo Ejecutar el Proyecto

Puedes iniciar el servidor y el bot de Discord ejecutando `api_server.py`.

### 1. Solo API de Supresión (Sin Bot de Discord)
Si solo deseas utilizar el motor de supresión de ruido y los endpoints REST locales (sin conectar un bot a Discord), ejecuta:
```bash
python api_server.py
```
El servidor REST se levantará en el puerto `5000` de forma local.

### 2. Integración Completa con Discord
Para que el bot de Discord se conecte y sea controlado por la API, exporta tu Token de Discord como variable de entorno antes de iniciar la aplicación:
```bash
export DISCORD_TOKEN="TU_TOKEN_DE_DISCORD_AQUÍ"
python api_server.py
```

---

## Documentación de la API REST

### 1. Obtener Estado Actual (`GET /api/status`)
Retorna el estado de ejecución, configuración del supresor de ruido y las conexiones activas del bot de Discord.

* **Ejemplo de Request**:
  ```bash
  curl -X GET http://localhost:5000/api/status
  ```
* **Respuesta Exitosa (JSON)**:
  ```json
  {
    "discord_bot": {
      "active_connections": [],
      "online": false,
      "username": null
    },
    "noise_suppressor": {
      "channels": 2,
      "enabled": true,
      "prop_decrease": 1.0,
      "sn": 48000,
      "stationary": true
    },
    "status": "online"
  }
  ```

### 2. Configurar Supresión dinámicamente (`POST /api/config`)
Permite habilitar/deshabilitar la supresión de ruido o modificar los parámetros de filtrado sobre la marcha.

* **Ejemplo de Request**:
  ```bash
  curl -X POST http://localhost:5000/api/config \
       -H "Content-Type: application/json" \
       -d '{"enabled": true, "stationary": true, "prop_decrease": 0.85}'
  ```

### 3. Limpiar Archivo WAV (`POST /api/suppress`)
Limpia el ruido ambiental de un archivo WAV completo de manera directa y descarga el archivo resultante limpio.

* **Ejemplo de Request**:
  ```bash
  curl -X POST http://localhost:5000/api/suppress \
       -F "file=@mi_audio_con_ruido.wav" \
       --output audio_limpio.wav
  ```

### 4. Limpiar PCM Crudo (`POST /api/suppress-raw`)
Limpia fragmentos continuos de audio binario PCM de 16 bits firmado con latencia ultra-baja. Ideal para aplicaciones de streaming o pasarelas de voz.

* **Ejemplo de Request**:
  ```bash
  curl -X POST http://localhost:5000/api/suppress-raw \
       --data-binary "@fragmento_ruidoso.pcm" \
       -H "Content-Type: application/octet-stream" \
       --output fragmento_limpio.pcm
  ```

### 5. Conectar Bot a Canal de Voz (`POST /api/discord/connect`)
Ordena al bot unirse a un canal de voz de Discord específico.

* **Ejemplo de Request**:
  ```bash
  curl -X POST http://localhost:5000/api/discord/connect \
       -H "Content-Type: application/json" \
       -d '{"guild_id": 123456789012345, "channel_id": 987654321098765}'
  ```

### 6. Desconectar Bot de Canal de Voz (`POST /api/discord/disconnect`)
Ordena al bot retirarse del canal de voz.

* **Ejemplo de Request**:
  ```bash
  curl -X POST http://localhost:5000/api/discord/disconnect \
       -H "Content-Type: application/json" \
       -d '{"guild_id": 123456789012345}'
  ```

### 7. Transmitir Audio Simulado en Discord (`POST /api/discord/stream`)
Inicia una simulación de micrófono en el canal donde se encuentre conectado el bot, permitiendo alternar la simulación de ruido ambiente para percibir el efecto de limpieza.

* **Ejemplo de Request**:
  ```bash
  curl -X POST http://localhost:5000/api/discord/stream \
       -H "Content-Type: application/json" \
       -d '{"guild_id": 123456789012345, "noise": "on"}'
  ```

---

## Pruebas Automatizadas

La aplicación cuenta con una suite completa de pruebas unitarias y de integración que verifica de forma matemática la reducción de la energía RMS del ruido ambiental y el comportamiento de los endpoints HTTP del servidor Flask.

Para correr las pruebas:
```bash
python -m unittest test_app.py
```
*(Todas las pruebas generan datos ruidosos sintéticos y validan que el algoritmo de supresión de ruido reduzca eficazmente la potencia del ruido manteniendo intacto el formato de audio).*
