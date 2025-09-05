from twilio.rest import Client
from flask import Flask, request, jsonify
import requests
import os
import pandas as pd
import numpy as np
import joblib
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from datetime import datetime, timezone, timedelta
from flask_cors import CORS
from twilio.twiml.messaging_response import MessagingResponse
import openrouteservice

# ========================
# 🔁 FUNCIONES AUXILIARES
# ========================
def extraer_variables(df):
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hora'] = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60
    df['dia_semana'] = df['timestamp'].dt.weekday
    df['evento'] = df['evento'].fillna('sin_evento').astype(str).str.lower()
    df['zona'] = df['zona'].fillna('sin_zona').astype(str).str.lower()
    df['latitud'] = df['latitud'].astype(str).str.replace(',', '.').astype(float)
    df['longitud'] = df['longitud'].astype(str).str.replace(',', '.').astype(float)
    return df

# ========================
# 🚀 CARGA DE MODELOS
# ========================
modelo_general = joblib.load("modelo_general_.joblib")
transformer_general = joblib.load("transformer_general_.joblib")
modelo_horario = joblib.load("modelo_horario_.joblib")
scaler_horario = joblib.load("scaler_horario_.joblib")

# ========================
# 🌎 CONFIG SERVIDOR
# ========================
ARGENTINA_TZ = timezone(timedelta(hours=-3))

geolocator = Nominatim(user_agent="mi-app-coordenadas")  # podés personalizar el nombre
reverse = RateLimiter(geolocator.reverse, min_delay_seconds=1)

# Variables de entorno o directas
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER")  # número de Twilio
TWILIO_TO_NUMBER = os.getenv("TWILIO_TO_NUMBER")  # tu número para recibir alertas
TWILIO_FROM_NUMBER_LLAMADA=os.getenv("TWILIO_FROM_NUMBER_LLAMADA")   # número de Twilio con voz
NUMERO_TELEFONO_DESTINO_LLAMADA=os.getenv("NUMERO_TELEFONO_DESTINO_LLAMADA")


app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "https://project-ifts.netlify.app"}})

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

def limpiar_nulls(valor):
    if isinstance(valor, str) and valor.strip().lower() in ['null', 'none']:
        return None
    return valor

def obtener_direccion(lat, lon):
    try:
        location = reverse((lat, lon), language='es')
        return location.address if location else "Dirección no encontrada"
    except Exception as e:
        print("⚠️ Error al obtener dirección:", str(e))
        return "Error al obtener dirección"
    
def detectar_recorridos(df_filtrado, tiempo_limite_minutos=30):
    """
    Agrupa los puntos en recorridos separados basándose en intervalos de tiempo
    tiempo_limite_minutos: si hay más de X minutos entre puntos, se considera un nuevo recorrido
    """
    if df_filtrado.empty:
        return []
    
    recorridos = []
    recorrido_actual = []
    
    for index, row in df_filtrado.iterrows():
        if len(recorrido_actual) == 0:
            # Primer punto del día
            recorrido_actual.append(row.to_dict())
        else:
            # Calcular diferencia de tiempo con el punto anterior
            tiempo_anterior = recorrido_actual[-1]['timestamp']
            tiempo_actual = row['timestamp']
            diferencia = (tiempo_actual - tiempo_anterior).total_seconds() / 60  # en minutos
            
            if diferencia > tiempo_limite_minutos:
                # Nuevo recorrido
                if recorrido_actual:
                    recorridos.append(recorrido_actual)
                recorrido_actual = [row.to_dict()]
            else:
                # Continuar el recorrido actual
                recorrido_actual.append(row.to_dict())
    
    # Agregar el último recorrido
    if recorrido_actual:
        recorridos.append(recorrido_actual)
    
    return recorridos


def obtener_ubicaciones_por_dia(dia_semana_nombre):
    """
    Consulta Supabase para obtener las ubicaciones filtrando por día de la semana
    Retorna una lista de recorridos separados
    """
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json"
    }

    url = f"{SUPABASE_URL}/rest/v1/ubicaciones?select=latitud,longitud,timestamp,direccion&order=timestamp.asc"
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        return None, f"Error al obtener datos: {response.status_code}"

    datos = response.json()
    if not datos:
        return None, "No hay datos"

    # Convertir a DataFrame
    df = pd.DataFrame(datos)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['dia_semana'] = df['timestamp'].dt.day_name()

    # Filtrar por día pedido
    df_filtrado = df[df['dia_semana'] == dia_semana_nombre]

    # Filtrar coordenadas válidas
    df_filtrado = df_filtrado[
        (df_filtrado['latitud'] < 0) & (df_filtrado['latitud'] > -60) &
        (df_filtrado['longitud'] < -50) & (df_filtrado['longitud'] > -70)
    ]

    if df_filtrado.empty:
        return None, "No hay datos para ese día"

    # Ordenar por timestamp
    df_filtrado = df_filtrado.sort_values('timestamp')

    # Detectar recorridos separados
    recorridos = detectar_recorridos(df_filtrado)
    
    if not recorridos:
        return None, "No se pudieron detectar recorridos"

    return recorridos, None


@app.route('/')
def home():
    return "✅ Servidor Flask funcionando correctamente", 200

@app.route('/ubicacion', methods=['POST'])
def recibir_ubicacion():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No se recibieron datos"}), 400

        print("📥 Datos recibidos:", data)

        # Extraer datos esperados del formato manual
        # lat = data.get("latitud")
        # lon = data.get("longitud")
                # ✅ Parseo robusto de lat/lon con punto o coma
        lat_raw = data.get("latitud")
        lon_raw = data.get("longitud")
        try:
            lat = float(str(lat_raw).replace(',', '.'))
            lon = float(str(lon_raw).replace(',', '.'))
        except:
            return jsonify({"error": "Latitud o longitud inválidas"}), 400
        timestamp_str = data.get("timestamp")
        evento = data.get("evento", None)
        zona = data.get("zona", None)
        device_id = data.get("device", "sin_tid")

        # Parsear fecha
        fecha = (
            datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
            if timestamp_str else None
        )
        fecha_str = fecha.strftime("%Y-%m-%d %H:%M:%S") if fecha else None

        # Armar payload
        payload = {
            "latitud": lat,
            "longitud": lon,
            "evento": evento,
            "zona": zona,
            "timestamp": fecha_str,
            "device": device_id
        }

        # 🆕 Agregar dirección al payload
        try:
            payload["direccion"] = obtener_direccion(float(lat), float(lon))
        except Exception as e:
            print("⚠️ Error al obtener dirección:", str(e))
            payload["direccion"] = "No disponible"

        try:

            evento = limpiar_nulls(data.get("evento", None))
            zona = limpiar_nulls(data.get("zona", None))
            # Preparar dataframe para predicción
            dato = {
                "latitud": lat,
                "longitud": lon,
                "evento": evento,
                "zona": zona,
                "timestamp": fecha_str
            }
            df = pd.DataFrame([dato])

            # Correcciones antes de extraer variables
            df.replace({'null': np.nan, 'NULL': np.nan}, inplace=True)
            # df['latitud'] = df['latitud'].astype(str).str.replace(',', '.')
            # df['longitud'] = df['longitud'].astype(str).str.replace(',', '.')
            df_proc = extraer_variables(df)

            print("🧪 DataFrame procesado:\n", df_proc.to_string())

            # Predicción general
            X_general = transformer_general.transform(df_proc)
            pred_general = modelo_general.predict(X_general)[0]

            # Predicción horaria
            X_hora = scaler_horario.transform(df_proc[["hora"]])
            pred_hora = modelo_horario.predict(X_hora)[0]

            # Resultado combinado
            es_anomalo = 1 if pred_general == -1 or pred_hora == -1 else 0
            payload["es_anomalo"] = es_anomalo
            print(f"🔎 General: {pred_general}, Horario: {pred_hora} → Final: {'ANOMALÍA' if es_anomalo else 'Normal'}")

            if es_anomalo == 1:
                try:
                    client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
                    mensaje_alerta = f"🚨 ALERTA: Anomalía detectada\n" \
                                      f"🕒 Fecha y hora: {fecha_str}\n" \
                                      f"https://www.google.com/maps?q={lat},{lon}.\n" \
                                      f"¿Confirmás que es una anomalía?\n" \
                                      f"Respondé *SI* para activar el protocolo de seguridad o *NO* para ignorar."
                    sms = client.messages.create(
                        body=mensaje_alerta,
                        from_=TWILIO_FROM_NUMBER,
                        to=TWILIO_TO_NUMBER
                    )
                    print(f"📤 SMS enviado: SID {sms.sid}")
                except Exception as sms_error:
                   print("❌ Error al enviar SMS:", str(sms_error))


        except Exception as e:
            print("⚠️ Error en predicción:", str(e))
            payload["es_anomalo"] = None

        # Enviar a Supabase
        headers = {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "return=representation"
        }

        try:
            resp = requests.post(
                f"{SUPABASE_URL}/rest/v1/ubicaciones",
                json=payload,
                headers=headers
            )
            print("✅ Supabase:", resp.status_code, resp.json())
        except Exception as e:
            print("❌ Error al guardar en Supabase:", str(e))

        return jsonify({"status": "ok", "anomalo": payload.get("es_anomalo")})

    except Exception as e:
        print("❌ Error general:", str(e))
        return jsonify({"error": str(e)}), 500

@app.route('/ultima_ubicacion', methods=['GET'])
def obtener_ultima_ubicacion():
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json"
    }

    # Ordenar por fecha más reciente
    # url = f"{SUPABASE_URL}/rest/v1/ubicaciones?order=timestamp.desc&limit=1"
    url = f"{SUPABASE_URL}/rest/v1/ubicaciones?order=id.desc&limit=1"

    try:
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            return jsonify({
                "error": "No se pudo obtener la ubicación",
                "detalle": response.text
            }), response.status_code

        datos = response.json()
        if not datos:
            return jsonify({"mensaje": "No hay ubicaciones registradas"}), 404

        ultima = datos[0]
        print("📍 Última ubicación registrada:", ultima)

         #🆕 Convertir latitud y longitud a dirección
        try:
            lat = float(ultima.get("latitud"))
            lon = float(ultima.get("longitud"))
            direccion = obtener_direccion(lat, lon)
            ultima["direccion"] = direccion
        except Exception as e:
            print("⚠️ No se pudo obtener dirección:", str(e))
            ultima["direccion"] = "No disponible"

        return jsonify(ultima), 200

    except Exception as e:
        print("❌ Error al consultar Supabase:", str(e))
        return jsonify({"error": "Error interno"}), 500

@app.route('/responder_alerta', methods=['POST'])
def responder_alerta():
    try:
        mensaje = request.form.get('Body', '').strip().lower()
        numero = request.form.get('From')
        print(f"📨 Respuesta recibida de {numero}: {mensaje}")

        respuesta = MessagingResponse()

        if mensaje in ['si', 'sí']:
            # Aquí podrías activar algo más, como guardar en Supabase o activar un protocolo
            respuesta.message("✅ Protocolo de seguridad ACTIVADO. Gracias por confirmar.")
            print("🚨 Se activó el protocolo de seguridad.")

               # 👉 Iniciar llamada automática
            client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)

            llamada = client.calls.create(
                # Podés usar esto directamente con TwiML embebido...
                twiml='<Response><Say voice="alice" language="es-ES">Se ha detectado un movimiento inusual en la zona. Estamos dando aviso a la comisaría más cercana.</Say></Response>',
                
                # ... o bien redirigir a una URL externa que devuelva TwiML (opcional)
                # url="https://tu-app.herokuapp.com/voz_alerta",

                from_=TWILIO_FROM_NUMBER_LLAMADA,   # número de Twilio con voz
                to=NUMERO_TELEFONO_DESTINO_LLAMADA          # a quién llamar (tutor/responsable)
            )
            print(f"📞 Llamada iniciada. SID: {llamada.sid}")
        elif mensaje == 'no':
            respuesta.message("❎ Anomalía descartada. Gracias por tu respuesta.")
            print("ℹ️ Anomalía descartada por el tutor.")
        else:
            respuesta.message("❓ Respuesta no entendida. Por favor respondé con 'SI' o 'NO'.")
            print("⚠️ Respuesta inválida.")

        return str(respuesta)

    except Exception as e:
        print("❌ Error procesando respuesta:", str(e))
        return "Error", 500
    
@app.route('/ruta/<dia>', methods=['GET'])
def ruta_dia(dia):
    try:
        dias_validos = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']

        dia = dia.lower()
        if dia not in dias_validos:
            return jsonify({"error": "Día inválido, usar monday a friday"}), 400

        # Convertir a formato con mayúscula inicial para comparar
        dia_nombre = dia.capitalize()
        print(f"🔍 Buscando datos para: {dia_nombre}")

        # Obtener recorridos separados
        recorridos, error = obtener_ubicaciones_por_dia(dia_nombre)
        if error:
            print(f"❌ Error obteniendo datos: {error}")
            return jsonify({"error": error}), 404

        print(f"✅ Encontrados {len(recorridos)} recorridos")

        # Instanciar cliente ORS
        API_KEY = os.getenv("ORS_API_KEY")
        client = openrouteservice.Client(key=API_KEY)

        # Colores para diferentes recorridos
        colores = ['#667eea', '#48bb78', '#ed8936', '#e53e3e', '#9f7aea', '#38b2ac', '#f56565', '#4299e1']
        
        resultado = {
            "type": "FeatureCollection",
            "features": []
        }

        for i, recorrido in enumerate(recorridos):
            if len(recorrido) < 2:
                continue  # Saltar recorridos con menos de 2 puntos
                
            # Extraer coordenadas del recorrido
            coords = [[punto['longitud'], punto['latitud']] for punto in recorrido]
            
            # Reducir puntos si hay muchos
            if len(coords) > 50:
                coords = coords[::5]
            
            try:
                # Obtener direcciones de origen y destino
                try:
                    origen_direccion = obtener_direccion(recorrido[0]['latitud'], recorrido[0]['longitud'])
                    destino_direccion = obtener_direccion(recorrido[-1]['latitud'], recorrido[-1]['longitud'])
                    print(f"📍 Recorrido {i+1} - Origen: {origen_direccion}")
                    print(f"📍 Recorrido {i+1} - Destino: {destino_direccion}")
                except Exception as e:
                    origen_direccion = "Dirección no disponible"
                    destino_direccion = "Dirección no disponible"
                    print(f"⚠️ Error obteniendo direcciones para recorrido {i+1}: {str(e)}")
                
                # Crear nuestras propiedades personalizadas
                propiedades_personalizadas = {
                    'recorrido_id': i + 1,
                    'color': colores[i % len(colores)],
                    'inicio': recorrido[0]['timestamp'].isoformat(),
                    'fin': recorrido[-1]['timestamp'].isoformat(),
                    'duracion_minutos': int((recorrido[-1]['timestamp'] - recorrido[0]['timestamp']).total_seconds() / 60),
                    'puntos_totales': len(recorrido),
                    'origen_direccion': origen_direccion,
                    'destino_direccion': destino_direccion
                }
                
                print(f"📋 Propiedades personalizadas del recorrido {i+1}:", propiedades_personalizadas)
                
                # Obtener la ruta de ORS
                ruta = client.directions(
                    coordinates=coords,
                    profile='foot-walking',
                    format='geojson'
                )
                
                # Combinar propiedades de ORS con nuestras propiedades personalizadas
                if 'properties' not in ruta:
                    ruta['properties'] = {}
                
                # Crear un nuevo objeto de propiedades combinando ORS y personalizadas
                propiedades_combinadas = {
                    # Propiedades de ORS
                    'segments': ruta.get('properties', {}).get('segments', []),
                    'summary': ruta.get('properties', {}).get('summary', {}),
                    'way_points': ruta.get('properties', {}).get('way_points', []),
                    # Propiedades personalizadas
                    'recorrido_id': propiedades_personalizadas['recorrido_id'],
                    'color': propiedades_personalizadas['color'],
                    'inicio': propiedades_personalizadas['inicio'],
                    'fin': propiedades_personalizadas['fin'],
                    'duracion_minutos': propiedades_personalizadas['duracion_minutos'],
                    'puntos_totales': propiedades_personalizadas['puntos_totales'],
                    'origen_direccion': propiedades_personalizadas['origen_direccion'],
                    'destino_direccion': propiedades_personalizadas['destino_direccion']
                }
                
                ruta['properties'] = propiedades_combinadas
                
                print(f"📋 Propiedades FINALES del recorrido {i+1}:", ruta['properties'])
                
                resultado['features'].append(ruta)
                
            except openrouteservice.exceptions.ApiError as e:
                print(f"Error ORS en recorrido {i+1}: {str(e)}")
                continue

        return jsonify(resultado)

    except Exception as e:
        print(f"❌ Error general en ruta_dia: {str(e)}")
        return jsonify({"error": f"Error interno: {str(e)}"}), 500