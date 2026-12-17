import datetime as dt
import html
import json
import os
import re
import smtplib
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# ==================== CONFIGURACIÓN (LO ÚNICO QUE TOCAS) ====================

# Categorías de arXiv que quieres vigilar
CATEGORIAS = ["hep-ph"]#, "hep-th", "astro-ph.HE", "astro-ph.CO", "astro-ph.GA", "physics.comp-ph"]

# Puntuación mínima (de 1 a 5) para destacar un artículo en el correo
UMBRAL_MINIMO = 4

# Identificador exacto del modelo en Google AI Studio (cópialo del Paso 2)
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

# Límites de seguridad para evitar saturaciones
MAX_POR_CATEGORIA = 100
MAX_NUEVOS_PRIMERA_VEZ = 30
MAX_NUEVOS_DIARIO = 120
TAMANO_LOTE_IA = 10
SEEN_FILE = "seen.json"

# Rúbrica de interés científico (ajústala cuando cambie tu línea)
RUBRICA = """
Evalúa cada preprint del 1 al 5 para investigación en física teórica de materia oscura:
- 5 (Imprescindible): análisis de detección indirecta con rayos gamma (p. ej. Fermi-LAT,
  H.E.S.S., enanas esferoidales, centro galáctico), complementariedad entre astrofísica y
  colisionadores, o aplicación real de Machine Learning / inferencia basada en simulación /
  muestreo Monte Carlo a fenomenología de materia oscura.
- 4 (Muy relevante): límites de materia oscura en astrofísica o colisionadores directamente
  comparables con los temas anteriores, o métodos estadísticos/ML útiles para esos análisis.
- 3 (Interés moderado): fenomenología de materia oscura relacionada solo de forma parcial.
- 1-2 (Descartar): trabajos puramente formales sin observables, menciones de pasada de ML
  como trabajo futuro, cosmología o astrofísica no relacionada con materia oscura.
""".strip()

# ============================================================================

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
EMAIL_USER = os.environ["EMAIL_USER"].strip()
EMAIL_APP_PASSWORD = os.environ["EMAIL_APP_PASSWORD"].replace(" ", "").strip()
EMAIL_TO = os.environ.get("EMAIL_TO", "").strip() or EMAIL_USER


def cargar_vistos():
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        datos = json.load(f)
    return set(datos) if isinstance(datos, list) else set()


def guardar_vistos(vistos):
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(vistos), f, indent=2)


def descargar_arxiv():
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    articulos = {}

    for idx, cat in enumerate(CATEGORIAS):
        if idx > 0:
            time.sleep(3)  # Respeta el límite de arXiv: 1 petición cada 3 segundos

        print(f"Descargando {cat}...")
        query = urllib.parse.quote(f"cat:{cat}")
        url = (
            f"https://export.arxiv.org/api/query?search_query={query}"
            f"&sortBy=submittedDate&sortOrder=descending&max_results={MAX_POR_CATEGORIA}"
        )
        req = urllib.request.Request(
            url, headers={"User-Agent": "arxiv-digest-personal/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_data = resp.read()

        root = ET.fromstring(xml_data)
        for entry in root.findall("atom:entry", ns):
            raw_id = entry.findtext("atom:id", default="", namespaces=ns).strip()
            if not raw_id:
                continue
            arxiv_id = re.sub(r"v\d+$", "", raw_id.rsplit("/", 1)[-1])

            if arxiv_id in articulos:
                if cat not in articulos[arxiv_id]["categorias"]:
                    articulos[arxiv_id]["categorias"].append(cat)
                continue

            titulo = " ".join(
                entry.findtext("atom:title", default="", namespaces=ns).split()
            )
            abstract = " ".join(
                entry.findtext("atom:summary", default="", namespaces=ns).split()
            )
            publicado = entry.findtext(
                "atom:published", default="", namespaces=ns
            )[:10]
            autores_lista = [
                a.findtext("atom:name", default="", namespaces=ns).strip()
                for a in entry.findall("atom:author", ns)
            ]
            autores_lista = [a for a in autores_lista if a]
            if len(autores_lista) > 3:
                autores = ", ".join(autores_lista[:3]) + " et al."
            else:
                autores = ", ".join(autores_lista)

            articulos[arxiv_id] = {
                "id": arxiv_id,
                "titulo": titulo,
                "abstract": abstract,
                "publicado": publicado,
                "autores": autores,
                "categorias": [cat],
                "link": f"https://arxiv.org/abs/{arxiv_id}",
            }

    lista = list(articulos.values())
    lista.sort(key=lambda x: (x["publicado"], x["id"]), reverse=True)
    return lista


def llamar_gemini(lote):
    bloque = []
    for art in lote:
        bloque.append(
            f"ID: {art['id']}\n"
            f"Título: {art['titulo']}\n"
            f"Categorías: {', '.join(art['categorias'])}\n"
            f"Abstract: {art['abstract']}"
        )

    prompt = (
        f"{RUBRICA}\n\n"
        "Devuelve ÚNICAMENTE un array JSON (sin texto adicional ni explicaciones fuera del JSON), "
        "con un objeto por cada artículo y exactamente estas claves:\n"
        '- "id": string (el ID exacto recibido)\n'
        '- "score": entero de 1 a 5\n'
        '- "observables": lista corta de strings (p. ej. ["rayos gamma", "colisionadores"])\n'
        '- "motivo": string (1 frase en español explicando por qué encaja o no)\n'
        '- "resumen": string (2 líneas en español con qué hacen y qué concluyen)\n\n'
        "ARTÍCULOS:\n\n" + "\n\n---\n\n".join(bloque)
    )

    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
            },
        }
    ).encode("utf-8")

    esperas = [15, 30, 60]
    ultimo_error = None

    for modelo in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_API_KEY,
            },
        )

        for intento, espera in enumerate(esperas + [None]):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                texto = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                texto = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto, flags=re.IGNORECASE).strip()
                resultado = json.loads(texto)
                if not isinstance(resultado, list):
                    raise ValueError("La respuesta de Gemini no es una lista JSON válida.")
                return resultado
            except urllib.error.HTTPError as e:
                detalle = e.read().decode("utf-8", errors="ignore")
                ultimo_error = RuntimeError(f"Error de Gemini con {modelo} (HTTP {e.code}): {detalle}")
                if e.code in (429, 500, 503) and espera is not None:
                    print(f"Aviso HTTP {e.code} con {modelo}. Reintentando en {espera} s...")
                    time.sleep(espera)
                    continue
                if e.code in (429, 500, 503):
                    print(f"{modelo} sigue saturado. Probando siguiente modelo de respaldo...")
                    break
                raise ultimo_error from e

    raise ultimo_error

    prompt = (
        f"{RUBRICA}\n\n"
        "Devuelve ÚNICAMENTE un array JSON (sin texto adicional ni explicaciones fuera del JSON), "
        "con un objeto por cada artículo y exactamente estas claves:\n"
        '- "id": string (el ID exacto recibido)\n'
        '- "score": entero de 1 a 5\n'
        '- "observables": lista corta de strings (p. ej. ["rayos gamma", "colisionadores"])\n'
        '- "motivo": string (1 frase en español explicando por qué encaja o no)\n'
        '- "resumen": string (2 líneas en español con qué hacen y qué concluyen)\n\n'
        "ARTÍCULOS:\n\n" + "\n\n---\n\n".join(bloque)
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
    )

    for intento in range(2):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            detalle = e.read().decode("utf-8", errors="ignore")
            if e.code in (429, 500, 503) and intento == 0:
                print(f"Aviso HTTP {e.code}. Reintentando en 10 segundos...")
                time.sleep(10)
                continue
            raise RuntimeError(f"Error de Gemini (HTTP {e.code}): {detalle}") from e

    texto = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    texto = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto, flags=re.IGNORECASE).strip()
    resultado = json.loads(texto)
    if not isinstance(resultado, list):
        raise ValueError("La respuesta de Gemini no es una lista JSON válida.")
    return resultado


def construir_correo(evaluados, total_revisados, es_primera_vez):
    fecha = dt.date.today().isoformat()
    destacados = [x for x in evaluados if x["score"] >= UMBRAL_MINIMO]
    cercanos = [x for x in evaluados if x["score"] == UMBRAL_MINIMO - 1][:3]

    nota_inicio = (
        " (primera ejecución de prueba con los más recientes)"
        if es_primera_vez
        else ""
    )
    asunto = (
        f"arXiv Digest ({fecha}): {len(destacados)} destacados de "
        f"{total_revisados} nuevos"
    )

    def tarjeta_html(art):
        color = "#15803d" if art["score"] == 5 else "#1d4ed8" if art["score"] == 4 else "#4b5563"
        obs = ", ".join(art["observables"]) if art["observables"] else "—"
        return f"""
        <div style="border:1px solid #e5e7eb;border-radius:8px;padding:14px 16px;margin-bottom:14px;background:#ffffff;">
          <div style="margin-bottom:6px;">
            <span style="display:inline-block;background:{color};color:#fff;font-weight:bold;padding:2px 8px;border-radius:12px;font-size:12px;margin-right:8px;">
              {art['score']}/5
            </span>
            <span style="color:#6b7280;font-size:12px;">
              {html.escape(', '.join(art['categorias']))} · {html.escape(art['publicado'])} · arXiv:{html.escape(art['id'])}
            </span>
          </div>
          <a href="{html.escape(art['link'])}" style="font-size:16px;font-weight:bold;color:#111827;text-decoration:none;">
            {html.escape(art['titulo'])}
          </a>
          <div style="color:#4b5563;font-size:13px;margin:4px 0 8px;">{html.escape(art['autores'])}</div>
          <p style="margin:0 0 6px;font-size:14px;color:#1f2937;"><strong>Por qué encaja:</strong> {html.escape(art['motivo'])}</p>
          <p style="margin:0 0 6px;font-size:14px;color:#374151;">{html.escape(art['resumen'])}</p>
          <div style="font-size:12px;color:#6b7280;"><strong>Etiquetas:</strong> {html.escape(obs)}</div>
        </div>
        """

    if destacados:
        bloque_html = "".join(tarjeta_html(a) for a in destacados)
    else:
        bloque_html = (
            f"<p style='font-size:14px;color:#374151;'>Ninguno de los {total_revisados} "
            f"artículos nuevos alcanzó puntuación {UMBRAL_MINIMO}/5.</p>"
        )
        if cercanos:
            bloque_html += (
                f"<h3 style='font-size:14px;color:#4b5563;margin-top:20px;'>"
                f"Más cercanos al corte ({UMBRAL_MINIMO - 1}/5)</h3>"
                + "".join(tarjeta_html(a) for a in cercanos)
            )

    cuerpo_html = f"""
    <html><body style="font-family:Arial,sans-serif;background:#f3f4f6;padding:20px;margin:0;">
      <div style="max-width:700px;margin:0 auto;">
        <h2 style="margin:0 0 4px;color:#111827;">Resumen de arXiv · {fecha}</h2>
        <p style="margin:0 0 18px;color:#4b5563;font-size:13px;">
          Categorías: {html.escape(', '.join(CATEGORIAS))} · Revisados: {total_revisados}{nota_inicio}
        </p>
        {bloque_html}
      </div>
    </body></html>
    """

    lineas = [
        f"Resumen de arXiv ({fecha}) - Revisados: {total_revisados}{nota_inicio}",
        "",
    ]
    for a in destacados if destacados else cercanos:
        lineas.append(f"[{a['score']}/5] {a['titulo']} ({a['link']})")
        lineas.append(f"  Motivo: {a['motivo']}")
        lineas.append(f"  Resumen: {a['resumen']}")
        lineas.append("")
    if not destacados and not cercanos:
        lineas.append(
            f"Hoy ningún artículo nuevo alcanzó puntuación >= {UMBRAL_MINIMO}."
        )

    return asunto, "\n".join(lineas), cuerpo_html


def enviar_correo(asunto, texto_plano, cuerpo_html):
    msg = MIMEMultipart("alternative")
    msg["Subject"] = asunto
    msg["From"] = EMAIL_USER
    msg["To"] = EMAIL_TO
    msg.attach(MIMEText(texto_plano, "plain", "utf-8"))
    msg.attach(MIMEText(cuerpo_html, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(EMAIL_USER, EMAIL_APP_PASSWORD)
        server.sendmail(EMAIL_USER, [EMAIL_TO], msg.as_string())


def main():
    if GEMINI_MODEL == "PON_AQUI_EL_MODELO":
        raise ValueError(
            "Sustituye PON_AQUI_EL_MODELO en arxiv_digest.py por el código del modelo "
            "que aparece en Google AI Studio."
        )

    vistos = cargar_vistos()
    es_primera_vez = len(vistos) == 0

    todos = descargar_arxiv()
    nuevos = [a for a in todos if a["id"] not in vistos]
    print(f"Total descargados: {len(todos)} | Nuevos sin revisar: {len(nuevos)}")

    if not nuevos:
        print("No hay artículos nuevos desde la última ejecución. Saliendo.")
        return

    if es_primera_vez:
        a_evaluar = nuevos[:MAX_NUEVOS_PRIMERA_VEZ]
        ids_a_guardar = {a["id"] for a in todos}
    else:
        a_evaluar = nuevos[:MAX_NUEVOS_DIARIO]
        ids_a_guardar = {a["id"] for a in a_evaluar}

    por_id = {a["id"]: a for a in a_evaluar}
    evaluados = []

    total_lotes = (len(a_evaluar) + TAMANO_LOTE_IA - 1) // TAMANO_LOTE_IA
    for i in range(0, len(a_evaluar), TAMANO_LOTE_IA):
        lote = a_evaluar[i : i + TAMANO_LOTE_IA]
        num_lote = (i // TAMANO_LOTE_IA) + 1
        print(f"Evaluando lote {num_lote}/{total_lotes} ({len(lote)} artículos)...")
        if num_lote > 1:
            time.sleep(2)

        for item in llamar_gemini(lote):
            art_id = str(item.get("id", "")).strip()
            if art_id not in por_id:
                continue
            base = por_id[art_id]
            try:
                score = int(item.get("score", 0))
            except (TypeError, ValueError):
                score = 0
            observables = item.get("observables", [])
            if not isinstance(observables, list):
                observables = []

            evaluados.append(
                {
                    **base,
                    "score": score,
                    "observables": [str(o) for o in observables],
                    "motivo": str(item.get("motivo", "")).strip(),
                    "resumen": str(item.get("resumen", "")).strip(),
                }
            )

    evaluados.sort(key=lambda x: (x["score"], x["publicado"], x["id"]), reverse=True)

    asunto, texto_plano, cuerpo_html = construir_correo(
        evaluados, len(a_evaluar), es_primera_vez
    )
    enviar_correo(asunto, texto_plano, cuerpo_html)
    print(f"Correo enviado a {EMAIL_TO}.")

    # Guardamos seen.json solo después de enviar el correo con éxito
    guardar_vistos(vistos | ids_a_guardar)
    print(f"{SEEN_FILE} actualizado ({len(vistos | ids_a_guardar)} IDs registrados).")


if __name__ == "__main__":
    main()
