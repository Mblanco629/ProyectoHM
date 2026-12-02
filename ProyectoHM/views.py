"""Vistas HTTP del sitio: noticias, análisis de estrategias y respuestas simples."""

import re
from datetime import date, timedelta
from urllib.error import URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from django.http import HttpResponse
from django.shortcuts import render
from django.utils import timezone

from ProyectoHM.src.CargaDatos import calcular_indicadores, descargar_datos

EXPANSION_RSS = "https://www.expansion.com/rss/mercados.xml"
CINCO_DIAS_RSS = (
    "https://feeds.elpais.com/mrss-s/pages/ep/site/"
    "cincodias.elpais.com/section/ultimas-noticias/portada"
)


def _local_name(tag):
    """Obtiene el nombre de una etiqueta XML sin el espacio de nombres."""
    return tag.rsplit("}", 1)[-1]


def _feed_items(url):
    """Descarga un RSS y extrae como máximo cinco noticias con título y enlace.

    Se usa un agente de usuario identificable, un tiempo máximo de espera y
    un límite de tamaño para acotar la descarga.

    Raises:
        URLError: Si falla la conexión.
        TimeoutError: Si la descarga supera el tiempo de espera.
        ValueError: Si el contenido excede el límite permitido.
        ElementTree.ParseError: Si el contenido no es XML válido.
    """
    request = Request(url, headers={"User-Agent": "TradingDjango/1.0"})
    with urlopen(request, timeout=8) as response:
        content = response.read(2 * 1024 * 1024 + 1)

    if len(content) > 2 * 1024 * 1024:
        raise ValueError("El RSS supera el tamaño máximo permitido.")

    root = ElementTree.fromstring(content)
    items = []

    for entry in root.iter():
        if _local_name(entry.tag) not in {"item", "entry"}:
            continue

        fields = {_local_name(child.tag): child for child in entry}
        title = fields.get("title")
        link = fields.get("link")
        published = (
            fields.get("pubDate")
            or fields.get("published")
            or fields.get("updated")
        )
        link_url = ""
        if link is not None:
            link_url = link.get("href") or (link.text or "").strip()

        if title is not None and title.text and link_url:
            items.append(
                {
                    "title": title.text.strip(),
                    "url": link_url,
                    "published": published.text.strip()
                    if published is not None and published.text
                    else "",
                }
            )
        if len(items) == 5:
            break

    return items


def _news_feed(name, url):
    """Prepara los datos de una fuente de noticias para mostrarlos en la web."""
    feed = {"name": name, "url": url, "items": [], "error": ""}
    try:
        feed["items"] = _feed_items(url)
    except (ElementTree.ParseError, URLError, TimeoutError, ValueError) as error:
        feed["error"] = str(error) or "No se pudo leer este RSS."
    return feed


def home(request):
    """Muestra la página de inicio con noticias de dos fuentes RSS."""
    feeds = [
        _news_feed("Expansión", EXPANSION_RSS),
        _news_feed("Cinco Días", CINCO_DIAS_RSS),
    ]
    return render(request, "home.html", {"feeds": feeds})


def chatbot(request):
    """Muestra la página del chatbot de trading."""
    return render(request, "chatbot.html")


def indicadores(request):
    """Muestra los indicadores técnicos de un ticker en una fecha dada."""
    hoy = timezone.localdate()
    valores = {"ticker": "", "fecha": hoy.isoformat()}
    error = ""
    indicadores_calculados = None
    fecha_resultado = None

    if request.method == "POST":
        valores.update(
            {key: request.POST.get(key, "").strip() for key in valores}
        )
        valores["ticker"] = valores["ticker"].upper()

        if not re.fullmatch(r"[A-Z0-9.^=-]{1,15}", valores["ticker"]):
            error = "Introduce un ticker válido (máximo 15 caracteres)."

        try:
            fecha = date.fromisoformat(valores["fecha"])
        except ValueError:
            error = error or "Introduce una fecha válida."
        else:
            if fecha > hoy:
                error = error or "La fecha no puede ser futura."

        if not error:
            try:
                datos = descargar_datos(
                    valores["ticker"],
                    (fecha - timedelta(days=3 * 365)).isoformat(),
                    (fecha + timedelta(days=1)).isoformat(),
                )
                datos = calcular_indicadores(datos)
            except ValueError as exc:
                error = str(exc)
            else:
                filas_fecha = [
                    indice.date() <= fecha for indice in datos.index
                ]
                if not any(filas_fecha):
                    error = (
                        "No hay suficientes datos para calcular los indicadores "
                        "en esa fecha."
                    )
                else:
                    fila = datos.loc[filas_fecha].iloc[-1]
                    fecha_resultado = datos.index[filas_fecha][-1].date()
                    indicadores_calculados = [
                        {
                            "nombre": nombre,
                            "valor": int(fila[columna])
                            if columna == "Volume"
                            else float(fila[columna]),
                            "decimales": 0 if columna == "Volume" else 4,
                        }
                        for columna, nombre in (
                            ("Open", "Apertura"),
                            ("High", "Máximo"),
                            ("Low", "Mínimo"),
                            ("Close", "Cierre"),
                            ("Volume", "Volumen"),
                            ("SMA_corta", "Media móvil simple (50 sesiones)"),
                            ("SMA_larga", "Media móvil simple (200 sesiones)"),
                            ("Volatilidad", "Volatilidad (desviación estándar, 20 sesiones)"),
                            ("RSI", "RSI (14 sesiones)"),
                            ("Bollinger_Inferior", "Banda de Bollinger inferior"),
                            ("Bollinger_Media", "Media de Bollinger"),
                            ("Bollinger_Superior", "Banda de Bollinger superior"),
                            ("Volumen_Medio_20", "Volumen medio (20 sesiones)"),
                        )
                    ]

    return render(
        request,
        "indicadores.html",
        {
            "valores": valores,
            "error": error,
            "hoy": hoy.isoformat(),
            "ticker": valores["ticker"],
            "fecha_resultado": fecha_resultado,
            "indicadores": indicadores_calculados,
        },
    )


def grafico_ticker(request):
    """Descarga el histórico OHLCV de un ticker y lo representa como gráfico."""
    hoy = timezone.localdate()
    valores = {
        "ticker": "",
        "fecha_inicio": (hoy - timedelta(days=5 * 365)).isoformat(),
        "fecha_fin": hoy.isoformat(),
        "chart_type": "candlestick",
    }
    if request.method == "POST":
        valores.update(
            {key: request.POST.get(key, "").strip() for key in valores}
        )
        valores["ticker"] = valores["ticker"].upper()

    chart_types = (
        ("candlestick", "Velas japonesas"),
        ("line", "Línea"),
        ("area", "Área"),
        ("bar", "Barras OHLC"),
        ("baseline", "Línea base"),
    )
    error = ""
    datos_grafico = None

    if request.method == "POST":
        if not re.fullmatch(r"[A-Z0-9.^=-]{1,15}", valores["ticker"]):
            error = "Introduce un ticker válido (máximo 15 caracteres)."

        try:
            fecha_inicio = date.fromisoformat(valores["fecha_inicio"])
            fecha_fin = date.fromisoformat(valores["fecha_fin"])
        except ValueError:
            error = error or "Introduce un rango de fechas válido."
        else:
            if fecha_inicio >= fecha_fin:
                error = error or "La fecha de inicio debe ser anterior a la fecha de fin."
            elif fecha_fin > hoy:
                error = error or "La fecha de fin no puede ser futura."

        if valores["chart_type"] not in {tipo for tipo, _ in chart_types}:
            error = error or "Selecciona un tipo de gráfico válido."

        if not error:
            try:
                datos = descargar_datos(
                    valores["ticker"],
                    fecha_inicio.isoformat(),
                    (fecha_fin + timedelta(days=1)).isoformat(),
                )
            except ValueError as exc:
                error = str(exc)
            else:
                if datos.empty:
                    error = "No se encontraron datos para el ticker y período indicados."
                else:
                    datos_grafico = [
                        {
                            "time": indice.strftime("%Y-%m-%d"),
                            "open": float(fila["Open"]),
                            "high": float(fila["High"]),
                            "low": float(fila["Low"]),
                            "close": float(fila["Close"]),
                        }
                        for indice, fila in datos.iterrows()
                    ]

    return render(
        request,
        "grafico_ticker.html",
        {
            "valores": valores,
            "hoy": hoy.isoformat(),
            "error": error,
            "datos_grafico": datos_grafico,
            "chart_types": chart_types,
        },
    )
