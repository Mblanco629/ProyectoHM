"""Vistas HTTP para analizar las estrategias de trading."""

import re
from datetime import date, timedelta

from django.shortcuts import render
from django.utils import timezone

from .EstrategiaV1 import ejecutar_estrategia_completa as ejecutar_estrategia_v1
from .EstrategiaV2 import ejecutar_estrategia as ejecutar_estrategia_v2
from .EstrategiaV3 import ejecutar_estrategia


def estrategia3(request):
    """Valida ticker y fecha, ejecuta la estrategia V3 y muestra sus métricas.

    El formulario utiliza la fecha recibida como fecha de corte y analiza los
    cinco años anteriores. La fecha final se amplía un día para incluir la
    fecha seleccionada en la consulta histórica. En una petición GET muestra
    el formulario; en un POST conserva los valores, valida los datos y presenta
    los resultados o el mensaje de error en ``estrategia3.html``.
    """
    ticker = ""
    fecha = timezone.localdate().isoformat()
    error = ""
    metricas = None

    if request.method == "POST":
        ticker = request.POST.get("ticker", "").strip().upper()
        fecha = request.POST.get("fecha", "").strip()

        if not re.fullmatch(r"[A-Z0-9.^=-]{1,15}", ticker):
            error = "Introduce un ticker válido (máximo 15 caracteres)."
        else:
            try:
                fecha_corte = date.fromisoformat(fecha)
            except ValueError:
                error = "Introduce una fecha válida."
            else:
                if fecha_corte > timezone.localdate():
                    error = "La fecha no puede ser futura."
                else:
                    try:
                        resultado = ejecutar_estrategia(
                            ticker,
                            fecha_corte - timedelta(days=5 * 365),
                            fecha_corte + timedelta(days=1),
                        )
                    except ValueError as exc:
                        error = str(exc)
                    else:
                        modelo_ia = resultado["modelo_ia"]
                        metricas = {
                            **resultado,
                            "rentabilidad_entrenamiento_pct": (
                                resultado["rentabilidad_entrenamiento"] * 100
                            ),
                            "rentabilidad_prueba_pct": (
                                resultado["rentabilidad_prueba"] * 100
                            ),
                            "accuracy_validacion_pct": (
                                modelo_ia["accuracy_validacion"] * 100
                            ),
                            "probabilidad_alza_actual_pct": (
                                modelo_ia["probabilidad_alza_actual"] * 100
                            ),
                        }

    return render(
        request,
        "estrategias/estrategia3.html",
        {"ticker": ticker, "fecha": fecha, "error": error, "metricas": metricas},
    )


def estrategia_v2(request):
    """Muestra el formulario de la estrategia V2 y ejecuta el análisis enviado.

    Valida el ticker, el intervalo de fechas y el orden de los períodos de las
    medias móviles antes de llamar a ``EstrategiaV2.ejecutar_estrategia``.
    Cuando el análisis termina, entrega sus rentabilidades, probabilidad,
    última señal y gráfico a ``estrategiav2.html``. Para el formulario o los
    errores de entrada utiliza ``estrategia_v2.html``.
    """
    hoy = timezone.localdate()
    valores = {
        "ticker": "",
        "fecha_inicio": (hoy - timedelta(days=5 * 365)).isoformat(),
        "fecha_fin": hoy.isoformat(),
        "periodo_media_corta": "50",
        "periodo_media_larga": "200",
    }

    if request.method == "POST":
        valores.update(
            {key: request.POST.get(key, "").strip() for key in valores}
        )
        valores["ticker"] = valores["ticker"].upper()

    error = ""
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

        try:
            periodo_media_corta = int(valores["periodo_media_corta"])
            periodo_media_larga = int(valores["periodo_media_larga"])
        except ValueError:
            error = error or "Los períodos de las medias deben ser números enteros."
        else:
            if periodo_media_corta < 1 or periodo_media_larga < 1:
                error = error or "Los períodos de las medias deben ser positivos."
            elif periodo_media_corta >= periodo_media_larga:
                error = error or "La media corta debe tener un período menor que la larga."

        if not error:
            try:
                (
                    grafico,
                    rentabilidad_mercado,
                    rentabilidad_estrategia,
                    probabilidad_subida,
                    ultima_senal_trading,
                ) = ejecutar_estrategia_v2(
                    valores["ticker"],
                    fecha_inicio.isoformat(),
                    fecha_fin.isoformat(),
                    periodo_media_corta=periodo_media_corta,
                    periodo_media_larga=periodo_media_larga,
                )
            except ValueError as exc:
                error = str(exc)
            else:
                senales = {1: "COMPRA", -1: "VENTA", 0: "MANTENER"}
                return render(
                    request,
                    "estrategias/estrategiav2.html",
                    {
                        "ticker": valores["ticker"],
                        "valores": valores,
                        "rentabilidad_mercado": rentabilidad_mercado,
                        "rentabilidad_estrategia": rentabilidad_estrategia,
                        "probabilidad_subida_pct": probabilidad_subida * 100,
                        "ultima_senal_trading": senales.get(
                            ultima_senal_trading, "DESCONOCIDA"
                        ),
                        "grafico": grafico,
                    },
                )

    return render(
        request,
        "estrategias/estrategia_v2.html",
        {"valores": valores, "error": error, "hoy": hoy.isoformat()},
    )


def estrategia_v1(request):
    """Valida el formulario V1 y muestra las métricas y el gráfico del backtest."""
    hoy = timezone.localdate()
    valores = {
        "ticker": "",
        "fecha_inicio": (hoy - timedelta(days=5 * 365)).isoformat(),
        "fecha_fin": hoy.isoformat(),
        "rsi_entrada": "30",
        "rsi_salida": "70",
        "probabilidad_minima": "50",
        "probabilidad_maxima_venta": "30",
        "periodo_media_corta": "50",
        "periodo_media_larga": "200",
    }

    if request.method == "POST":
        valores.update(
            {key: request.POST.get(key, "").strip() for key in valores}
        )
        valores["ticker"] = valores["ticker"].upper()

    error = ""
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

        try:
            rsi_entrada = float(valores["rsi_entrada"])
            rsi_salida = float(valores["rsi_salida"])
            probabilidad_minima = float(valores["probabilidad_minima"]) / 100
            probabilidad_maxima_venta = (
                float(valores["probabilidad_maxima_venta"]) / 100
            )
            periodo_media_corta = int(valores["periodo_media_corta"])
            periodo_media_larga = int(valores["periodo_media_larga"])
        except ValueError:
            error = error or "Revisa los valores numéricos del formulario."
        else:
            if not 0 <= rsi_entrada <= 100 or not 0 <= rsi_salida <= 100:
                error = error or "Los umbrales de RSI deben estar entre 0 y 100."
            elif not 0 <= probabilidad_minima <= 1 or not 0 <= probabilidad_maxima_venta <= 1:
                error = error or "Las probabilidades deben estar entre 0 y 100."
            elif periodo_media_corta < 1 or periodo_media_larga < 1:
                error = error or "Los períodos de las medias deben ser positivos."
            elif periodo_media_corta >= periodo_media_larga:
                error = error or "La media corta debe tener un período menor que la larga."

        if not error:
            try:
                (
                    grafico,
                    rentabilidad_mercado,
                    rentabilidad_estrategia,
                    probabilidad_subida,
                    ultima_senal_trading,
                    grafico_tecnico,
                    rentabilidad_mercado_tecnica,
                    rentabilidad_tecnica,
                    ultima_senal_tecnica,
                ) = ejecutar_estrategia_v1(
                    valores["ticker"],
                    fecha_inicio.isoformat(),
                    fecha_fin.isoformat(),
                    rsi_entrada=rsi_entrada,
                    rsi_salida=rsi_salida,
                    probabilidad_minima=probabilidad_minima,
                    probabilidad_maxima_venta=probabilidad_maxima_venta,
                    periodo_media_corta=periodo_media_corta,
                    periodo_media_larga=periodo_media_larga,
                )
            except ValueError as exc:
                error = str(exc)
            else:
                senales = {1: "COMPRA", -1: "VENTA", 0: "MANTENER"}
                return render(
                    request,
                    "estrategias/estrategiav1.html",
                    {
                        "ticker": valores["ticker"],
                        "valores": valores,
                        "rentabilidad_mercado": rentabilidad_mercado,
                        "rentabilidad_estrategia": rentabilidad_estrategia,
                        "probabilidad_subida_pct": probabilidad_subida * 100,
                        "ultima_senal_trading": senales.get(
                            ultima_senal_trading, "DESCONOCIDA"
                        ),
                        "grafico": grafico,
                        "rentabilidad_mercado_tecnica": (
                            rentabilidad_mercado_tecnica
                        ),
                        "rentabilidad_tecnica": rentabilidad_tecnica,
                        "ultima_senal_tecnica": senales.get(
                            ultima_senal_tecnica, "DESCONOCIDA"
                        ),
                        "grafico_tecnico": grafico_tecnico,
                    },
                )

    return render(
        request,
        "estrategias/estrategiasV1.html",
        {"valores": valores, "error": error, "hoy": hoy.isoformat()},
    )
