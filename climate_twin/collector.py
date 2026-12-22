"""Baixa dados climáticos horários da Open-Meteo e salva em data/weather_data.csv.

Uso:
    python -m climate_twin.collector                          # 2021 até anteontem, em Natal
    python -m climate_twin.collector --fim 2026-09-24
    python -m climate_twin.collector --lat -23.55 --lon -46.63 --fuso America/Sao_Paulo
"""

import argparse
from datetime import date, timedelta

import pandas as pd
import requests

from climate_twin.config import CAMINHO_CSV, FUSO, LATITUDE, LONGITUDE
from climate_twin.data import verificar_serie

URL = "https://archive-api.open-meteo.com/v1/archive"
URL_ATUAL = "https://api.open-meteo.com/v1/forecast"
DIAS_RECENTES = 40  # cobre a média de 30 dias usada nos insights

# Nome na API -> nome no CSV (a ordem do dicionário define a ordem das colunas)
COLUNAS = {
    "time": "timestamp",
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "surface_pressure": "pressure",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "precipitation": "precipitation",
    "shortwave_radiation": "solar_radiation",
}


class ErroDeColeta(RuntimeError):
    """A Open-Meteo não respondeu ou respondeu algo que não dá para usar."""


def _pedir(url, latitude, longitude, fuso, **periodo):
    """Faz a requisição e devolve os dados horários como DataFrame, com as colunas do CSV."""
    try:
        resposta = requests.get(url, timeout=(10, 120), params={
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(c for c in COLUNAS if c != "time"),
            "timezone": fuso,
            **periodo,
        })
        if resposta.status_code != 200:
            raise ErroDeColeta(f"Erro na API: status {resposta.status_code} - {resposta.text[:200]}")
        return pd.DataFrame(resposta.json()["hourly"])[list(COLUNAS)].rename(columns=COLUNAS)
    except requests.RequestException as erro:
        raise ErroDeColeta(f"Sem resposta da Open-Meteo ({type(erro).__name__}).") from erro
    except (KeyError, ValueError) as erro:
        raise ErroDeColeta("A Open-Meteo respondeu em um formato inesperado.") from erro


def baixar_dados(inicio, fim, latitude=LATITUDE, longitude=LONGITUDE, fuso=FUSO):
    """Histórico entre duas datas."""
    df = _pedir(URL, latitude, longitude, fuso, start_date=inicio, end_date=fim)

    # As horas mais recentes podem ainda não ter sido publicadas: corta só o final vazio
    completas = df.notna().all(axis=1)
    if not completas.any():
        raise ErroDeColeta("A API não devolveu nenhuma leitura completa para o período.")
    return df.loc[:completas[completas].index[-1]]


def baixar_recentes(agora=None, dias=DIAS_RECENTES):
    """Condições atuais: (leituras até a hora cheia mais recente, previsão da API para depois dela).

    São estimativas de modelos meteorológicos para o local, não medições de uma estação.
    """
    df = _pedir(URL_ATUAL, LATITUDE, LONGITUDE, FUSO, past_days=dias, forecast_days=2)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    if agora is None:
        agora = pd.Timestamp.now(tz=FUSO).tz_localize(None)
    agora = agora.floor("h")
    if agora not in df.index:
        raise ErroDeColeta(f"A Open-Meteo não devolveu dados para {agora:%d/%m/%Y %H:%M}.")
    try:
        verificar_serie(df.loc[:agora], "Dados atuais")
    except ValueError as erro:
        raise ErroDeColeta("Os dados atuais da Open-Meteo estão incompletos.") from erro
    return df.loc[:agora], df.loc[agora + pd.Timedelta(hours=1):]


def main():
    parser = argparse.ArgumentParser(prog="python -m climate_twin.collector",
                                     description="Coleta o histórico da Open-Meteo.")
    parser.add_argument("--inicio", default="2021-01-01", help="AAAA-MM-DD")
    parser.add_argument("--fim", default=str(date.today() - timedelta(days=2)), help="AAAA-MM-DD")
    parser.add_argument("--lat", type=float, default=LATITUDE)
    parser.add_argument("--lon", type=float, default=LONGITUDE)
    parser.add_argument("--fuso", default=FUSO)
    parser.add_argument("--saida", default=CAMINHO_CSV, help="arquivo CSV de destino")
    args = parser.parse_args()

    try:
        df = baixar_dados(args.inicio, args.fim, args.lat, args.lon, args.fuso)
    except ErroDeColeta as erro:
        raise SystemExit(str(erro))
    CAMINHO_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False, encoding="utf-8")
    print(f"{len(df)} leituras salvas em {args.saida}")


if __name__ == "__main__":
    main()
