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

from climate_twin.config import CAMINHO_CSV, LATITUDE, LONGITUDE

URL = "https://archive-api.open-meteo.com/v1/archive"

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


def baixar_dados(inicio, fim, latitude=LATITUDE, longitude=LONGITUDE, fuso="America/Sao_Paulo"):
    """Faz a requisição e devolve os dados horários como DataFrame."""
    resposta = requests.get(URL, timeout=120, params={
        "latitude": latitude,
        "longitude": longitude,
        "start_date": inicio,
        "end_date": fim,
        "hourly": ",".join(c for c in COLUNAS if c != "time"),
        "timezone": fuso,
    })
    if resposta.status_code != 200:
        raise SystemExit(f"Erro na API: status {resposta.status_code} - {resposta.text[:200]}")

    df = pd.DataFrame(resposta.json()["hourly"])[list(COLUNAS)].rename(columns=COLUNAS)

    # As horas mais recentes podem ainda não ter sido publicadas: corta só o final vazio
    completas = df.notna().all(axis=1)
    if not completas.any():
        raise SystemExit("A API não devolveu nenhuma leitura completa para o período.")
    return df.loc[:completas[completas].index[-1]]


def main():
    parser = argparse.ArgumentParser(prog="python -m climate_twin.collector",
                                     description="Coleta o histórico da Open-Meteo.")
    parser.add_argument("--inicio", default="2021-01-01", help="AAAA-MM-DD")
    parser.add_argument("--fim", default=str(date.today() - timedelta(days=2)), help="AAAA-MM-DD")
    parser.add_argument("--lat", type=float, default=LATITUDE)
    parser.add_argument("--lon", type=float, default=LONGITUDE)
    parser.add_argument("--fuso", default="America/Sao_Paulo")
    parser.add_argument("--saida", default=CAMINHO_CSV, help="arquivo CSV de destino")
    args = parser.parse_args()

    df = baixar_dados(args.inicio, args.fim, args.lat, args.lon, args.fuso)
    CAMINHO_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False, encoding="utf-8")
    print(f"{len(df)} leituras salvas em {args.saida}")


if __name__ == "__main__":
    main()
