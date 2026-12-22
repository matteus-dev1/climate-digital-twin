"""Leitura do CSV de leituras climáticas."""

import pandas as pd

from climate_twin.config import CAMINHO_CSV

VARIAVEIS = ["temperature", "humidity", "pressure", "wind_speed",
             "wind_direction", "precipitation", "solar_radiation"]


def carregar_leituras(n_leituras=None, caminho=CAMINHO_CSV):
    """Lê as primeiras n_leituras do CSV (todas, se n_leituras for None)."""
    return pd.read_csv(caminho, nrows=n_leituras, parse_dates=["timestamp"])


def carregar_serie(caminho=CAMINHO_CSV):
    """Lê o CSV como série horária indexada pelo tempo e recusa dados com buracos.

    Todo o resto do projeto conta linhas como se fossem horas; um buraco deslocaria
    as previsões sem dar erro.
    """
    return verificar_serie(carregar_leituras(caminho=caminho).set_index("timestamp"), caminho)


def verificar_serie(df, origem):
    """Devolve a própria série, ou erro se houver valores vazios ou horas faltando."""
    if df[VARIAVEIS].isna().any().any():
        raise ValueError(f"{origem}: há valores vazios. Rode a coleta novamente.")
    if not (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{origem}: a série horária não é contínua. Rode a coleta novamente.")
    return df
