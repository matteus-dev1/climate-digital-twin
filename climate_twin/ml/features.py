"""Features dos modelos: estado atual, passado recente e ciclos do dia e do ano."""

import numpy as np
import pandas as pd

from climate_twin.data import VARIAVEIS

DEFASAGENS = (1, 2, 3)


def criar_features(df):
    """Features conhecidas no instante de cada leitura (nada do futuro entra aqui)."""
    X = df[[v for v in VARIAVEIS if v != "wind_direction"]].copy()

    # Hora e dia como ângulos: 23h fica ao lado de 0h, e 31/12 ao lado de 01/01
    dia = 2 * np.pi * df.index.hour / 24
    ano = 2 * np.pi * df.index.dayofyear / 365.25
    X["hora_sen"], X["hora_cos"] = np.sin(dia), np.cos(dia)
    X["ano_sen"], X["ano_cos"] = np.sin(ano), np.cos(ano)

    # Direção do vento como componentes, pelo mesmo motivo (359° fica ao lado de 0°)
    direcao = np.deg2rad(df["wind_direction"])
    X["vento_leste"] = df["wind_speed"] * np.sin(direcao)
    X["vento_norte"] = df["wind_speed"] * np.cos(direcao)

    for coluna in ("temperature", "humidity"):
        for k in DEFASAGENS:
            X[f"{coluna}_menos_{k}"] = df[coluna].shift(k)
    return X


def mesma_hora_ontem(serie, h):
    """Valor de `serie` 24h antes do horário previsto (leitura + h), já conhecido na leitura."""
    return serie.shift(24 - h)


def dividir(n, fracao_treino, fracao_calibracao):
    """Posições onde começam a calibração e o teste, em ordem cronológica."""
    return int(n * fracao_treino), int(n * (fracao_treino + fracao_calibracao))


def anomalia_sazonal(serie, referencia):
    """Diferença entre a série e a média de mesmo mês e hora no período de referência."""
    media = referencia.groupby([referencia.index.month, referencia.index.hour]).mean()
    chaves = pd.MultiIndex.from_arrays([serie.index.month, serie.index.hour])
    return serie - media.reindex(chaves).to_numpy()
