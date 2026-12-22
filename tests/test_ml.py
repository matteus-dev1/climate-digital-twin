"""Previsão e detecção de anomalias."""

import numpy as np
import pandas as pd
import pytest

from climate_twin.ml.anomalies import agrupar_eventos, testar_falhas as medir_falhas
from climate_twin.ml.features import criar_features, mesma_hora_ontem
from climate_twin.ml.insights import (
    classificar_causa, classificar_severidade, descrever_tendencia, montar_insights,
)


def test_features_nao_veem_o_futuro(serie):
    """Alterar o futuro não pode mudar as features de agora."""
    original = serie.head(200)
    alterada = original.copy()
    alterada.iloc[100:] = 0.0
    pd.testing.assert_frame_equal(criar_features(original).iloc[:100], criar_features(alterada).iloc[:100])


@pytest.mark.parametrize("h", [1, 12])
def test_mesma_hora_ontem(serie, h):
    t = serie["temperature"].head(100)
    assert mesma_hora_ontem(t, h).iloc[50] == t.iloc[50 + h - 24]


def test_modelo_supera_todas_as_referencias(pacote):
    for metricas in (pacote.temperatura.metricas, pacote.umidade.metricas):
        referencias = metricas[["Persistência", "Mesma hora ontem", "Regressão linear"]].min(axis=1)
        assert (metricas["Gradient boosting"] < referencias).all()


def test_faixa_de_incerteza_cobre_o_prometido(pacote):
    assert pacote.temperatura.metricas["Cobertura da faixa"].between(0.87, 0.93).all()


def test_chuva_supera_a_frequencia_media(pacote):
    assert pacote.chuva.brier < pacote.chuva.brier_referencia
    assert pacote.chuva.probabilidade.dropna().between(0, 1).all()


def test_detector_pega_sensor_defeituoso_com_poucos_alarmes_falsos(pacote):
    falhas = medir_falhas(pacote.deteccao)["Anomalia"]
    assert falhas[0.0] < 0.03
    assert falhas[3.0] > 0.95
    assert falhas.is_monotonic_increasing


def test_raridade_separa_estado_comum_de_absurdo(pacote):
    meio_dia = pacote.df[pacote.df.index.hour == 12].iloc[[-1]]
    assert pacote.raridade.probabilidade(meio_dia)[0] < 0.05
    absurdo = meio_dia.assign(temperature=41.0, humidity=95.0)
    assert pacote.raridade.probabilidade(absurdo)[0] > 0.9


def test_insights_so_do_teste_e_com_tendencia_a_partir_da_leitura(pacote):
    insights = montar_insights(pacote)
    assert (insights["instante"] >= pacote.inicio_teste).all()
    a = insights.iloc[0]
    assert f"+1h: {pacote.temperatura.previsto.at[a['instante'], 1]:.1f}" in a["tendencia"]


def test_eventos_agrupam_horas_seguidas():
    t = pd.to_datetime(["2026-01-01 05:00", "2026-01-01 01:00", "2026-01-01 02:00", "2026-01-01 08:00"])
    assert [len(e) for e in agrupar_eventos(t)] == [2]
    assert agrupar_eventos([]) == []


def test_regras_dos_insights():
    seco = {"precipitation": 0.0, "solar_radiation": 0.0, "wind_speed": 5.0}
    assert "chuva" in classificar_causa({**seco, "precipitation": 1.0}, 28, 25, 28)
    assert "radiação" in classificar_causa({**seco, "solar_radiation": 800}, 28, 31, 28)
    assert "sem causa" in classificar_causa(seco, 28, 28.5, 27)
    assert classificar_severidade(-3.0, 1.0) == "ALTA"
    assert "queda" in descrever_tendencia(28.0, {1: 27.0, 6: 25.0})
    assert "indisponível" in descrever_tendencia(np.float64(28), {})
