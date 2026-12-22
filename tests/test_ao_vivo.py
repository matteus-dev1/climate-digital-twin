"""Modo ao vivo, com a API simulada: os testes não dependem da internet."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from climate_twin import collector
from climate_twin.cenarios import montar_contexto, simular
from climate_twin.collector import COLUNAS, ErroDeColeta, baixar_recentes
from climate_twin.config import FUSO
from climate_twin.ml import pipeline
from climate_twin.ml.pipeline import ao_vivo

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
AGORA = pd.Timestamp("2026-09-20 14:00")


class Resposta:
    status_code, text = 200, ""

    def __init__(self, df):
        self.df = df

    def json(self):
        d = self.df.rename(columns={v: k for k, v in COLUNAS.items()})
        horas = {"time": [f"{t:%Y-%m-%dT%H:%M}" for t in d.index]}
        return {"hourly": horas | {c: d[c].tolist() for c in d.columns}}


@pytest.fixture
def api(serie, monkeypatch):
    """Finge que a API devolve o trecho do histórico em volta de AGORA."""
    trecho = serie.loc[AGORA - pd.Timedelta(days=40):AGORA + pd.Timedelta(hours=30)].copy()
    monkeypatch.setattr(collector.requests, "get", lambda *a, **k: Resposta(trecho))
    return trecho


def test_separa_leituras_de_previsao(api):
    leituras, futuro = baixar_recentes(AGORA + pd.Timedelta(minutes=40))
    assert leituras.index[-1] == AGORA
    assert futuro.index[0] == AGORA + pd.Timedelta(hours=1)


def test_falhas_viram_erro_de_coleta(api, monkeypatch):
    with pytest.raises(ErroDeColeta, match="não devolveu dados"):
        baixar_recentes(AGORA + pd.Timedelta(days=10))
    api.iloc[-100, 0] = np.nan
    with pytest.raises(ErroDeColeta, match="incompletos"):
        baixar_recentes(AGORA)

    def sem_rede(*a, **k):
        raise requests.ConnectionError
    monkeypatch.setattr(collector.requests, "get", sem_rede)
    with pytest.raises(ErroDeColeta, match="Sem resposta"):
        baixar_recentes(AGORA)


def test_mesmas_leituras_dao_as_mesmas_previsoes(pacote, api):
    vivo = ao_vivo(pacote, *baixar_recentes(AGORA))
    np.testing.assert_allclose(vivo.temperatura.previsto.loc[AGORA], pacote.temperatura.previsto.loc[AGORA])
    np.testing.assert_allclose(vivo.umidade.previsto.loc[AGORA], pacote.umidade.previsto.loc[AGORA])
    assert vivo.chuva.probabilidade[AGORA] == pytest.approx(pacote.chuva.probabilidade[AGORA])
    assert vivo.deteccao.at[AGORA, "status"] == pacote.deteccao.at[AGORA, "status"]


def test_what_if_usa_a_previsao_externa_so_na_ultima_leitura(pacote, api):
    leituras, futuro = baixar_recentes(AGORA)
    vivo = ao_vivo(pacote, leituras, futuro)
    ctx = montar_contexto(vivo, AGORA)
    assert ctx.previsto["wind_speed"].tolist() == futuro["wind_speed"].head(12).tolist()
    assert len(simular(ctx, {"wind_speed": 5.0}).tabela) == 13

    antes = AGORA - pd.Timedelta(hours=5)
    pd.testing.assert_frame_equal(montar_contexto(vivo, antes).previsto,
                                  montar_contexto(ao_vivo(pacote, leituras), antes).previsto)


@pytest.fixture
def app(pacote, serie, monkeypatch):
    """Dashboard com modelos já treinados e uma API falsa que tem dados para a hora de hoje."""
    agora = pd.Timestamp.now(tz=FUSO).tz_localize(None).floor("h")
    trecho = serie.iloc[-1100:].copy()
    trecho.index = pd.date_range(end=agora + pd.Timedelta(hours=30), periods=len(trecho), freq="h")
    monkeypatch.setattr(collector.requests, "get", lambda *a, **k: Resposta(trecho))
    monkeypatch.setattr(pipeline, "treinar", lambda *a, **k: pacote)
    st.cache_resource.clear()
    yield AppTest.from_file(APP, default_timeout=60).run()
    st.cache_resource.clear()


def usar(app, **estado):
    for chave, valor in estado.items():
        app.session_state[chave] = valor
    app.run()
    assert not app.exception, estado
    return app


def test_dashboard_ao_vivo_em_todas_as_telas_e_volta_ao_historico(app):
    data_historica = app.session_state["dia_hora"]
    for tela in ("Agora", "Previsão", "What-If", "Anomalias", "Modelo"):
        usar(app, modo="Ao vivo", tela=tela)
        assert not app.date_input, "o relógio é só do histórico"
        assert any("próxima leitura" in m.value for m in app.markdown)
    usar(app, modo="Histórico", tela="Agora")
    assert app.session_state["dia_hora"] == data_historica
    assert app.date_input(key="dia").value == data_historica.date()


def test_dashboard_sem_internet_volta_ao_historico(app, monkeypatch):
    def sem_rede(*a, **k):
        raise requests.ConnectionError
    monkeypatch.setattr(collector.requests, "get", sem_rede)
    usar(app, modo="Ao vivo")
    assert "Sem resposta" in app.warning[0].value
    assert app.date_input(key="dia").value
