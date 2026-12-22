"""Abre o dashboard sem navegador e passa por todas as telas."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from climate_twin.ml import pipeline

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


@pytest.fixture(scope="module")
def app(pacote):
    """Dashboard com os modelos que a sessão de testes já treinou."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline, "treinar", lambda *a, **k: pacote)
        st.cache_resource.clear()
        at = AppTest.from_file(APP, default_timeout=60).run()
        assert not at.exception
        yield at
    st.cache_resource.clear()


def abrir(app, tela):
    app.session_state["tela"] = tela
    app.run()
    assert not app.exception, tela
    return app


@pytest.mark.parametrize("tela", ["Agora", "Previsão", "What-If", "Anomalias", "Modelo"])
def test_telas_abrem_sem_erro(app, tela):
    assert abrir(app, tela).metric or tela == "What-If"


def test_cenario_pronto_mostra_resultado_e_recomendacao(app):
    abrir(app, "What-If")
    next(b for b in app.button if b.label.startswith("O vento cai")).click().run()
    assert not app.exception
    assert {"Temperatura interna", "Probabilidade de anomalia"} <= {m.label for m in app.metric}
    assert any("Recomendação" in m.value for m in app.markdown)


def test_estado_acompanha_o_relogio_e_sobrevive_a_troca_de_tela(app):
    antes = app.session_state["dia_hora"]
    app.button(key="voltar").click().run()
    depois = app.session_state["dia_hora"]
    assert (antes - depois).total_seconds() == 3600
    abrir(app, "Agora")
    assert app.session_state["dia_hora"] == depois


def test_noite_e_fim_dos_dados(app):
    app.selectbox(key="hora").set_value(23).run()
    for tela in ("Agora", "Previsão", "What-If"):
        abrir(app, tela)
