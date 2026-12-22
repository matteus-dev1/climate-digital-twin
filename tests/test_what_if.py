"""What-If e recomendações."""

import pandas as pd
import pytest

from climate_twin.cenarios import montar_contexto, probabilidade_de_anomalia, simular
from climate_twin.instalacao import RISCOS, Operacao
from climate_twin.recomendacoes import recomendar
from climate_twin.situacao import gerar_insights


@pytest.fixture(scope="module")
def ctx(pacote):
    meio_dia = pacote.df.index[(pacote.df.index.hour == 12) & (pacote.df["precipitation"] == 0)][-1]
    return montar_contexto(pacote, meio_dia)


def interna(ctx, h=1, **mudancas):
    return simular(ctx, mudancas).tabela.at[h, "temp_interna"]


def test_sem_mudanca_o_cenario_e_a_propria_base(ctx):
    iguais = {c: ctx.estado.leitura[c] for c in ("temperature", "wind_speed", "solar_radiation")}
    pd.testing.assert_frame_equal(simular(ctx).tabela, simular(ctx, iguais).tabela)


def test_o_presente_nao_muda(ctx):
    assert interna(ctx, h=0, wind_speed=0.0, temperature=40.0) == ctx.estado.temperatura_interna


def test_sentido_de_cada_mudanca(ctx):
    x, base = ctx.estado.leitura, interna(ctx)
    assert interna(ctx, wind_speed=0.0) > base
    assert interna(ctx, solar_radiation=0.0) < base
    assert interna(ctx, temperature=x["temperature"] + 3) > base
    assert interna(ctx, precipitation=10.0) < base
    umido = simular(ctx, {"humidity": 95.0}).tabela.at[1, "indice_calor"]
    assert umido > simular(ctx).tabela.at[1, "indice_calor"]


def test_efeito_da_temperatura_diminui_com_o_tempo(ctx):
    mais = {"temperature": ctx.estado.leitura["temperature"] + 3}
    efeito = simular(ctx, mais).tabela["temperature"] - simular(ctx).tabela["temperature"]
    assert 0 < efeito[12] < efeito[1] < 3


def test_nao_ha_sol_a_noite(pacote):
    noite = montar_contexto(pacote, pacote.df.index[pacote.df.index.hour == 23][-1])
    with pytest.raises(ValueError, match="sol"):
        simular(noite, {"solar_radiation": 800.0})


def test_variavel_desconhecida_e_recusada(ctx):
    with pytest.raises(ValueError, match="pressure"):
        simular(ctx, {"pressure": 1000.0})


def test_contexto_nao_usa_o_futuro_real(pacote, ctx):
    """Apagar as leituras posteriores não muda nada na simulação."""
    from dataclasses import replace
    cortado = replace(pacote, df=pacote.df.loc[:ctx.instante])
    pd.testing.assert_frame_equal(simular(ctx).tabela, simular(montar_contexto(cortado, ctx.instante)).tabela)


def test_probabilidade_sobe_em_estado_estranho(pacote, ctx):
    estranho = {"temperature": 41.0, "humidity": 95.0}
    assert probabilidade_de_anomalia(pacote, ctx) < 0.1 < probabilidade_de_anomalia(pacote, ctx, estranho)


def test_recomendacao_e_a_menor_que_atinge_o_menor_risco(pacote):
    for instante in pacote.df.loc[pacote.inicio_teste:].index[24::701]:
        r = recomendar(montar_contexto(pacote, instante))
        if r.escolhida is None:
            continue
        nivel = RISCOS.index(r.escolhida.resultado.risco)
        assert nivel <= RISCOS.index(r.nivel)
        assert all(RISCOS.index(a.resultado.risco) >= nivel for a in r.avaliacoes)
        assert r.escolhida.ganho > 0


def test_acao_ja_adotada_nao_e_recomendada(ctx):
    r = recomendar(ctx, {"wind_speed": 3.0}, Operacao(ventilacao_mecanica=5.0))
    assert all("Ventilação" not in a.nome for a in r.avaliacoes)


def test_risco_baixo_dispensa_acao(ctx):
    frio = {"temperature": 18.0, "solar_radiation": 0.0}
    assert recomendar(ctx, frio).escolhida is None


def test_insights_respondem_as_tres_perguntas(pacote, ctx):
    insights = gerar_insights(pacote, ctx, simular(ctx))
    assert len(insights) == 3 and all(insights.values())
