"""Física do galpão, sem dados nem modelos."""

import numpy as np
import pytest

from climate_twin.instalacao import (
    GALPAO, Operacao, classificar_risco, equilibrio, ganhos_de_calor, indice_de_calor, passo,
    troca_termica, umidade_interna,
)

DIA = dict(te=30.0, vento=14.0, solar=720.0)


def test_equilibrio_fecha_o_balanco_de_energia():
    ti = equilibrio(**DIA)
    assert troca_termica(14.0) * (ti - 30.0) == pytest.approx(sum(ganhos_de_calor(720.0)))


def test_solucao_exata_bate_com_integracao_numerica():
    ti, dt = 25.0, 1.0
    for _ in range(3600):
        ti += dt * (troca_termica(14.0) * (30.0 - ti) + sum(ganhos_de_calor(720.0))) / GALPAO.capacidade
    assert passo(25.0, **DIA) == pytest.approx(ti, abs=1e-3)


def test_uma_hora_equivale_a_dois_meios_passos():
    metade = passo(25.0, **DIA, horas=0.5)
    assert passo(metade, **DIA, horas=0.5) == pytest.approx(passo(25.0, **DIA))


def test_sem_calor_o_galpao_tende_a_temperatura_externa():
    op = Operacao(fator_carga=0.0)
    assert passo(40.0, 25.0, 10.0, 0.0, op=op, horas=100) == pytest.approx(25.0)


@pytest.mark.parametrize("mudanca", [
    dict(vento=5.0), dict(solar=1000.0), dict(te=33.0),
])
def test_mudancas_que_aquecem(mudanca):
    assert equilibrio(**{**DIA, **mudanca}) > equilibrio(**DIA)


@pytest.mark.parametrize("op", [
    Operacao(ventilacao_mecanica=5.0), Operacao(fator_carga=0.5), Operacao(fator_sol=0.5),
])
def test_acoes_resfriam_mas_nunca_abaixo_do_ar_externo(op):
    assert DIA["te"] < equilibrio(**DIA, op=op) < equilibrio(**DIA)


def test_chuva_reduz_o_sol_absorvido():
    assert equilibrio(**DIA, chuva=5.0) < equilibrio(**DIA)


def test_umidade_relativa_cai_quando_o_ar_esquenta():
    assert umidade_interna(30.0, 70.0, 30.0) == pytest.approx(70.0)
    assert umidade_interna(30.0, 70.0, 34.0) < 70.0


@pytest.mark.parametrize("fahrenheit, umidade, esperado", [
    (80, 40, 80), (90, 70, 105), (100, 50, 118), (86, 90, 105),
])
def test_indice_de_calor_bate_com_a_tabela_da_noaa(fahrenheit, umidade, esperado):
    c = (fahrenheit - 32) * 5 / 9
    assert indice_de_calor(c, umidade) * 9 / 5 + 32 == pytest.approx(esperado, abs=1.5)


def test_niveis_de_risco():
    assert [classificar_risco(i) for i in (25, 31.9, 32, 41, 54, np.float64(60))] == [
        "BAIXO", "BAIXO", "MÉDIO", "ALTO", "EXTREMO", "EXTREMO"]
