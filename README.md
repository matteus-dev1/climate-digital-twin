# Climate Digital Twin

[![testes](https://github.com/matteus-dev1/climate-digital-twin/actions/workflows/testes.yml/badge.svg)](https://github.com/matteus-dev1/climate-digital-twin/actions/workflows/testes.yml)

Gêmeo digital de um galpão industrial em Natal, RN. Ele acompanha o estado da instalação, prevê as próximas 12 horas, detecta leituras anormais, simula cenários **What-If** e testa cada recomendação antes de sugeri-la.

Os dados climáticos são da [Open-Meteo](https://open-meteo.com/) e chegam ao sistema uma leitura por vez, como se viessem de um sensor (ENV-01). Há dois modos:

- **Histórico:** reproduz qualquer momento desde agosto de 2025 e compara a previsão com o que aconteceu de fato. Funciona sem internet.
- **Ao vivo:** busca as condições atuais de Natal e se atualiza a cada hora. Não precisa de servidor nem de chave de API.

![O gêmeo digital recebendo uma leitura por hora](docs/images/monitoramento.gif)

## O que ele responde

| Pergunta | Tela | Como |
|---|---|---|
| Como está a instalação agora? | **Agora** | Estado atualizado a cada leitura; interior calculado por balanço de energia |
| O que vai acontecer? | **Previsão** | Um modelo por horizonte, de 1 a 12 h, com faixa de incerteza |
| E se o vento cair? E se eu ligar os exaustores? | **What-If** | Simulação do cenário contra a situação sem mudança |
| O que devo fazer? | **Agora** e **What-If** | Combinações de ações simuladas; vence a menor que atinge o menor risco |
| Essa leitura é normal? | **Anomalias** | Leitura comparada com a previsão feita uma hora antes |
| Dá para confiar? | **Modelo** | Erros medidos em dados que os modelos nunca viram |

![Modo Ao vivo, com as condições de Natal em 22/12/2026](docs/images/ao_vivo.png)

![Simulação What-If com queda do vento](docs/images/what_if.png)

## Como rodar

Você precisa do [Git](https://git-scm.com/downloads) e do [Python 3.14](https://www.python.org/downloads/), a versão usada nos testes. Não é preciso chave de API nem baixar dados: o histórico já vem no repositório. Só o modo Ao vivo usa a internet.

**1. Baixe o projeto**

```bash
git clone https://github.com/matteus-dev1/climate-digital-twin.git
cd climate-digital-twin
```

**2. Crie um ambiente isolado, instale as bibliotecas e abra o dashboard**

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run dashboard/app.py
```

Linux e macOS:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run dashboard/app.py
```

O dashboard abre em http://localhost:8501. Na primeira vez, ele treina os modelos, o que leva cerca de 30 segundos. Para encerrar, pressione `Ctrl+C` no terminal.

<details>
<summary>Uso pelo terminal e testes</summary>

Ative o ambiente antes: `.venv\Scripts\Activate.ps1` no Windows ou `source .venv/bin/activate` no Linux e macOS.

```bash
python -m climate_twin.sensor                                # sensor virtual
python -m climate_twin.twin --inicio 2026-03-31 --pausa 0.2  # gêmeo digital
python -m climate_twin.baseline                              # primeiros modelos, do mais simples à regressão
python -m climate_twin.ml                                    # métricas e pior dia de anomalias
python -m climate_twin.ml --instante "2026-03-01 12:00"      # insights e recomendação de um momento
python -m climate_twin.ml --ao-vivo                          # o mesmo, para agora
python -m climate_twin.collector                             # baixa dados atualizados (sobrescreve o CSV)

pip install -r requirements-dev.txt
python -m pytest
```

</details>

## Como funciona

```mermaid
flowchart TD
    A[Open-Meteo<br>histórico ou ao vivo] --> B[Sensor virtual]
    B --> C[Gêmeo digital<br>estado e balanço de energia]
    B --> D[Machine learning<br>previsão e anomalias]
    C --> E[What-If]
    D --> E
    C --> F[Insights]
    D --> F
    E --> G[Recomendações]
```

### Por que o What-If usa física

Um modelo estatístico aprende o que costuma acontecer junto, não o que uma mudança causa. Na primeira versão deste projeto, baixar o vento de 14 para 5 km/h mudava a previsão em cerca de 0,01 °C, e aumentar o sol a *diminuía*.

Por isso, o sistema divide o trabalho. O machine learning prevê o ar externo, e um balanço de energia calcula o que acontece dentro do galpão:

```
C · dTi/dt = K · (Te − Ti) + Q
```

- **Ti** e **Te**: temperaturas interna e externa.
- **C**: quanto calor o galpão guarda por grau. É o que o faz reagir devagar.
- **K**: troca de calor com o exterior. Cresce com o vento e com os exaustores.
- **Q**: calor que entra, do sol no telhado e das máquinas.

Com o vento em 5 km/h ao meio-dia de 24/09/2026 (eram 17 km/h), o galpão fica 2,0 °C mais quente uma hora depois.

## Resultados

Medidos nos últimos 20% da série (agosto de 2025 a setembro de 2026), que não entram no treino nem na calibração.

**Temperatura: erro médio absoluto (°C)**

| Horizonte | Persistência | Mesma hora ontem | Regressão linear | Gradient boosting |
|---|---|---|---|---|
| +1 h | 0,53 | 0,65 | 0,30 | **0,24** |
| +3 h | 1,40 | 0,65 | 0,51 | **0,40** |
| +6 h | 2,49 | 0,65 | 0,57 | **0,49** |
| +12 h | 3,33 | 0,65 | 0,59 | **0,55** |

- **Faixa de incerteza:** calibrada para conter 90% dos valores reais; conteve 89%.
- **Chuva nas próximas 6 h:** erro (Brier) 36% menor que prever sempre a frequência média.
- **Sensor com defeito:** um desvio simulado de 2 °C é marcado como anomalia em 95% das horas. Sem defeito, 2% das horas geram alarme.

**Nos dados mais recentes** (25 de setembro a 22 de dezembro de 2026, cerca de 2.100 horas baixadas depois do treino), o desempenho se manteve: erro de 0,20 °C em 1 h e de 0,51 °C em 12 h, com 1,3% das horas marcadas como anomalia.

![Previsão de 12 horas contra o que aconteceu](docs/images/previsao.png)

## Limitações

- **O interior do galpão é calculado, não medido.** Os parâmetros em `instalacao.py` são valores típicos de um galpão metálico de 200 m². Servem para comparar cenários; para um prédio real, precisam ser ajustados com medições internas.
- **Os dados são estimativas de modelos meteorológicos**, não medições de uma estação no local. Isso vale também para o modo Ao vivo.
- **O modo Ao vivo só coleta com o dashboard aberto.** Ele não guarda as leituras nem envia alertas.
- **O cenário vale pelas 12 horas inteiras.** Ao vivo, vento, sol e chuva futuros vêm da previsão da Open-Meteo. No histórico, vento e sol repetem o dia anterior, e a chuva continua como está.
- **As causas das anomalias são regras simples.** Indicam uma causa provável, não provam a causa.
- **A probabilidade de anomalia** do What-If mede o quanto um estado é incomum para o mês e a hora, supondo que 5% dos estados são anormais.
- **O risco térmico** usa as faixas do índice de calor da NOAA e não substitui uma avaliação de segurança do trabalho.

## Estrutura

```
climate_twin/
├── collector.py       coleta da Open-Meteo, histórica e ao vivo
├── data.py            leitura e verificação da série
├── sensor.py          sensor virtual
├── twin.py            estado do gêmeo digital
├── instalacao.py      balanço de energia, sensação térmica e risco
├── cenarios.py        What-If
├── recomendacoes.py   ações testadas no gêmeo
├── situacao.py        insights do momento atual
├── baseline.py        primeiros modelos, para comparação
├── stats.py           recordes de temperatura
├── config.py          constantes
└── ml/                previsão, anomalias e insights de anomalias
dashboard/             interface em Streamlit
tests/                 testes automatizados
```

## Próximos passos

- Ajustar os parâmetros do galpão com medições internas reais.
- Coletar o tempo todo e guardar as leituras em um banco de séries temporais.
- Receber dados de um sensor físico, como um ESP32.

## Licença e créditos

Código sob a licença MIT; veja [LICENSE](LICENSE). Dados meteorológicos: [Open-Meteo](https://open-meteo.com/), sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
