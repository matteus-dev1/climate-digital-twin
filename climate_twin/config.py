"""Constantes compartilhadas pelo projeto."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_CSV = RAIZ / "data" / "weather_data.csv"

ID_SENSOR = "ENV-01"
LOCAL = "Natal, RN"
LATITUDE, LONGITUDE = -5.795, -35.209
FUSO = "America/Sao_Paulo"  # mesma hora de Natal

# Status térmico do ar externo
LIMITE_ALERTA = 30.0   # °C
LIMITE_CRITICO = 32.0  # °C

# ===== Machine learning =====
HORIZONTES = list(range(1, 13))    # horas à frente (precisa começar em 1 e não ter buracos)
FRACAO_TREINO = 0.6                # 60% treino
FRACAO_CALIBRACAO = 0.2            # 20% calibração (margens e limites); o resto é teste
COBERTURA = 0.90                   # cobertura desejada da faixa de incerteza

# ===== Anomalias =====
QUANTIL_ATENCAO = 0.95     # erro que só 5% das horas normais superam
QUANTIL_ANOMALIA = 0.99    # erro que só 1% das horas normais superam
DURACAO_MINIMA = 2         # anomalias seguidas para contar como evento
PRIOR_ANOMALIA = 0.05      # fração de estados anormais suposta antes de olhar os dados

# ===== Chuva =====
JANELA_CHUVA = 6           # horas
CHUVA_RELEVANTE = 1.0      # mm acumulados na janela

# ===== Regras de causa provável e de severidade =====
LIMITE_CHUVA = 0.1             # mm: a partir daqui considera que está chovendo
LIMITE_RADIACAO = 500          # W/m²: radiação solar forte
LIMITE_VENTO = 20              # km/h: vento forte
LIMITE_VARIACAO = 2.0          # °C: mudança brusca em uma hora
LIMITE_TENDENCIA = 0.5         # °C: variação menor que isso conta como estabilidade
RAZAO_SEVERIDADE_ALTA = 1.5    # erro / limite de anomalia
RAZAO_SEVERIDADE_MEDIA = 1.2
