"""Cores e rótulos usados em todas as telas."""

SUPERFICIE = "#191919"
TINTA = "#efefef"
TINTA_SECUNDARIA = "#9c9c9c"
GRADE = "#303030"
EIXO = "#474747"

# Cada série tem sempre a mesma cor, em qualquer tela
EXTERNO = "#338ced"
INTERNO = "#e76624"
CENARIO = "#00a888"

BOM, AVISO, SERIO, CRITICO = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"

# Nível -> (cor, cor do st.badge, ícone); o ícone evita depender só da cor
NIVEIS = {
    "NORMAL": (BOM, "green", ":material/check_circle:"),
    "ALERTA": (AVISO, "yellow", ":material/warning:"),
    "CRÍTICO": (CRITICO, "red", ":material/error:"),
    "ATENÇÃO": (AVISO, "yellow", ":material/warning:"),
    "ANOMALIA": (CRITICO, "red", ":material/error:"),
    "BAIXO": (BOM, "green", ":material/check_circle:"),
    "MÉDIO": (AVISO, "yellow", ":material/warning:"),
    "ALTO": (SERIO, "orange", ":material/priority_high:"),
    "EXTREMO": (CRITICO, "red", ":material/error:"),
    "BAIXA": (BOM, "green", ":material/check_circle:"),
    "MÉDIA": (AVISO, "yellow", ":material/warning:"),
    "ALTA": (CRITICO, "red", ":material/error:"),
}

ROTULOS = {
    "temperature": ("Temperatura externa", "°C", 1),
    "humidity": ("Umidade externa", "%", 0),
    "pressure": ("Pressão", "hPa", 1),
    "wind_speed": ("Vento", "km/h", 1),
    "wind_direction": ("Direção do vento", "°", 0),
    "precipitation": ("Chuva", "mm/h", 1),
    "solar_radiation": ("Radiação solar", "W/m²", 0),
}


def formatar(coluna, valor):
    _, unidade, casas = ROTULOS[coluna]
    return f"{valor:.{casas}f} {unidade}"
