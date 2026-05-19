# settings.py — parâmetros globais do projeto

# Ativos padrão (S&P 500 diversificado por setor)
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL",   # Tech
    "JPM", "BAC", "GS",        # Financeiro
    "JNJ", "PFE", "MRK",       # Saúde
    "XOM", "CVX",              # Energia
    "PG", "KO", "PEP",         # Consumo
]

DEFAULT_START = "2021-01-01"
DEFAULT_END   = "2024-12-31"
DEFAULT_DAYS    = 252           # dias úteis por ano

RISK_FREE_RATE   = 0.04          # taxa livre de risco anualizada
LIMITE_CLUSTER   = 0.35          # peso máximo por cluster
N_CLUSTERS       = 4             # número de clusters hierárquicos
N_SIM            = 5000          # simulações Monte Carlo
HORIZONTE        = 252           # dias úteis
ALPHA            = 0.05          # nível VaR/CVaR

# Métodos de distância disponíveis: "pearson", "spearman", "mutual_info"
METODO_DISTANCIA = "pearson"
