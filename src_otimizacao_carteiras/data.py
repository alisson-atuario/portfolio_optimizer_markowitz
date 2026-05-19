# data.py — Fase 0: download (yfinance) com fallback para dados sintéticos

import numpy as np
import pandas as pd
import yfinance as yf


def _dados_sinteticos(tickers, inicio=None, fim=None, n_dias=252, seed=42):
    """
    Gera retornos log-normais correlacionados simulando setores reais.
    Usado quando yfinance não está disponível.

    Regras de datas:
    - se inicio for informado e fim não, usa inicio + n_dias dias úteis
    - caso contrário, fim deve ser informado
    """
    rng = np.random.default_rng(seed)
    n = len(tickers)

    if inicio is not None and fim is None:
        dates = pd.bdate_range(start=inicio, periods=n_dias)
    else:
        if fim is None:
            fim = pd.Timestamp.now()
            inicio = fim - pd.Timedelta(days=n_dias)
        elif inicio is None:
            inicio = fim - pd.Timedelta(days=n_dias)

        dates = pd.bdate_range(start=inicio, end=fim)
        n_dias = len(dates)
        if n_dias == 0:
            raise ValueError("O intervalo entre 'inicio' e 'fim' não contém dias úteis.")


    mu_anual = np.array([
        0.18, 0.20, 0.17,   # Tech: AAPL, MSFT, GOOGL
        0.12, 0.10, 0.14,   # Financeiro: JPM, BAC, GS
        0.09, 0.07, 0.08,   # Saúde: JNJ, PFE, MRK
        0.06, 0.07,         # Energia: XOM, CVX
        0.08, 0.06, 0.07,   # Consumo: PG, KO, PEP
    ])[:n]

    vol_anual = np.array([
        0.28, 0.26, 0.27,
        0.24, 0.28, 0.26,
        0.18, 0.20, 0.19,
        0.22, 0.23,
        0.16, 0.15, 0.16,
    ])[:n]

    # Correlações intra-setor alto, inter-setor baixo
    rho = np.eye(n)
    setores = [0,0,0, 1,1,1, 2,2,2, 3,3, 4,4,4][:n]
    for i in range(n):
        for j in range(i+1, n):
            r = 0.70 if setores[i] == setores[j] else 0.30
            r += rng.uniform(-0.05, 0.05)
            rho[i,j] = rho[j,i] = np.clip(r, 0.05, 0.95)

    eigvals = np.linalg.eigvals(rho)
    if eigvals.min() < 0:
        rho += np.eye(n) * (-eigvals.min() + 1e-6)

    L = np.linalg.cholesky(rho)
    dt = 1/252
    mu_d  = (mu_anual - 0.5 * vol_anual**2) * dt
    vol_d = vol_anual * np.sqrt(dt)

    Z = rng.standard_normal((n_dias, n))
    ret = mu_d + (Z @ L.T) * vol_d

    return pd.DataFrame(ret, index=dates, columns=tickers)


def preparar_dados(tickers, start=None, end=None, n_dias=252, seed=42, percent_missing=0.2):
    """Tenta yfinance; usa dados sintéticos se bloqueado."""
    if start is not None and end is None:
        dates = pd.bdate_range(start=start, periods=n_dias)
    else:
        if end is None:
            end = pd.Timestamp.now()
            start = end - pd.Timedelta(days=n_dias)
        elif start is None:
            start = end - pd.Timedelta(days=n_dias)

        dates = pd.bdate_range(start=start, end=end)
        n_dias = len(dates)
        if n_dias == 0:
            raise ValueError("O intervalo entre 'start' e 'end' não contém dias úteis.")
    try:
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        precos = raw["Close"].dropna(how="all")
        precos = precos.loc[:, precos.isna().mean() < percent_missing].ffill().dropna()
        if precos.shape[1] < 3:
            raise ValueError("Dados insuficientes")
        retornos = np.log(precos / precos.shift(1)).dropna()
        print(f"[data] yfinance OK: {len(retornos.columns)} ativos")
    except Exception as e:
        print(f"[data] yfinance indisponível ({e}). Usando dados sintéticos.")
        retornos = _dados_sinteticos(tickers, inicio=start, fim=end, n_dias=n_dias, seed=seed)
        precos = 100 * np.exp(retornos.cumsum())

    retornos = retornos.dropna()
    print(f"[data] {len(retornos.columns)} ativos | {len(retornos)} dias úteis")
    return precos, retornos
