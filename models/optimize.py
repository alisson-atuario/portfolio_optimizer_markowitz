# optimize.py — Fases 1 e 3: Markowitz baseline + otimização restrita por cluster

import numpy as np
from scipy.optimize import minimize


# ── helpers ──────────────────────────────────────────────────────────────────

def _parametros_markowitz(retornos, rf=0.04):
    """
    Calcula μ, Σ e σ anualizados a partir de retornos diários.
    μ_i = média(r_i) × 252
    Σ   = cov(r) × 252
    σ_i = √(diag(Σ))
    """
    mu = retornos.mean().values * 252
    sigma = retornos.cov().values * 252
    vol = np.sqrt(np.diag(sigma))
    return mu, sigma, vol


def _sharpe_negativo(w, mu, sigma, rf):
    """Função objetivo: −Sharpe (para minimização)."""
    ret_p  = mu @ w
    var_p  = w @ sigma @ w
    return -(ret_p - rf) / np.sqrt(var_p)


def _constraints_base(n):
    """Restrição base: soma dos pesos = 1."""
    return [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]


def _bounds(n):
    """Long-only: 0 ≤ w_i ≤ 1."""
    return [(0, 1)] * n


# ── Fase 1: Baseline Markowitz ────────────────────────────────────────────────

def otimizar_baseline(retornos, rf=0.04):
    """
    Markowitz clássico — maximiza Sharpe sem restrições de grupo.
    Retorna: pesos (array), Sharpe (float), μ, Σ, σ
    """
    mu, sigma, vol = _parametros_markowitz(retornos, rf)
    n = len(mu)
    w0 = np.ones(n) / n  # pesos iniciais iguais

    result = minimize(
        fun=_sharpe_negativo,
        x0=w0,
        args=(mu, sigma, rf),
        method="SLSQP",
        bounds=_bounds(n),
        constraints=_constraints_base(n),
        options={"ftol": 1e-9, "maxiter": 1000},
    )

    if not result.success:
        print(f"[baseline] Aviso: {result.message}")

    w = result.x
    sharpe = -result.fun
    print(f"[baseline] Sharpe = {sharpe:.4f} | Ativos > 1%: {(w > 0.01).sum()}")
    return w, sharpe, mu, sigma, vol


# ── Fase 3: Otimização restrita por cluster ───────────────────────────────────

def _constraints_cluster(n, clusters, limite):
    """
    Gera restrições de concentração por cluster:
        Σ_{i ∈ cluster_c} w_i ≤ limite   ∀c
    """
    ids_unicos = np.unique(clusters)
    constraints = _constraints_base(n)

    for c in ids_unicos:
        idx = np.where(clusters == c)[0]

        def _ineq(w, idx=idx):
            return limite - np.sum(w[idx])   # ≥ 0 → soma ≤ limite

        constraints.append({"type": "ineq", "fun": _ineq})

    return constraints


def otimizar_ml(retornos, clusters, rf=0.04, limite=0.35):
    """
    Markowitz restrito — maximiza Sharpe com teto de concentração por cluster.
    Retorna: pesos (array), Sharpe (float)
    """
    mu, sigma, _ = _parametros_markowitz(retornos, rf)
    n = len(mu)
    w0 = np.ones(n) / n

    constraints = _constraints_cluster(n, clusters, limite)

    result = minimize(
        fun=_sharpe_negativo,
        x0=w0,
        args=(mu, sigma, rf),
        method="SLSQP",
        bounds=_bounds(n),
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 2000},
    )

    if not result.success:
        print(f"[ml] Aviso: {result.message}")

    w = result.x
    sharpe = -result.fun
    print(f"[ml]       Sharpe = {sharpe:.4f} | Ativos > 1%: {(w > 0.01).sum()}")
    return w, sharpe
