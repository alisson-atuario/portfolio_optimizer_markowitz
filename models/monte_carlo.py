# monte_carlo.py — Fase 4: simulação GBM com ajuste de convexidade + VaR/CVaR

import numpy as np


def simular_portfolios(mu, sigma, w_baseline, w_ml, n_sim=5000, horizonte=252, alpha=0.05, seed=42):
    """
    Fase 4 completa: GBM multivariado via Cholesky + métricas de risco.

    Parâmetros
    ----------
    mu       : vetor de retornos esperados anualizados (n,)
    sigma    : matriz de covariância anualizada (n, n)
    w_baseline, w_ml : pesos dos portfólios (n,)
    n_sim    : número de simulações
    horizonte: dias úteis simulados
    alpha    : nível de significância para VaR/CVaR

    Retorna
    -------
    dict com retornos acumulados simulados e métricas de risco
    """
    rng = np.random.default_rng(seed)
    n   = len(mu)
    dt  = 1 / 252

    # ── 4B: ajuste de convexidade (Itô) ──────────────────────────────────────
    # drift diário corrigido: μ_adj = (μ - 0.5 × σ²) × dt
    mu_adj      = mu - 0.5 * np.diag(sigma)
    drift_diario = mu_adj * dt

    # ── 4C: decomposição de Cholesky para choques correlacionados ─────────────
    # Adiciona nugget para garantir SPD em caso de matriz quase-singular
    sigma_reg = sigma + np.eye(n) * 1e-8
    L = np.linalg.cholesky(sigma_reg)   # L tal que L @ L.T = Σ

    # Z ~ N(0,I): shape (n_sim, horizonte, n_ativos)
    Z = rng.standard_normal((n_sim, horizonte, n))
    choques = Z @ L.T * np.sqrt(dt)     # choques correlacionados × √dt

    # retornos diários simulados: drift + choque
    retornos_sim = drift_diario + choques   # broadcasting: (n_sim, horizonte, n)

    # ── 4D: retorno acumulado do portfólio (log-returns → exp) ───────────────
    # Retorno log acumulado por ativo ao longo do horizonte
    ret_acum = retornos_sim.sum(axis=1)   # (n_sim, n) — soma temporal

    # Aplicar pesos de cada portfólio
    ret_baseline = ret_acum @ w_baseline  # (n_sim,)
    ret_ml       = ret_acum @ w_ml        # (n_sim,)

    # ── 4F: VaR e CVaR (formato padrão de risco: perdas positivas) ───────────
    def var_cvar_loss(returns, alpha):
        q_return = np.percentile(returns, alpha * 100)
        cvar_return = returns[returns <= q_return].mean()
        var_loss = -q_return
        cvar_loss = -cvar_return
        return q_return, cvar_return, var_loss, cvar_loss

    qret_b, cret_b, var_b, cvar_b = var_cvar_loss(ret_baseline, alpha)
    qret_ml, cret_ml, var_ml, cvar_ml = var_cvar_loss(ret_ml, alpha)

    print(f"[mc] q{alpha:.0%} retorno baseline={qret_b:.4f}  ml={qret_ml:.4f}")
    print(f"[mc] VaR  {(1 - alpha):.0%} (loss) baseline={var_b:.4f}  ml={var_ml:.4f}")
    print(f"[mc] CVaR {(1 - alpha):.0%} (loss) baseline={cvar_b:.4f} ml={cvar_ml:.4f}")

    return {
        "ret_baseline": ret_baseline,
        "ret_ml":       ret_ml,
        "alpha":        alpha,
        "var_baseline": var_b,
        "cvar_baseline":cvar_b,
        "var_ml":       var_ml,
        "cvar_ml":      cvar_ml,
        "var_return_baseline": qret_b,
        "cvar_return_baseline": cret_b,
        "var_return_ml": qret_ml,
        "cvar_return_ml": cret_ml,
    }
