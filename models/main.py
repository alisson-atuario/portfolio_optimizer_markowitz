# main.py — Orquestrador do pipeline completo

import numpy as np
import pandas as pd

import settings
from data        import preparar_dados
from optimize    import otimizar_baseline, otimizar_ml
from clustering  import calcular_distancia, clusterizar, knn_ativo
from monte_carlo import simular_portfolios
from visualize   import plotar_tudo


def imprimir_carteira(tickers, pesos, label):
    print(f"\n{'─'*45}")
    print(f"  Carteira: {label}")
    print(f"{'─'*45}")
    df = pd.DataFrame({"Ativo": tickers, "Peso": pesos})
    df = df[df["Peso"] > 0.001].sort_values("Peso", ascending=False)
    df["Peso %"] = (df["Peso"] * 100).round(2)
    print(df[["Ativo", "Peso %"]].to_string(index=False))


def run(
    tickers          = settings.DEFAULT_TICKERS,
    start            = settings.DEFAULT_START,
    end              = settings.DEFAULT_END,
    rf               = settings.RISK_FREE_RATE,
    limite_cluster   = settings.LIMITE_CLUSTER,
    n_clusters       = settings.N_CLUSTERS,
    n_sim            = settings.N_SIM,
    horizonte        = settings.HORIZONTE,
    alpha            = settings.ALPHA,
    metodo_distancia = settings.METODO_DISTANCIA,
    output_path      = "resultado.png",
):
    print("\n" + "═"*50)
    print("  OTIMIZADOR DE PORTFÓLIO — MARKOWITZ + ML")
    print("═"*50)

    # ── Fase 0: Dados ─────────────────────────────────────────────────────────
    print("\n[FASE 0] Download e retornos")
    precos, retornos = preparar_dados(tickers, start, end)
    tickers_validos = list(retornos.columns)

    # ── Fase 1: Baseline Markowitz ────────────────────────────────────────────
    print("\n[FASE 1] Otimização baseline (Markowitz)")
    w_baseline, sharpe_b, mu, sigma, vol = otimizar_baseline(retornos, rf)
    imprimir_carteira(tickers_validos, w_baseline, "Baseline")

    # ── Fase 2: Pipeline ML ───────────────────────────────────────────────────
    print("\n[FASE 2] Clustering hierárquico")
    D = calcular_distancia(retornos, metodo=metodo_distancia)
    clusters, Z_linkage = clusterizar(D, n_clusters)

    # KNN opcional — mostra 3 vizinhos do primeiro ativo como exemplo
    knn_ativo(D, tickers_validos, tickers_validos[0], k=3)

    # ── Fase 3: Otimização restrita ───────────────────────────────────────────
    print("\n[FASE 3] Otimização ML-restrita")
    w_ml, sharpe_ml = otimizar_ml(retornos, clusters, rf, limite_cluster)
    imprimir_carteira(tickers_validos, w_ml, "ML-Restrito")

    # Verifica restrições de cluster
    print("\n[FASE 3] Verificação de concentração por cluster:")
    for c in np.unique(clusters):
        soma = w_ml[clusters == c].sum()
        status = "✓" if soma <= limite_cluster + 1e-6 else "✗"
        print(f"  Cluster {c}: {soma:.2%} {status}")

    # ── Fase 4: Monte Carlo ───────────────────────────────────────────────────
    print("\n[FASE 4] Simulação Monte Carlo")
    mc = simular_portfolios(mu, sigma, w_baseline, w_ml, n_sim, horizonte, alpha)

    # ── Fase 5: Output ────────────────────────────────────────────────────────
    print("\n[FASE 5] Comparativo Final")
    print(f"\n{'Métrica':<25} {'Baseline':>12} {'ML-Restrito':>12} {'Δ':>8}")
    print("─" * 60)

    def linha(nome, b, ml, fmt=".4f", pct=False):
        delta = (ml / b - 1) * 100 if b != 0 else float("nan")
        sinal = "+" if delta >= 0 else ""
        if pct:
            print(f"{nome:<25} {b:>12.2%} {ml:>12.2%} {sinal}{delta:>7.1f}%")
        else:
            print(f"{nome:<25} {b:>{12}{fmt}} {ml:>{12}{fmt}} {sinal}{delta:>7.1f}%")

    linha("Sharpe Ratio",         sharpe_b,                  sharpe_ml)
    conf = 1 - alpha
    linha(f"VaR {conf:.0%} (loss)",              mc["var_baseline"],        mc["var_ml"])
    linha(f"CVaR {conf:.0%} (loss)",             mc["cvar_baseline"],       mc["cvar_ml"])
    linha("Max Cluster Weight",
          max(w_baseline[clusters == c].sum() for c in np.unique(clusters)),
          max(w_ml[clusters == c].sum()       for c in np.unique(clusters)),
          pct=True)
    print(f"{'Ativos > 1%':<25} {(w_baseline > 0.01).sum():>12} {(w_ml > 0.01).sum():>12}")

    # Gráficos
    mc["retornos"] = retornos
    mc["limite_cluster"] = limite_cluster
    mc["D"] = D
    mc["rf"] = rf
    plotar_tudo(tickers_validos, w_baseline, w_ml, clusters, Z_linkage, mc, output_path)

    return {
        "tickers":    tickers_validos,
        "w_baseline": w_baseline,
        "w_ml":       w_ml,
        "sharpe_b":   sharpe_b,
        "sharpe_ml":  sharpe_ml,
        "clusters":   clusters,
        "mc":         mc,
    }


if __name__ == "__main__":
    run()
