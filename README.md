# Otimizador de Portfólio com Restrição por Clusters

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

![Comparação das carteiras Markowitz vs Cluster-Restrito](reports/figures/markowitz_portfolio_optimization.png)


Este projeto é um laboratório prático de **otimização de carteiras** que compara, lado a lado, uma solução clássica (Markowitz) com uma versão “mais robusta” para uso real: **Markowitz com limites de concentração por grupos de ativos similares (clusters)**.

Ele foi pensado para ajudar você a responder perguntas do mundo real como:
- Quanto eu ganho (ou perco) ao trocar performance “ótima” por **diversificação e governança**?
- Minha carteira está concentrada em um único tema/fator sem eu perceber?
- O que muda quando eu controlo concentração por grupos (setores/estilos) em vez de controlar apenas por ativo?

O pipeline inclui:
- **Baseline Markowitz**: maximização de Sharpe com restrições long-only (0 ≤ w ≤ 1).
- **Clustering hierárquico**: identifica grupos de ativos similares via distâncias (Pearson/Spearman/Mutual Information).
- **Otimização restrita por cluster**: impõe teto de concentração por cluster (ex.: 35% por grupo).
- **Simulação Monte Carlo (GBM)**: avalia distribuição de resultados e métricas de risco (VaR/CVaR).
- **Painéis de visualização**: um painel executivo (decisão) e um técnico (diagnóstico e explicação).

---

## Como rodar (rápido)

### 1) Instalar dependências

Pelo Makefile:

```bash
make requirements
```

Ou manualmente:

```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
```

### 2) Rodar o notebook de experimentos

Abra `notebooks/run.ipynb` e execute as células.

O notebook:
- carrega `src_otimizacao_carteiras/` e `models/` no `sys.path`
- roda o pipeline completo
- salva imagens (`resultado.png` e `resultado_diagnostico.png`)

### 3) Rodar o pipeline como script

```bash
python models/main.py
```

### 4) Rodar o dashboard (Streamlit)

O dashboard permite explorar interativamente:
- pesos (baseline vs ML-restrito),
- clustering (heatmaps, dendrograma, MDS 2D),
- Monte Carlo (distribuição, VaR/CVaR),
- fronteira eficiente (amostrada).

Pelo diretório raiz do projeto:

```bash
streamlit run src_otimizacao_carteiras/app.py
```

Se `streamlit`/`plotly` não estiverem instalados no seu ambiente, instale-os no mesmo ambiente em que você roda o projeto.

---

## O que o pipeline faz (visão geral)

1) **Dados**: baixa preços via Yahoo Finance (yfinance). Se falhar, usa dados sintéticos.
2) **Retornos**: calcula log-retornos diários e anualiza parâmetros (μ e Σ).
3) **Baseline (Markowitz)**: otimiza pesos maximizando Sharpe com restrições long-only.
4) **Clustering**: calcula matriz de distância (Pearson/Spearman/Mutual Information) e faz Ward linkage.
5) **ML-Restrito**: reotimiza Markowitz impondo teto de concentração por cluster (ex.: 35%).
6) **Monte Carlo (GBM)**: simula retornos no horizonte e calcula VaR/CVaR.
7) **Visualizações**:
   - Painel executivo: pesos, série de wealth, drawdown, volatilidade rolling e resumo de métricas.
   - Painel técnico: dendrograma, clusters em 2D (MDS), correlação ordenada, fronteira eficiente (amostrada) e risco por cluster.

---

## Saídas geradas

- `resultado.png`: painel executivo (comparação baseline vs ML-Restrito).
- `resultado_diagnostico.png`: painel técnico (diagnósticos do clustering e da otimização).
- `src_otimizacao_carteiras/app.py`: dashboard interativo (Streamlit) para exploração dos resultados.

---

## Configurações importantes

Os principais parâmetros ficam em `models/settings.py` (quando rodando `models/main.py`) e podem ser sobrescritos no notebook.

Parâmetros típicos:
- `DEFAULT_TICKERS`: lista de ativos
- `DEFAULT_START` / `DEFAULT_END`: período histórico (se `None`, usa janelas baseadas em `n_dias`)
- `LIMITE_CLUSTER`: teto de peso por cluster (ex.: 0.35)
- `N_CLUSTERS`: número de clusters
- `N_SIM`: número de simulações Monte Carlo
- `HORIZONTE`: horizonte em dias úteis (ex.: 252, 504)
- `ALPHA`: cauda para VaR/CVaR (ex.: 0.05)
- `METODO_DISTANCIA`: `pearson`, `spearman`, `mutual_info`

---

## Interpretação de VaR/CVaR neste projeto

- As simulações geram uma distribuição de **retornos acumulados (log)** do portfólio.
- O projeto calcula o quantil `qα` do retorno e reporta VaR/CVaR como **loss** (perda), por padrão de risco:
  - `VaR(loss) = max(0, -qα(retorno))`
  - `CVaR(loss) = max(0, -E[retorno | retorno <= qα])`

Se o `qα` do retorno for positivo, o VaR(loss) tende a 0 (não há perda nem na cauda considerada, dado o modelo).

---

## Organização do projeto

```
otimizacao_carteiras/
├── Makefile
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env
├── data/
│   ├── external/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── docs/
│   ├── mkdocs.yml
│   ├── README.md
│   └── docs/
│       ├── index.md
│       └── getting-started.md
├── models/
│   ├── main.py          <- Orquestrador do pipeline (script)
│   ├── settings.py      <- Parâmetros padrão do pipeline
│   ├── optimize.py      <- Markowitz baseline e ML-Restrito (SLSQP)
│   ├── clustering.py    <- Distâncias e clustering hierárquico
│   └── monte_carlo.py   <- Simulação GBM + VaR/CVaR
├── notebooks/
│   └── run.ipynb        <- Notebook principal para experimentos
├── references/
│   └── backup/          <- Versões antigas/arquivadas (não é parte do core)
├── reports/
│   └── figures/
├── src_otimizacao_carteiras/
│   ├── __init__.py
│   ├── app.py           <- Dashboard Streamlit (exploração interativa)
│   ├── config.py        <- Caminhos e carregamento de .env
│   ├── data.py          <- Download (yfinance) + fallback sintético
│   ├── visualize.py     <- Painéis de visualização (executivo + técnico)
│   ├── dataset.py       <- Template de pipeline (cookiecutter)
│   ├── features.py      <- Template de pipeline (cookiecutter)
│   └── modeling/
│       ├── train.py     <- Template (typer/loguru/tqdm)
│       └── predict.py   <- Template (typer/loguru/tqdm)
└── tests/
    └── test_data.py     <- Teste placeholder (ajustar para testes reais)
```

---

## Desenvolvimento

### Lint/format

```bash
make lint
make format
```

### Testes

```bash
make test
```
