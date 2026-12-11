"""Registry of every data source KAIROS uses — transparency as a feature.

A client deciding whether to trust an answer should see exactly what feeds it.
"""
SOURCES = [
    {"name": "EU KLEMS national accounts", "provider": "local workbook",
     "feeds": "core panel (VA, employment, CPI, ECI, GFCF), 94 analyzable variables",
     "frequency": "annual 1995-2021"},
    {"name": "EU KLEMS capital accounts", "provider": "local workbook",
     "feeds": "investment & capital stock by asset (R&D, IT, software…)",
     "frequency": "annual"},
    {"name": "Eurostat STS (sector activity)", "provider": "Eurostat API",
     "feeds": "nowcast 'activity' per sector", "frequency": "monthly, live"},
    {"name": "Eurostat namq_10_a10", "provider": "Eurostat API",
     "feeds": "quarterly resilience / recovery (5 crises)", "frequency": "quarterly, live"},
    {"name": "Eurostat UNE_RT_M unemployment", "provider": "Eurostat API",
     "feeds": "nowcast crisis signal (inverted)", "frequency": "monthly, live"},
    {"name": "Google Trends", "provider": "pytrends",
     "feeds": "nowcast demand/attention signal", "frequency": "monthly, live"},
    {"name": "GDELT news tone", "provider": "GDELT API",
     "feeds": "nowcast sentiment signal", "frequency": "monthly, live"},
    {"name": "ECB yield curve", "provider": "ECB SDW",
     "feeds": "leading indicator (validated: +1.16 SD pre-crisis)", "frequency": "monthly, live"},
    {"name": "OECD CLI", "provider": "OECD API",
     "feeds": "leading-indicator diagnostic", "frequency": "monthly, live"},
    {"name": "World Bank WGI", "provider": "World Bank API",
     "feeds": "governance vs resilience tests", "frequency": "annual, live"},
    {"name": "World Bank GDP per capita (PPP)", "provider": "World Bank API",
     "feeds": "convergence test", "frequency": "annual, live"},
    {"name": "Eurostat STS_TRTU_M retail trade", "provider": "Eurostat API",
     "feeds": "nowcast demand signal", "frequency": "monthly, live"},
    {"name": "ECB credit spread (all-issuer vs AAA govt yields)", "provider": "ECB SDW",
     "feeds": "nowcast credit-risk signal", "frequency": "monthly, live"},
    {"name": "Economic Policy Uncertainty index", "provider": "policyuncertainty.com",
     "feeds": "nowcast uncertainty signal", "frequency": "monthly, live"},
    {"name": "ECB CISS (Composite Indicator of Systemic Stress)", "provider": "ECB SDW",
     "feeds": "nowcast systemic-stress signal", "frequency": "daily→monthly, live"},
    {"name": "IMF WEO real GDP growth", "provider": "IMF DataMapper API",
     "feeds": "nowcast forward-looking growth signal (incl. IMF forecasts)",
     "frequency": "annual, live"},
    {"name": "Euro Stoxx 50 realized volatility", "provider": "Yahoo Finance (yfinance)",
     "feeds": "nowcast market-stress signal", "frequency": "daily→monthly, live"},
    {"name": "News aggregator (Google News, GDELT DOC API, ECB press RSS)",
     "provider": "kairos/core/news_aggregator.py",
     "feeds": "LLM-extracted headlines/sentiment for chat context + nowcast "
              "'news_sentiment' signal (once enough history has accumulated)",
     "frequency": "batch-refreshed periodically, persisted (not per-request live)"},
    {"name": "Eurostat SBS (sbs_na_ind_r2 / sbs_na_dt_r2 / sbs_na_con_r2 / sbs_na_1a_se_r2)",
     "provider": "Eurostat API",
     "feeds": "sector-specific Revealed Comparative Advantage (RCA) index, weighted "
              "into the country ranking so it reflects specialization, not only NPV",
     "frequency": "annual, live"},
    {"name": "Eurostat business demography (bd_size)", "provider": "Eurostat API",
     "feeds": "enterprise birth/death rate context alongside the RCA index",
     "frequency": "annual, live"},
    {"name": "Eurostat bilateral trade (EXT_TEC03)", "provider": "Eurostat API",
     "feeds": "top export/import partner countries per broad sector group "
              "(value-chain/target-market context in the narrative)",
     "frequency": "annual, live"},
    {"name": "OECD FDI flows by economic activity (DF_FDI_FLOW_IND, BMD4)",
     "provider": "OECD SDMX API",
     "feeds": "net FDI inflow context per sector/country (flow direction, NOT a "
              "greenfield-vs-M&A split — no public source publishes that) + an "
              "LSTM forecaster covariate", "frequency": "annual, live (disk-cached "
              "30 days — OECD rate-limits at ~20 req/hr)"},
]


def registry_text() -> str:
    return " · ".join(f"{s['name']} ({s['frequency']}) → {s['feeds']}" for s in SOURCES)
