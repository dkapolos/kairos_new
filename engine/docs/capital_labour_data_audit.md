# Capital–labour and automation: data audit and workflow

Audited read-only on the EU KLEMS workbooks (`national_accounts_by_sector.xlsx`, `capital_accounts_by_sector.xlsx`).
Only derived summaries are recorded here. No raw licensed data is committed or returned.

## What the workbooks contain

58 sector sheets, 37 geographies (national economies plus EU/euro-area aggregates, which are dropped), years 1995–2021.

| Need | Present? | Columns | Coverage |
|---|---|---|---|
| Real capital stock | yes | `Kq_GFCF` (total), `Kq_<asset>` | 1995–2021, 30 national economies, 58 sector codes |
| Capital services | **no** | only stocks | – |
| Investment (real), ICT / non-ICT | yes | `Iq_GFCF`, `Iq_IT`, `Iq_CT`, `Iq_Soft_DB`; non-ICT `Iq_OMach/TraEq/OCon/Rstruc/OIPP/RD` | same |
| Employment, hours | yes | `EMP`, `EMPE`, `H_EMP`, `H_EMPE` | same |
| Labour composition (skills, age) | **no** | – | – |
| Real value added, output | yes | `VA_Q`, `VA_CP`, `GO_Q` | same |
| Labour compensation | yes | `COMP` | same |
| Capital compensation | **no** | `VA_CP − COMP` is a residual that includes mixed income, not used as one | – |
| Capital user cost / rental price | **no** | `Ip_*` are investment-goods price indices only | – |
| Robot, software-adoption, task or AI proxies | **no** | – | – |

ICT capital is `Kq_IT + Kq_CT + Kq_Soft_DB`; non-ICT is `Kq_OMach + Kq_TraEq + Kq_OCon + Kq_Rstruc + Kq_OIPP + Kq_RD`
(cultivated assets excluded). Chain-linked volumes are not exactly additive, so these sums are APPROXIMATE and are always
labelled so (`approximate: true`, narrative wording, validator). A share-weighted alternative aggregation is computed as a
sensitivity check; an ICT ranking or precise ICT growth figure is reported only if the top three agree under both
aggregations and place three is separated from place four by more than 0.5 points a year; otherwise the narrative says
the ordering is not robust and reports none.

## Descriptive analysis (implemented)

`kairos/core/capital_labour.py`. For every country-sector, log-linear trend growth (per year) of real capital,
employment, hours and real value added over the years in 2000–2019 where all four are observed (at least 10 years;
nothing is filled). Capital per worker and per hour follow as differences of trend growth. The sector value is the
median across countries (at least 5), with a 95% bootstrap interval of that median over countries.
Co-movement categories use a ±0.1%/year flat band; employment is the primary labour measure and hours are classified alongside.

Real-workbook result, 19 sections, 24–26 countries each, 9,759 real country-sector-years, 0 synthetic:

* capital up, labour down: A, B, C, D (B also has falling real value added, flagged as an output decline);
* capital up, labour up: E–S (15 sectors); no sector falls in capital.

These are descriptive co-movements. They are not estimated substitution elasticities and not evidence of automation.
Employment and hours classify differently for F (hours fall, employment rises slightly), G and K (hours inside the flat band), and the
structured result carries both categories and a warning.

## Substitution: not estimated

A capital–labour elasticity needs capital and labour quantities, the wage and the **user cost of capital**, over enough
countries and years. The user cost is absent, so the answer is **"Not estimable with the available data"**, with the
missing input named. `estimate_substitution` (within CES factor-demand regression, country-clustered errors) exists
and recovers a known elasticity on synthetic data, but only runs when a `user_cost` series is supplied; it was not run on
the workbook.

## Automation: not assessed

Automation susceptibility needs genuine automation proxies. None exists in the data. ICT capital is reported only as
ICT-capital intensity. The narrative validator rejects "automation potential", causal and elasticity claims.

## Routing

Capital–labour wording routes to skill `capital_labour` (not to resilience, not to discussion-only, which is decided
first). No sector named means all 19 sections; named codes (single, multi) run exactly those; an unsupported code
returns a clarification. Sectors with any synthetic-filled observation are exploratory and excluded from lists, ranking and
the cross-sector correlation. With no workbook the result is `data_unavailable`; the loader's synthetic fallback is never used.
