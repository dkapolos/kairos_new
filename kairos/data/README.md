# Data directory

Place the required workbooks here before running with real data:

- `national_accounts_by_sector.xlsx` (EU KLEMS)
- `capital_accounts_by_sector.xlsx` (EU KLEMS)
- `CPI2025_Results.xlsx`
- `growth_proj_eci_rankings.csv`
- `MSTI_sept2025.xlsx`, OECD STI workbook (optional)

These files are **not** committed (see `.gitignore`) because of size and source
licensing. WGI, GDP/capita and several nowcast sources are fetched live from
public APIs (World Bank, Eurostat, ECB, OECD) and need no local file.

Without any files, the loader falls back to a fully synthetic panel so the code
still runs and tests pass.
