"""MCMV-FGTS money per resident by municipality and year, in R$ of 2010 (input/fgts_money_pc.csv), read under
FGTS_FUNDS 'data'.

Source: Ministério das Cidades, MCMV open data, MCMV-FGTS financed units by municipality and year of contract
(view_dados_abertos_fgts_sintetico, new and used units, rows with a municipality code): value financed + subsidy.
Deflated by the IPCA annual mean (Sidra 1737, v2266, 2010 = 1). Population: Census 2010 and 2022 (input/census_population_2010_2022.csv), geometric
interpolation between them, 2022 after. Years 2009 to LAST_YEAR; after LAST_YEAR each municipality holds the mean of
its LAST_YEAR - 2 to LAST_YEAR values. A municipality without contracts in a year has 0.

Rows: cod_mun (6 digits);year;money_pc (R$ of 2010 per resident per year)

Usage: python auxiliary/fgts_money.py <view_dados_abertos_fgts_sintetico csv>
"""
import sys

import numpy as np
import pandas as pd

from mcmv_ceiling import ipca_annual

FIRST_YEAR, LAST_YEAR, END_YEAR = 2009, 2025, 2060


def number(s):
    return pd.to_numeric(s.astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False),
                         errors='coerce').fillna(0.0)


def money(path):
    """Value financed + subsidy by 6-digit municipality code and year of contract, R$ of 2010"""
    s = pd.read_csv(path, sep=';', encoding='latin-1', dtype=str)
    s = s[s.num_ano_financiamento.notna() & s.cod_ibge.notna()].copy()
    s['year'] = s.num_ano_financiamento.astype(int)
    s = s[s.year.between(FIRST_YEAR, LAST_YEAR)]
    s['cod_mun'] = s.cod_ibge.str.zfill(6).astype(int)
    s['money'] = number(s.vlr_financiamento) + number(s.vlr_subsidio)
    s = s.groupby(['cod_mun', 'year']).money.sum().reset_index()
    ipca = ipca_annual()
    s['money'] = s.money / s.year.map(ipca)
    return s


def population():
    """Residents by 6-digit municipality code and year"""
    p = pd.read_csv('input/census_population_2010_2022.csv', sep=';')
    p['cod_mun'] = p.cod_mun.astype(str).str[:6].astype(int)
    rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        t = min(max(year - 2010, 0), 12) / 12
        rows.append(pd.DataFrame({'cod_mun': p.cod_mun, 'year': year,
                                  'pop': p.pop_2010 * (p.pop_2022 / p.pop_2010) ** t}))
    return pd.concat(rows)


def per_resident(m, p):
    d = p.merge(m, on=['cod_mun', 'year'], how='left').fillna({'money': 0.0})
    d['money_pc'] = d.money / d['pop']
    d = d[np.isfinite(d.money_pc)]
    last = d[d.year.between(LAST_YEAR - 2, LAST_YEAR)].groupby('cod_mun').money_pc.mean()
    after = pd.DataFrame([(c, y, v) for c, v in last.items() for y in range(LAST_YEAR + 1, END_YEAR + 1)],
                         columns=['cod_mun', 'year', 'money_pc'])
    return pd.concat([d[['cod_mun', 'year', 'money_pc']], after]).sort_values(['cod_mun', 'year'])


if __name__ == '__main__':
    out = per_resident(money(sys.argv[1]), population())
    out.to_csv('input/fgts_money_pc.csv', sep=';', index=False, float_format='%.4f')
    print(len(out), 'rows')
