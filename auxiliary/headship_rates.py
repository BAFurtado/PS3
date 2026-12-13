"""Census headship rates by municipality, sex and five-year age group, 2010 and 2022, for HOUSEHOLD_FORMATION
'headship' (input/headship_rates.csv), and by municipality and year the persons per household and the share of
sons-in-law among the sons- and daughters-in-law living with the household's responsible person
(input/headship_households.csv).

Sources, persons in private households of every area (input/ACPs_MUN_CODES.csv):
- Census 2010 sample microdata (local fixed-width files): V0502 relation to the responsible person (01 responsible,
  07 son- or daughter-in-law, 20 individual in a collective dwelling, left out), V0601 sex (1 male, 2 female), V6036
  age, V0010 weight.
- Census 2022 sample microdata, controlled access (~/MyModels/censo2022/controlado): P0170 relation to the responsible
  person (same codes), P0130 visited unit (01 permanent and 05 improvised private dwellings kept), P0160 sex, P0181 age,
  P0111 weight.

Rates are computed over each area's core (its most populous municipality in 2022) and over its periphery (the other
municipalities), and every municipality takes those of its zone: rate = responsible persons / persons in the zone,
sex and age group (0 to 75+). Persons per household = persons / responsible persons in the zone. Son-in-law share =
male / all sons- and daughters-in-law in the area, the share of couples living in a parent's household that live in
the woman's.

Rows: mun;year;sex;age;rate (sex male / female, age = lower bound of the group)
      mun;year;persons_per_household;son_in_law_share

Usage: python auxiliary/headship_rates.py
"""
import glob
import os

import numpy as np
import pandas as pd

MICRODATA_2010 = os.path.expanduser('~/MyModels/censo2010/data/amostra/*/Amostra_Pessoas_{uf}*.txt')
MICRODATA_2022 = os.path.expanduser('~/MyModels/censo2022/controlado/{uf}/Pessoas_{uf}_controlado.csv')
SEX = {'1': 'male', '2': 'female'}

codes = pd.read_csv('input/ACPs_MUN_CODES.csv', sep=';').drop_duplicates('cod_mun')
acp_of = dict(zip(codes.cod_mun.astype(str), codes.ACPs))
pop = pd.read_csv('input/census_population_2010_2022.csv', sep=';', index_col='cod_mun').pop_2022
core_of = {a: str(g.cod_mun.loc[g.cod_mun.map(pop).idxmax()]) for a, g in codes.groupby('ACPs')}
ufs = sorted({m[:2] for m in acp_of})


def collapse(d, year):
    """Weighted persons by municipality, sex, age group and relation (responsible, son- or daughter-in-law, other)"""
    d = d.dropna(subset=['age'])
    d = d.assign(age=np.minimum(d.age.astype(int) // 5 * 5, 75),
                 relation=np.where(d.relation == '01', '01', np.where(d.relation == '07', '07', '')))
    return d.groupby(['mun', 'sex', 'age', 'relation']).w.sum().reset_index().assign(year=year)


parts = []
for uf in ufs:
    for f in glob.glob(MICRODATA_2010.format(uf=uf)):
        rows = []
        with open(f, encoding='latin-1') as fh:
            for line in fh:
                mun = line[:7]
                if mun not in acp_of or line[53:55] == '20':
                    continue
                rows.append((mun, float(line[28:44]) / 1e13, line[53:55], line[57], int(line[61:64])))
        parts.append(collapse(pd.DataFrame(rows, columns=['mun', 'w', 'relation', 'sex', 'age']), 2010))
    for c in pd.read_csv(MICRODATA_2022.format(uf=uf), sep=';', dtype=str, chunksize=500_000,
                         usecols=['P0080', 'P0111', 'P0130', 'P0160', 'P0170', 'P0181']):
        c = c[c.P0080.isin(acp_of) & c.P0130.isin(['01', '05', '1', '5'])]
        parts.append(collapse(pd.DataFrame({'mun': c.P0080, 'w': c.P0111.astype(float),
                                            'relation': c.P0170.str.zfill(2), 'sex': c.P0160,
                                            'age': pd.to_numeric(c.P0181, errors='coerce')}), 2022))
    print(uf, flush=True)

p = pd.concat(parts).groupby(['mun', 'year', 'sex', 'age', 'relation']).w.sum().reset_index()
p['acp'] = p.mun.map(acp_of)
p['zone'] = np.where(p.mun == p.acp.map(core_of), 'core', 'periphery')
p['sex'] = p.sex.map(SEX)
p['head'] = p.w * (p.relation == '01')
p['in_law'] = p.w * (p.relation == '07')

cells = p.groupby(['acp', 'zone', 'year', 'sex', 'age']).agg(persons=('w', 'sum'), heads=('head', 'sum'))
cells['rate'] = cells.heads / cells.persons
zones = p.groupby(['acp', 'zone', 'year']).agg(persons=('w', 'sum'), heads=('head', 'sum'))
zones['persons_per_household'] = zones.persons / zones.heads
in_law = p.groupby(['acp', 'year', 'sex']).in_law.sum().unstack()
son_in_law = (in_law.male / in_law.sum(axis=1)).rename('son_in_law_share')

muns = pd.DataFrame({'mun': list(acp_of)})
muns['acp'] = muns.mun.map(acp_of)
muns['zone'] = np.where(muns.mun == muns.acp.map(core_of), 'core', 'periphery')
rates = muns.merge(cells.rate.reset_index(), on=['acp', 'zone'])
rates[['mun', 'year', 'sex', 'age', 'rate']].sort_values(['mun', 'year', 'sex', 'age']).to_csv(
    'input/headship_rates.csv', sep=';', index=False, float_format='%.5f')
households = muns.merge(zones.persons_per_household.reset_index(), on=['acp', 'zone']).merge(
    son_in_law.reset_index(), on=['acp', 'year'])
households[['mun', 'year', 'persons_per_household', 'son_in_law_share']].sort_values(['mun', 'year']).to_csv(
    'input/headship_households.csv', sep=';', index=False, float_format='%.5f')

print(zones.persons_per_household.unstack().round(3).to_string())
print(son_in_law.unstack().round(3).to_string())
print(cells.rate.unstack(['year']).groupby(['zone', 'sex', 'age']).mean().round(3).to_string())
