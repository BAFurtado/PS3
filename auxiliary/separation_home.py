"""Census share of men out of a union who live in a relative's household, by area, year and age group, for
SEPARATION_HOME 'relatives' (input/separation_home.csv).

Sources, men in private households of every area (input/ACPs_MUN_CODES.csv):
- Census 2010 sample microdata (local fixed-width files): V0637 lives with a spouse or partner (2 no, but did before),
  V0502 relation to the responsible person (01 responsible, 04 to 14 relatives, 15 to 19 other, 20 individual in a
  collective dwelling, left out), V0640 marital status (4 widowed), V0601 sex, V6036 age, V0010 weight.
- Census 2022 sample microdata, controlled access (~/MyModels/censo2022/controlado): P0280 lives with a spouse or
  partner (same codes), P0170 relation (same codes), P0130 visited unit (01 permanent and 05 improvised private
  dwellings kept), P0160 sex, P0181 age, P0111 weight.

share = men with V0637 / P0280 = 2 who are a relative of the responsible person (04 to 14) / all such men, by area,
year and age group (15, 25, 35, 45, 55, 65+). The 2022 Census has no marital status, so widowers are in both years.
Printed for 2010: the share without widowers.

Rows: acp;year;age;share (age = lower bound of the group)

Usage: python auxiliary/separation_home.py
"""
import glob
import os

import numpy as np
import pandas as pd

MICRODATA_2010 = os.path.expanduser('~/MyModels/censo2010/data/amostra/*/Amostra_Pessoas_{uf}*.txt')
MICRODATA_2022 = os.path.expanduser('~/MyModels/censo2022/controlado/{uf}/Pessoas_{uf}_controlado.csv')
AGES = [15, 25, 35, 45, 55, 65]
RELATIVES = {'%02d' % i for i in range(4, 15)}

codes = pd.read_csv('input/ACPs_MUN_CODES.csv', sep=';').drop_duplicates('cod_mun')
acp_of = dict(zip(codes.cod_mun.astype(str), codes.ACPs))
ufs = sorted({m[:2] for m in acp_of})


def collapse(d, year):
    """Weighted men out of a union by area, age group and whether they live with relatives"""
    d = d.dropna(subset=['age'])
    d = d[d.age >= AGES[0]]
    d = d.assign(acp=d.mun.map(acp_of), age=np.array(AGES)[np.searchsorted(AGES, d.age.astype(int), side='right') - 1],
                 relatives=d.relation.isin(RELATIVES), year=year)
    return d.groupby(['acp', 'year', 'age', 'relatives', 'widowed']).w.sum().reset_index()


parts = []
for uf in ufs:
    for f in glob.glob(MICRODATA_2010.format(uf=uf)):
        rows = []
        with open(f, encoding='latin-1') as fh:
            for line in fh:
                mun = line[:7]
                if mun not in acp_of or line[57] != '1' or line[189] != '2' or line[53:55] == '20':
                    continue
                rows.append((mun, float(line[28:44]) / 1e13, line[53:55], int(line[61:64]), line[193] == '4'))
        parts.append(collapse(pd.DataFrame(rows, columns=['mun', 'w', 'relation', 'age', 'widowed']), 2010))
    for c in pd.read_csv(MICRODATA_2022.format(uf=uf), sep=';', dtype=str, chunksize=500_000,
                         usecols=['P0080', 'P0111', 'P0130', 'P0160', 'P0170', 'P0181', 'P0280']):
        c = c[c.P0080.isin(acp_of) & c.P0130.isin(['01', '05', '1', '5']) & (c.P0160 == '1') & (c.P0280 == '2')]
        parts.append(collapse(pd.DataFrame({'mun': c.P0080, 'w': c.P0111.astype(float),
                                            'relation': c.P0170.str.zfill(2),
                                            'age': pd.to_numeric(c.P0181, errors='coerce'), 'widowed': False}), 2022))
    print(uf, flush=True)

p = pd.concat(parts).groupby(['acp', 'year', 'age', 'relatives', 'widowed']).w.sum().reset_index()
p['rel_w'] = p.w * p.relatives
cells = p.groupby(['acp', 'year', 'age'])[['rel_w', 'w']].sum()
cells['share'] = cells.rel_w / cells.w
cells.share.reset_index().sort_values(['acp', 'year', 'age']).to_csv(
    'input/separation_home.csv', sep=';', index=False, float_format='%.5f')

enmu = ['BAIXADA SANTISTA', 'BRASILIA', 'FORTALEZA', 'GOIANIA', 'MANAUS', 'TERESINA']
print(cells.share.unstack('age').loc[enmu].round(3).to_string())
q = p[(p.year == 2010) & ~p.widowed].groupby(['acp', 'age'])[['rel_w', 'w']].sum()
print('2010 without widowers')
print((q.rel_w / q.w).unstack('age').loc[enmu].round(3).to_string())
print('all areas, men out of a union by age, 2010 and 2022 (weighted, millions)')
print((p.groupby(['year', 'age']).w.sum() / 1e6).unstack('age').round(2).to_string())
