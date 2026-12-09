"""Rent step and rooms by dwelling quality class and ACP, Census 2010 sample (households, ~/MyModels/censo2010), for
HOUSE_CLASS_VALUES 'census'. Classes follow auxiliary/dpp_classes_2010.py on the traits the sample records:
0 no bathroom of the dwelling's own (V0205 = 0), 2 house or house in a condominium with 1 bathroom (V4002 11-12),
3 apartment with 1 bathroom (V4002 13), 4 two bathrooms, 5 three or more. Favela tracts are not identified in the
sample, so class 1 (favela, sewage to network or septic tank) takes houses with 1 bathroom and network or septic
sewage (V0207 1-2).
- input/quality_rent_2010.csv: acp; quality (.5, 1, ..., 5); step = 2 x the class's rent per room of renting
  households (V0201 3, V2011 over V0203, weighted sums) over that of class 2, shrunk toward the class's mean over the ACPs by empirical
  Bayes (k = s2 / tau2 as in world.house_values.census_ap_rent); renters (sample households). Cells with no renters
  are left out (the model falls back to the quality label).
- input/quality_rooms_2010.csv: acp; quality; rooms (V0203); weight (V0010), all permanent private dwellings.
Run from the PS3 root."""
import pandas as pd

ROOT = '/home/furtado/MyModels/censo2010/data/amostra/'
FILES = {11: 'RO', 12: 'AC', 13: 'AM', 14: 'RR', 15: 'PA', 16: 'AP', 17: 'TO', 21: 'MA', 22: 'PI', 23: 'CE', 24: 'RN',
         25: 'PB', 26: 'PE', 27: 'AL', 28: 'SE', 29: 'BA', 31: 'MG', 32: 'ES', 33: 'RJ', 41: 'PR', 42: 'SC', 43: 'RS',
         50: 'MS', 51: 'MT', 52: 'GO', 53: 'DF'}
COLS = [(0, 7, 'mun'), (28, 44, 'w'), (55, 57, 'kind'), (57, 58, 'tenure'), (58, 64, 'rent'), (74, 76, 'rooms'),
        (84, 85, 'baths'), (86, 87, 'sewage')]
LABEL = {0: .5, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


def paths(uf):
    if uf == 35:
        return [ROOT + 'SP1/Amostra_Domicilios_35_outras.txt', ROOT + 'SP2-RM/Amostra_Domicilios_35_RMSP.txt']
    return [ROOT + f'{FILES[uf]}/Amostra_Domicilios_{uf}.txt']


def classes(d):
    """Class 0-5 of each dwelling; class 1 dwellings also belong to 2 or 3, so they come back as a second frame"""
    c = pd.Series(-1, index=d.index)
    c[d.baths == 0] = 0
    one = d.baths == 1
    c[one & d.kind.isin(['11', '12'])] = 2
    c[one & (d.kind == '13')] = 3
    c[d.baths == 2] = 4
    c[d.baths >= 3] = 5
    d1 = d[one & d.kind.isin(['11', '12']) & d.sewage.isin(['1', '2'])].assign(cls=1)
    return pd.concat([d.assign(cls=c)[c >= 0], d1])


acps = pd.read_csv('input/ACPs_MUN_CODES.csv', sep=';')
acps['mun'] = acps.cod_mun.astype(str).str[:7]
acp_of = acps.groupby('mun').ACPs.apply(list).to_dict()
rents, rooms = [], []
for uf in sorted({int(m[:2]) for m in acp_of}):
    for p in paths(uf):
        d = pd.read_fwf(p, colspecs=[c[:2] for c in COLS], names=[c[2] for c in COLS], dtype=str)
        d = d[d.mun.isin(acp_of)]
        d = d.assign(w=d.w.astype(float) / 1e13, rent=pd.to_numeric(d.rent, errors='coerce'),
                     rooms=pd.to_numeric(d.rooms, errors='coerce'), baths=pd.to_numeric(d.baths, errors='coerce'))
        d = d.dropna(subset=['baths', 'rooms'])
        d = classes(d)
        d['acp'] = d.mun.map(acp_of)
        d = d.explode('acp')
        rents.append(d[(d.tenure == '3') & (d.rent > 0)])
        rooms.append(d.groupby(['acp', 'cls', 'rooms']).w.sum().reset_index())
        print(p.split('/')[-1], len(d))
r = pd.concat(rents)
r = r[r.rooms > 0]
# Rent per room: the model's size follows rooms, so the step is the value per m² of the class
base = r[r.cls == 2].groupby('acp').apply(lambda x: (x.w * x.rent).sum() / (x.w * x.rooms).sum())
r['x'] = 2 * r.rent / r.rooms / r.acp.map(base)
r['wx'] = r.w * r.rooms
r = r.dropna(subset=['x'])
rows = []
for cls, c in r.groupby('cls'):
    cell = c.groupby('acp').apply(lambda x: pd.Series({'n': len(x), 'm': (x.wx * x.x).sum() / x.wx.sum(),
                                                       'v': x.x.var(ddof=1) if len(x) > 1 else float('nan')}))
    if cls == 2:
        cell['step'] = 2.0
    else:
        # Empirical Bayes toward the class's mean over the ACPs, as world.house_values.census_ap_rent
        n_tot = cell.n.sum()
        mean = (cell.n * cell.m).sum() / n_tot
        spread = cell[cell.n > 1]
        s2 = ((spread.n - 1) * spread.v).sum() / (spread.n - 1).sum()
        observed = (cell.n * (cell.m - mean) ** 2).sum() / n_tot
        tau2 = observed - len(cell) * s2 / n_tot
        k = s2 / tau2 if tau2 > 0 else float('inf')
        cell['step'] = mean if k == float('inf') else (cell.n * cell.m + k * mean) / (cell.n + k)
        print('class', cls, 'mean', round(mean, 2), 'k', round(k, 1))
    cell['quality'] = LABEL[cls]
    rows.append(cell.reset_index())
g = pd.concat(rows).rename(columns={'n': 'renters'})
g[['acp', 'quality', 'step', 'renters']].to_csv('input/quality_rent_2010.csv', sep=';', index=False)
m = pd.concat(rooms).groupby(['acp', 'cls', 'rooms']).w.sum().reset_index()
m['quality'] = m.cls.map(LABEL)
m.rename(columns={'w': 'weight'})[['acp', 'quality', 'rooms', 'weight']].to_csv('input/quality_rooms_2010.csv', sep=';',
                                                                                 index=False)
print(g.pivot(index='acp', columns='quality', values='step').describe().round(2).to_string())
print(g.pivot(index='acp', columns='quality', values='renters').min().to_dict())
