"""Dwelling quality classes DPP0-DPP5 by 2010 weighting area, from the Census 2010 Universo by tract (censobr parquet,
~/MyModels/censo2010/tracts) and the IBGE list of 2010 favela tracts (aglomerados subnormais,
~/MyModels/dpp_quali_planhab/AGSN2010Setores.dta). Definitions of set_cens_10_quali.R (Nadalin, 2025) and its
variable list (classificação inadequação v3.xlsx), with each tract in one group, as codigo.ipynb does for 2022:
- favela tracts: DPP0 sewage to rudimentary pit, ditch, river or other, or no bathroom (V019-V023), DPP1 sewage to
  network or septic tank (V017-V018)
- other tracts: DPP0 no bathroom of the dwelling's own (V002 - V024, as V00495 in 2022), DPP2 houses with 1 bathroom (V119, V158), DPP3 apartments with 1 bathroom
  (V197), DPP4 2 bathrooms (V026), DPP5 3 or more (V027-V033).
Writes input/dpp_2010_quali_v2.csv (shares by weighting area, the layout of input/dpp_2010_quali.csv) and prints the
share of permanent private dwellings (V002) the classes cover."""
import pandas as pd

TRACTS = '/home/furtado/MyModels/censo2010/tracts/2010_tracts_Domicilio_v0.5.0.parquet'
AGSN = '/home/furtado/MyModels/dpp_quali_planhab/AGSN2010Setores.dta'
V = lambda *n: ['domicilio01_V%03d' % i for i in n]
cols = ['code_tract', 'code_weighting', 'domicilio01_V002', 'domicilio01_V024'] + V(*range(17, 24)) + V(119, 158, 197) + V(*range(26, 34))
d = pd.read_parquet(TRACTS, columns=cols)
d[cols[2:]] = d[cols[2:]].apply(pd.to_numeric, errors='coerce').fillna(0)
agsn = pd.read_stata(AGSN)
fav = set(agsn.Cod_setor.astype(str))
d['fcu'] = d.code_tract.astype(str).isin(fav)
f = d.fcu
d['DPP0'] = d[V(19, 20, 21, 22, 23)].sum(axis=1).where(f, (d.domicilio01_V002 - d.domicilio01_V024).clip(lower=0))
d['DPP1'] = d[V(17, 18)].sum(axis=1).where(f, 0)
d['DPP2'] = d[V(119, 158)].sum(axis=1).where(~f, 0)
d['DPP3'] = d[V(197)[0]].where(~f, 0)
d['DPP4'] = d[V(26)[0]].where(~f, 0)
d['DPP5'] = d[V(*range(27, 34))].sum(axis=1).where(~f, 0)
classes = ['DPP0', 'DPP1', 'DPP2', 'DPP3', 'DPP4', 'DPP5']
a = d.groupby(d.code_weighting.astype(str))[classes + ['domicilio01_V002']].sum()
print('favela tracts matched', int(f.sum()), 'of', len(fav))
print('classes / V002, all tracts', round(a[classes].sum().sum() / a.domicilio01_V002.sum(), 4))
print('national shares', (a[classes].sum() / a[classes].sum().sum()).round(4).to_dict())
out = a[classes].div(a[classes].sum(axis=1), axis=0).dropna()
out.index.name = 'areap'
out = out.reset_index()[classes + ['areap']]
old = pd.read_csv('input/dpp_2010_quali.csv', dtype={'areap': str})
missing = set(old.areap) - set(out.areap)
print('weighting areas', len(out), 'old', len(old), 'old not in new', len(missing))
out.to_csv('input/dpp_2010_quali_v2.csv', index=False)
