"""SINAPI materials share of the residential construction cost per m² by state (input/sinapi_materials.csv).

Source: IBGE, Sinapi, Sidra table 2296: variable 2119 (custo médio m², componente material, moeda corrente) over
variable 48 (custo médio m², moeda corrente), June of each year 2013-2022, mean of the ten ratios. The rest of the
cost is labour on site.

Rows: uf;materials   ('BR' = Brazil)

Usage: python auxiliary/sinapi_materials.py
"""
import pandas as pd
import requests

URL = 'https://apisidra.ibge.gov.br/values/t/2296/n3/all/n1/all/v/{v}/p/{p}'
UF = {11: 'RO', 12: 'AC', 13: 'AM', 14: 'RR', 15: 'PA', 16: 'AP', 17: 'TO', 21: 'MA', 22: 'PI', 23: 'CE', 24: 'RN',
      25: 'PB', 26: 'PE', 27: 'AL', 28: 'SE', 29: 'BA', 31: 'MG', 32: 'ES', 33: 'RJ', 35: 'SP', 41: 'PR', 42: 'SC',
      43: 'RS', 50: 'MS', 51: 'MT', 52: 'GO', 53: 'DF', 1: 'BR'}
MONTHS = ','.join('%d06' % y for y in range(2013, 2023))


def get(v):
    d = pd.DataFrame(requests.get(URL.format(v=v, p=MONTHS), timeout=120).json()[1:])
    d['uf'] = d.D1C.astype(int).map(UF)
    d['V'] = pd.to_numeric(d.V, errors='coerce')
    return d.pivot(index='uf', columns='D3C', values='V')


def main():
    total, materials = get(48), get(2119)
    out = (materials / total).mean(axis=1).rename('materials').round(4)
    print(out.describe().round(3).to_dict())
    out.reset_index().to_csv('input/sinapi_materials.csv', sep=';', index=False)


if __name__ == '__main__':
    main()
