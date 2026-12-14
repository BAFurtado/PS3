"""Employees aged 17-69 by municipality of work, sector and education level, for POSTING_EDUCATION 'municipality'
(input/posting_education_2010.csv).

Source: IBGE, Censo Demográfico 2010, microdados da amostra, persons file of each state (local copy,
auxiliary/own_account.py CENSUS). Filters, education levels, sectors and weights as auxiliary/own_account.py:
employed (V6910 = 1), employees (V6930 = 1, 2, 3), aged 17-69 (V6036), level V6400 1-4, sector from the CNAE
Domiciliar 2.0 division of the main job (V6471), 'Unknown' left out, weights V0010. Municipality of work: the
municipality of residence when the main job is at home or in that municipality (V0660 = 1, 2), V6604 when it is in
another municipality (V0660 = 3); abroad or in more than one municipality (V0660 = 4, 5) left out. Municipalities of
work outside input/ACPs_MUN_CODES.csv left out.

Rows: work_mun;sector;level;persons;records (records: sample persons, unweighted).

Usage: python auxiliary/posting_education.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from own_account import CENSUS, FILES, sector

OUT = 'input/posting_education_2010.csv'


def main():
    muns = set(pd.read_csv('input/ACPs_MUN_CODES.csv', sep=';').cod_mun.astype(str))
    states = {m[:2] for m in muns}
    counts = {}
    for uf, files in FILES.items():
        if str(uf) not in states:
            continue
        for name in files:
            with open(os.path.join(CENSUS, name), encoding='latin-1') as f:
                for line in f:
                    if line[391] != '1' or line[393] not in '123':
                        continue
                    place = line[327]
                    if place in '12':
                        work = line[0:7]
                    elif place == '3':
                        work = line[335:342]
                    else:
                        continue
                    if work not in muns:
                        continue
                    age, level = int(line[61:64]), line[157]
                    if not 17 <= age <= 69 or level not in '1234':
                        continue
                    s = sector(line[203:208])
                    if s == 'Unknown':
                        continue
                    key = (int(work), s, int(level))
                    persons, records = counts.get(key, (0.0, 0))
                    counts[key] = (persons + float(line[28:44]) / 1e13, records + 1)
        print(uf, len(counts), flush=True)
    df = pd.DataFrame([(*k, p, r) for k, (p, r) in counts.items()],
                      columns=['work_mun', 'sector', 'level', 'persons', 'records'])
    df = df.sort_values(['work_mun', 'sector', 'level'])
    df['persons'] = df.persons.round(2)
    df.to_csv(OUT, sep=';', index=False)
    print('wrote', OUT, len(df))


if __name__ == '__main__':
    main()
