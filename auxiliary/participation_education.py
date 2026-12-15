"""People and economically active people aged 16-69 by municipality, sex, age group and education level, for
PARTICIPATION_EDUCATION (input/participation_education_2010.csv).

Source: IBGE, Censo Demográfico 2010, microdados da amostra, persons file of each state (local copy,
auxiliary/own_account.py CENSUS). Sex V0601 (1 male, 2 female), age V6036, education level V6400 1-4 as
auxiliary/own_account.py (5, não determinado, left out), economically active V6900 = 1, weights V0010. Age groups as
input/participation_2010.csv (16-17, 18-19, the five-year groups 20-24 to 55-59, 60-69), `age_group` the group's first
age.

Rows: cod_mun;gender;age_group;level;pop;active;records (records: sample persons, unweighted).

Usage: python auxiliary/participation_education.py
"""
import os
import sys
from bisect import bisect_right

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from own_account import CENSUS, FILES

OUT = 'input/participation_education_2010.csv'
GROUPS = [16, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60]
SEXES = {'1': 'male', '2': 'female'}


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
                    mun = line[0:7]
                    if mun not in muns:
                        continue
                    age, level = int(line[61:64]), line[157]
                    if not 16 <= age <= 69 or level not in '1234':
                        continue
                    w = float(line[28:44]) / 1e13
                    key = (int(mun), SEXES[line[57]], GROUPS[bisect_right(GROUPS, age) - 1], int(level))
                    pop, active, records = counts.get(key, (0.0, 0.0, 0))
                    counts[key] = (pop + w, active + w * (line[390] == '1'), records + 1)
        print(uf, len(counts), flush=True)
    df = pd.DataFrame([(*k, *v) for k, v in counts.items()],
                      columns=['cod_mun', 'gender', 'age_group', 'level', 'pop', 'active', 'records'])
    df = df.sort_values(['cod_mun', 'gender', 'age_group', 'level'])
    df[['pop', 'active']] = df[['pop', 'active']].round(2)
    df.to_csv(OUT, sep=';', index=False)
    print('wrote', OUT, len(df))


if __name__ == '__main__':
    main()
