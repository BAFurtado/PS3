"""Employees aged 17-69 with a signed work card (com carteira) among all employees, by municipality, education level and
sector, for FGTS_ACCOUNT (input/formal_share_2010.csv).

Source: IBGE, Censo Demográfico 2010, microdados da amostra, persons file of each state (local copy, as
auxiliary/own_account.py). Employed: V6910 = 1. Employees: V6930 = 1, 2, 3 (com carteira, militares e estatutários, sem
carteira; domestic workers included). With a signed work card: V6930 = 1. Education level (V6400 1-4) and sector
(nível 12 from V6471) as auxiliary/own_account.py. Weights V0010.

Rows: cod_mun;level;sector;employees;carteira

Usage: python auxiliary/formal_share.py
"""
import os

import pandas as pd

from own_account import CENSUS, FILES, sector


def main():
    muns = set(pd.read_csv('input/ACPs_MUN_CODES.csv', sep=';').cod_mun.astype(str))
    counts = {}
    for uf, files in FILES.items():
        if not any(m.startswith(str(uf)) for m in muns):
            continue
        for name in files:
            with open(os.path.join(CENSUS, name), encoding='latin-1') as f:
                for line in f:
                    mun = line[0:7]
                    if mun not in muns or line[391] != '1' or line[393] not in '123':
                        continue
                    age, level = int(line[61:64]), line[157]
                    if not 17 <= age <= 69 or level not in '1234':
                        continue
                    w = float(line[28:44]) / 1e13
                    key = (int(mun), int(level), sector(line[203:208]))
                    employees, carteira = counts.get(key, (0.0, 0.0))
                    counts[key] = (employees + w, carteira + w * (line[393] == '1'))
        print(uf, len(counts))
    df = pd.DataFrame([(*k, e, c) for k, (e, c) in counts.items()],
                      columns=['cod_mun', 'level', 'sector', 'employees', 'carteira'])
    df = df.sort_values(['cod_mun', 'level', 'sector'])
    df[['employees', 'carteira']] = df[['employees', 'carteira']].round(2)
    df.to_csv('input/formal_share_2010.csv', sep=';', index=False)


if __name__ == '__main__':
    main()
