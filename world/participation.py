"""Who is in the labour force.

An agent aged 17-69 is economically active when its own uniform draw is below the Census 2010 share of active people
for its sex, age group and municipality (input/participation_2010.csv). The draw is fixed per agent, so the same
people stay active as they age, enter as the share rises and leave as it falls. Municipalities without Census
population take the share of the run's municipalities together.

With education (PARTICIPATION_EDUCATION), the share of an agent of education level l is the cell's share times
ratio_l / sum_k mix_k ratio_k, capped at 1: ratio_l is the active share of level l over that of all levels for the sex
and age group in the run's municipalities together, mix_k the cell's population share of level k in the municipality,
or in the run's municipalities together where the municipality has none (Census 2010 sample,
input/participation_education_2010.csv)."""
from bisect import bisect_right
from zlib import crc32

import numpy as np
import pandas as pd

from .own_account import level

FILE = 'input/participation_2010.csv'
EDUCATION = 'input/participation_education_2010.csv'


class Participation:
    def __init__(self, mun_codes, seed, education=False):
        table = pd.read_csv(FILE, sep=';')
        table = table[table.cod_mun.isin([int(m) for m in mun_codes])]
        self.groups = sorted(table.age_group.unique())
        pooled = table.groupby(['gender', 'age_group'])[['pop', 'active']].sum()
        pooled = (pooled.active / pooled['pop']).to_dict()
        self.rates = {}
        for row in table.itertuples():
            rate = row.active / row.pop if row.pop > 0 else pooled[(row.gender, row.age_group)]
            self.rates[(str(row.cod_mun), row.gender, row.age_group)] = rate
        self.seed = seed
        self.draws = {}
        populated = table[table['pop'] > 0]
        self.unemployment = 1 - populated.employed.sum() / populated.active.sum()
        self.by_level = self.education_rates(mun_codes) if education else None

    def education_rates(self, mun_codes):
        table = pd.read_csv(EDUCATION, sep=';')
        table = table[table.cod_mun.isin([int(m) for m in mun_codes])]
        pooled = table.groupby(['gender', 'age_group', 'level'])[['pop', 'active']].sum()
        cells = pooled.groupby(level=['gender', 'age_group']).sum()
        ratio = (pooled.active / pooled['pop']) / (cells.active / cells['pop'])
        pooled_mix = pooled['pop'] / cells['pop']
        local = table.set_index(['cod_mun', 'gender', 'age_group', 'level'])['pop']
        local_mix = local / local.groupby(level=['cod_mun', 'gender', 'age_group']).transform('sum')
        rates = {}
        for (mun, gender, group), rate in self.rates.items():
            if (gender, group) not in cells.index:
                continue
            levels = list(pooled_mix.loc[(gender, group)].index)
            mix = [local_mix.get((int(mun), gender, group, l), 0.0) for l in levels]
            if sum(mix) == 0:
                mix = [pooled_mix[(gender, group, l)] for l in levels]
            norm = sum(m * ratio[(gender, group, l)] for m, l in zip(mix, levels))
            for l in levels:
                rates[(mun, gender, group, l)] = min(1.0, rate * ratio[(gender, group, l)] / norm)
        return rates

    def draw(self, agent):
        if agent.id not in self.draws:
            self.draws[agent.id] = np.random.RandomState([self.seed, crc32(str(agent.id).encode())]).random_sample()
        return self.draws[agent.id]

    def is_active(self, agent):
        if not 16 < agent.age < 70:
            return False
        group = self.groups[bisect_right(self.groups, agent.age) - 1]
        key = (agent.region_id[:7], agent.gender, group)
        if self.by_level is not None:
            rate = self.by_level.get(key + (level(agent),))
            if rate is not None:
                return self.draw(agent) < rate
        return self.draw(agent) < self.rates[key]
