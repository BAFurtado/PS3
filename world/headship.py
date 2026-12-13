"""HOUSEHOLD_FORMATION 'headship': each municipality's target number of households is the sum, over sex and five-year
age group, of the Census headship rate of its zone times the model's persons in that group (input/headship_rates.csv,
2010 and 2022, linear in between, 2022 after). A couple whose partners both live with other adults forms a household
of its own only while the municipality is below its target, else it moves into the woman's household at the Census
share of sons-in-law (input/headship_households.csv) and into the man's otherwise. While a municipality is below its
target after the month's unions, a twelfth of the shortfall leaves home: adults 21 or older not in a union, and
couples, who live with an older adult, drawn in proportion to the sum of their members' headship rates. A unit that
finds no house stays where it was. Immigrant households take the Census persons per household of their zone."""
import math

import numpy as np
import pandas as pd

from world.population import household_income, savings_share, settle, take_savings

AGES = np.arange(0, 80, 5)


class Headship:
    RATES = 'input/headship_rates.csv'
    HOUSEHOLDS = 'input/headship_households.csv'

    def __init__(self, sim):
        self.sim = sim
        muns = {str(m) for m in sim.geo.mun_codes}
        r = pd.read_csv(self.RATES, sep=';', dtype={'mun': str})
        r = r[r.mun.isin(muns)]
        h = pd.read_csv(self.HOUSEHOLDS, sep=';', dtype={'mun': str}).set_index(['mun', 'year'])
        missing = muns - set(r.mun)
        if missing:
            raise ValueError("HOUSEHOLD_FORMATION 'headship' has no Census rates for %s" % sorted(missing))
        # rates[mun][year][sex]: rate by age group
        self.rates = {mun: {y: {s: gs.sort_values('age').rate.values for s, gs in gy.groupby('sex')}
                            for y, gy in g.groupby('year')} for mun, g in r.groupby('mun')}
        self.households = h
        self.target = {}
        self.count = {}

    def weight(self):
        """Weight of 2022 in the interpolation between the 2010 and 2022 Census values"""
        t = self.sim.clock.year + (self.sim.clock.months - 1) / 12
        return min(max((t - 2010) / 12, 0.0), 1.0)

    def rate(self, mun, sex, age):
        w = self.weight()
        g = min(age // 5, len(AGES) - 1)
        r = self.rates[mun]
        return (1 - w) * r[2010][sex][g] + w * r[2022][sex][g]

    def household_value(self, mun, column):
        w = self.weight()
        return (1 - w) * self.households.loc[(mun, 2010), column] + w * self.households.loc[(mun, 2022), column]

    def persons_per_household(self, mun):
        return self.household_value(mun, 'persons_per_household')

    def update(self):
        """This month's target and number of households by municipality"""
        w = self.weight()
        target, count = {}, {}
        for family in self.sim.families.values():
            if family.region_id is None:
                continue
            mun = family.region_id[:7]
            count[mun] = count.get(mun, 0) + 1
            r = self.rates[mun]
            for m in family.members.values():
                s = m.gender.lower()
                g = min(m.age // 5, len(AGES) - 1)
                target[mun] = target.get(mun, 0.0) + (1 - w) * r[2010][s][g] + w * r[2022][s][g]
        self.target, self.count = target, count

    def below(self, mun):
        return self.count.get(mun, 0) < self.target.get(mun, 0.0)

    def formed(self, family):
        """A new household settled"""
        mun = family.region_id[:7]
        self.count[mun] = self.count.get(mun, 0) + 1

    def woman_hosts(self, mun):
        """Whether a couple that does not form a household moves into the woman's household"""
        return self.sim.seed_np.rand() < self.household_value(mun, 'son_in_law_share')

    def units(self, family):
        """Who in the household may leave: adults 21 or older outside the oldest adult's couple, a couple together"""
        adults = sorted((m for m in family.members.values() if m.age >= 21), key=lambda m: (-m.age, m.id))
        if len(adults) < 2:
            return []
        oldest = adults[0]
        stay = {oldest.id}
        if oldest.partner is not None and oldest.partner.family is family:
            stay.add(oldest.partner.id)
        units, seen = [], set(stay)
        for a in adults[1:]:
            if a.id in seen:
                continue
            p = a.partner
            if p is not None and p.family is family:
                if p.id in stay:
                    continue
                units.append((a, p))
                seen.update((a.id, p.id))
            else:
                units.append((a,))
                seen.add(a.id)
        return units

    def leave_home(self):
        """A twelfth of each municipality's shortfall of households leaves home"""
        sim = self.sim
        by_mun = {}
        for family in sim.families.values():
            if family.region_id is not None:
                by_mun.setdefault(family.region_id[:7], []).append(family)
        for mun in sorted(by_mun):
            shortfall = self.target.get(mun, 0.0) - self.count.get(mun, 0)
            if shortfall <= 0:
                continue
            units = [(f, u) for f in sorted(by_mun[mun], key=lambda f: f.id) for u in self.units(f)]
            if not units:
                continue
            p = np.array([sum(self.rate(mun, m.gender.lower(), m.age) for m in u) for _, u in units])
            if p.sum() <= 0:
                continue
            n = min(math.ceil(shortfall / 12), int((p > 0).sum()))
            for i in sim.seed_np.choice(len(units), size=n, replace=False, p=p / p.sum()):
                self.leave(mun, *units[i])

    def leave(self, mun, old, unit):
        sim = self.sim
        new = list(sim.generator.create_families(1).values())[0]
        share = None
        if sim.PARAMS.get('HOUSEHOLD_ACCESS', 'market') == 'credit':
            share = savings_share(sim, old) * len(unit)
            new.savings = share
        for m in unit:
            old.remove_agent(m)
            new.add_agent(m)
        household_income(new)
        if not settle(sim, new, mun=mun):
            new.savings = 0
            for m in unit:
                new.remove_agent(m)
                old.add_agent(m)
            return
        if share is not None:
            take_savings(sim, old, share)
        sim.families[new.id] = new
        new.relatives.add(old.id)
        old.relatives.add(new.id)
        for _ in unit:
            sim.update_pop(old.region_id, new.region_id)
        self.formed(new)
