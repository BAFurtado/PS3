"""FGTS_ACCOUNT: workers' FGTS accounts (Lei 8.036/1990).

A hire by a firm is formal with the Census 2010 share of employees with a signed work card among the employees of its
municipality, education level and sector (input/formal_share_2010.csv, auxiliary/formal_share.py), falling back on the
share of its level and sector, then of its level, in the run's municipalities. Own-account pools hire no one formal.
Each month a firm deposits FGTS_DEPOSIT_RATE of a formal employee's salary (SALARY_SHARE of the gross pay) in the
employee's account, out of the labour tax the firm pays on that pay. The balance is held by the national fund, outside
the ACP: deposits leave through the ledger channel 'fgts_accounts' and withdrawals come back through it. The worker
withdraws the balance as cash on losing the job (firing, firm exit, separation, leaving the labour force) and at
death. A family that owns no house adds its members' balances with at least FGTS_MIN_MONTHS months of deposits to its
means for a purchase and withdraws them into its savings when it buys. At the run's first payroll each formal employee
also gets FGTS_INITIAL_YEARS years of that deposit as the balance it already holds (outside the ACP, so no ledger flow)
and as months of deposits."""
from collections import defaultdict

import numpy as np
import pandas as pd

from world.own_account import level

FILE = 'input/formal_share_2010.csv'


class FgtsAccounts:
    def __init__(self, sim):
        self.sim = sim
        t = pd.read_csv(FILE, sep=';')
        t = t[t.cod_mun.isin([int(m) for m in sim.mun_to_regions])]
        self.share = {(str(m), int(lv), s): c / e
                      for m, lv, s, e, c in zip(t.cod_mun, t.level, t.sector, t.employees, t.carteira) if e > 0}
        by_sector = t.groupby(['level', 'sector'])[['carteira', 'employees']].sum()
        self.share_sector = {(int(lv), s): r.carteira / r.employees
                             for (lv, s), r in by_sector.iterrows() if r.employees > 0}
        by_level = t.groupby('level')[['carteira', 'employees']].sum()
        self.share_level = {int(lv): r.carteira / r.employees for lv, r in by_level.iterrows() if r.employees > 0}
        self.rng = np.random.default_rng(sim.seed.getrandbits(32))
        self.deposit_rate = sim.PARAMS['FGTS_DEPOSIT_RATE'] * sim.PARAMS.get('SALARY_SHARE', 1.0)
        self.min_months = sim.PARAMS['FGTS_MIN_MONTHS']
        self.amortize_months = sim.PARAMS.get('FGTS_AMORTIZE_MONTHS', 24)
        self.initial_years = sim.PARAMS.get('FGTS_INITIAL_YEARS', 0.0)
        # Month of the run's first payroll
        self.first_month = None
        # This month's deposits and withdrawals, by kind
        self.flows = defaultdict(float)

    def formal_share(self, firm, agent):
        lv = level(agent)
        key = (firm.region_id[:7], lv, firm.sector)
        if key in self.share:
            return self.share[key]
        return self.share_sector.get((lv, firm.sector), self.share_level.get(lv, 0.0))

    def hire(self, firm, agent):
        """Whether the new job is formal"""
        agent.formal = (not firm.own_account) and self.rng.random() < self.formal_share(firm, agent)

    def deposit(self, agent, gross):
        """The deposit on a formal employee's gross pay, credited to the account; 0 for an informal one"""
        if not agent.formal:
            return 0.0
        amount = self.deposit_rate * gross
        if self.first_month is None:
            self.first_month = self.sim.clock.days
        if self.initial_years > 0 and self.sim.clock.days == self.first_month:
            agent.fgts += self.initial_years * 12 * amount
            agent.fgts_months += round(self.initial_years * 12)
        agent.fgts += amount
        agent.fgts_months += 1
        self.sim.ledger['fgts_accounts'] -= amount
        self.flows['deposits'] += amount
        return amount

    def release(self, agent, kind='job_loss'):
        """The agent withdraws its whole balance as cash"""
        agent.formal = False
        if agent.fgts > 0:
            agent.money += agent.fgts
            self.sim.ledger['fgts_accounts'] += agent.fgts
            self.flows[kind] += agent.fgts
            agent.fgts = 0.0

    def eligible(self, family):
        """Members whose balances may go into a purchase: none when the family owns a house"""
        if family.owned_houses:
            return []
        return [m for m in family.members.values() if m.fgts > 0 and m.fgts_months >= self.min_months]

    def amortize(self, family, loan):
        """Members' balances with at least FGTS_MIN_MONTHS months of deposits pay down the family's FGTS or SBPE loan,
        at least FGTS_AMORTIZE_MONTHS apart (Lei 8.036, art. 20, VI)"""
        month = self.sim.clock.year * 12 + self.sim.clock.months
        last = getattr(family, 'fgts_amortized', None)
        if last is not None and month - last < self.amortize_months:
            return 0.0
        members = [m for m in family.members.values() if m.fgts > 0 and m.fgts_months >= self.min_months]
        balance = sum(m.fgts for m in members)
        if balance <= 0:
            return 0.0
        used = loan.prepay(balance)
        if used <= 0:
            return 0.0
        share = used / balance
        for m in members:
            m.fgts -= m.fgts * share
        # The money leaves the accounts for the national fund that lent it: no flow in the ACP
        self.sim.ledger['fgts_accounts'] += used
        self.sim.ledger['fgts_sbpe_repaid'] -= used
        self.flows['amortization'] += used
        family.fgts_amortized = month
        return used

    def available(self, family):
        return sum(m.fgts for m in self.eligible(family))

    def use(self, family):
        """The eligible members' balances go into the family's savings for a purchase"""
        for m in self.eligible(family):
            family.savings += m.fgts
            self.sim.ledger['fgts_accounts'] += m.fgts
            self.flows['purchase'] += m.fgts
            m.fgts = 0.0
