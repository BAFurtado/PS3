"""
Effects of the ENMU batch (runner_enmu.py) by group, and the incidence of the Otimizado fare subsidy.

    python analysis/enmu/grupos.py [ROOT] [CITY ...]     ROOT default output/enmu2026_rede_census2022, all cities

Groups. The cohort is the agents aged 16-69 in the base run's January 2024 snapshot (the snapshot is the same in
every scenario of a seed in car ownership, wages and families). Each agent keeps the group it had there: the fifth of
its family's permanent income per member (quintiles over the cohort, persons weighted), and car or no car. The
cohort is followed by id through the Januaries of every scenario, so the groups do not change composition.
Outcomes of a group in one January:
    employed     share of the cohort alive in a job (firm employee or own-account pool member)
    wage         mean last wage paid of the employed (net of the labour tax for firm employees, the pay of
                 own-account workers)
    minutes      mean commute minutes of the employed firm employees (own-account workers have no commute)
    fare         mean fare the employed pay out of their wage (below), in percent of the group's base wage
    tenant       share of the cohort living in a rented house
    rent         mean rent per family member of the cohort in rented houses
    net          mean over the cohort alive of wage - fare - rent per member (0 wage when not employed)
Effects as in resultados.py: every scenario against base, seed by seed, levels averaged over the Januaries of a
window, wage, rent and net in percent of base, employed and tenant in percentage points, minutes in minutes, fare
in percent of the base wage; mean over seeds and t.

Fare paid (TRANSPORT_MONEY 'fare'), rebuilt from each January snapshot as the model sets it: the monthly bill is
the fare share in force (FARE_INCOME_SHARE moved toward FARE_INCOME_SHARE_FUTURE by the network phase-in) times the
mean last wage of the employed with a positive wage. A firm employee without a car pays min(bill, VT_WAGE_SHARE x
salary_share x gross wage) and the firm the rest (vale-transporte). An own-account worker without a car pays the
bill. Car owners pay none.

Incidence (Otimizado runs). The bill falls from the bill at FARE_INCOME_SHARE to the bill in force, and FARE_SUBSIDY
'gap' pays the difference for every employed agent without a car. Each January the cut splits into what firm
employees pay less, what own-account workers pay less and what firms pay less in vale-transporte. The table gives
these shares of the subsidy, the share of carless firm employees whose payment does not fall (their 6 % of salary is
below the new bill), and the workers' gain by fifth of family income per member (quintiles over the employed of the
run and January). Payer: fare_subsidy.csv, monthly subsidy and the part public investment could not pay (external),
summed over the window. check_subsidy is the January subsidy rebuilt here over the one the model recorded.

Output in ROOT/analise/: grupos.csv (long), grupos_<CITY>.txt, incidencia.csv, incidencia.txt.
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'output/enmu2026_rede_census2022'
CITIES = sys.argv[2:]
OUT = os.path.join(ROOT, 'analise')
WINDOWS = {'2024-30': (2024, 2030), '2031-37': (2031, 2037), '2038-39': (2038, 2039)}
SCENARIOS = ('base', 'padrao', 'otimizado', 'otimizado_externo')
EFFECTS = {'rede_padrao': 'padrao', 'rede_otimizado': 'otimizado',
           'rede_otimizado_externo': 'otimizado_externo'}
COHORT_YEAR = 2024
VT_WAGE_SHARE = 0.06  # agents/firm.py
GROUPS = ['all', 'q1', 'q2', 'q3', 'q4', 'q5', 'car', 'no_car']
OUTCOMES = {'employed': 'pt', 'wage': 'pct', 'minutes': 'diff', 'fare': 'wage', 'tenant': 'pt', 'rent': 'pct',
            'net': 'pct'}


def runs(root):
    out = {}
    for done in glob.glob(os.path.join(root, '*', '*', '*', 'DONE')):
        d = os.path.dirname(done)
        s, city, i = d.split(os.sep)[-3:]
        out[(s, city, int(i))] = d
    return out


def params(d):
    """The run's parameters, with the 2010 rates that TAX_RATES 'data' puts in place at start-up (Simulation.tax_data,
    not in conf.json)"""
    with open(os.path.join(d, 'conf.json')) as f:
        c = json.load(f)
    p = c.get('PARAMS', c)
    if p.get('TAX_RATES', 'legacy') == 'data':
        rates = pd.read_csv('input/taxes_2010.csv', sep=';').set_index('tax').rate
        p.update(TAX_LABOR=float(rates['labour']), SALARY_SHARE=float(rates['salary_share']))
    return p


def fare_share(p, year):
    """FARE_INCOME_SHARE moved toward FARE_INCOME_SHARE_FUTURE by the phase-in share of `year` (Simulation.fare_share)"""
    share, future = p['FARE_INCOME_SHARE'], p.get('FARE_INCOME_SHARE_FUTURE')
    if future is None:
        return share
    phi = max([q for when, q in (p.get('TRANSPORT_SCHEDULE') or []) if when <= year], default=0.0)
    return share + phi * (future - share)


def load(d):
    """January snapshots from COHORT_YEAR: agents with their family's income per member and rent, the own-account
    pool flag and the fare each pays at the bill in force and at the bill at FARE_INCOME_SHARE"""
    p = params(d)
    ag = pd.read_parquet(os.path.join(d, 'agents.parquet'),
                         columns=['month', 'id', 'age', 'firm_id', 'family_id', 'distance', 'has_car', 'last_wage'])
    ag['year'] = pd.to_datetime(ag.month).dt.year
    ag = ag[ag.year >= COHORT_YEAR]
    fa = pd.read_parquet(os.path.join(d, 'families.parquet'),
                         columns=['month', 'id', 'permanent_income', 'num_members', 'house_rent'])
    fa['income_pc'] = fa.permanent_income / fa.num_members
    fa['rent_pc'] = fa.house_rent / fa.num_members
    ag = ag.merge(fa.rename(columns={'id': 'family_id'})[['month', 'family_id', 'income_pc', 'rent_pc']],
                  on=['month', 'family_id'], how='left')
    ag['employed'] = ag.firm_id.notna()
    # Own-account pools: the firms whose members never commute, in the one region where the pools are placed (a new
    # hire can show 0 minutes before its first commute update)
    e = ag[ag.employed]
    zero = e.groupby('firm_id').distance.apply(lambda x: bool((x == 0).all()))
    fi = pd.read_parquet(os.path.join(d, 'firms.parquet'), columns=['firm_id', 'region_id'])
    region = fi.drop_duplicates('firm_id').set_index('firm_id').region_id.reindex(zero[zero].index)
    pools = set(region[region == region.mode().iloc[0]].index)
    ag['pool'] = ag.firm_id.isin(pools)
    tax, share_s = p['TAX_LABOR'], p.get('SALARY_SHARE')
    salary_share = 1.0 if share_s is None else share_s
    salary_factor = 1.0 if share_s is None else share_s / (1 - tax)
    paid = ag.employed & (ag.last_wage > 0)
    salary = np.where(ag.pool, 1.0, salary_factor) * ag.last_wage.to_numpy()
    mean = pd.Series(salary).where(paid.to_numpy()).groupby(ag.year.to_numpy()).mean()
    bill = ag.year.map(lambda y: fare_share(p, y)) * ag.year.map(mean)
    bill0 = p['FARE_INCOME_SHARE'] * ag.year.map(mean)
    cap = VT_WAGE_SHARE * salary_share * ag.last_wage / (1 - tax)
    carless = paid & ~ag.has_car
    for name, b in (('fare', bill), ('fare0', bill0)):
        ag[name] = np.where(carless, np.where(ag.pool, b, np.minimum(b, cap)), 0.0)
    ag['bill'], ag['bill0'], ag['carless_paid'] = bill, bill0, carless
    return ag, p, len(pools)


def group_outcomes(ag, cohort):
    """{(group, outcome, year): value} for the cohort (id -> list of groups) in one run"""
    a = ag[ag.id.isin(cohort.index)].copy()
    a = a.join(cohort, on='id')
    a['wage'] = np.where(a.employed, a.last_wage.fillna(0.0), 0.0)
    a['tenant'] = a.rent_pc.fillna(0) > 0
    a['net'] = a.wage - a.fare - a.rent_pc.fillna(0.0)
    out = {}
    for g in GROUPS:
        s = a if g == 'all' else a[a.q == g] if g.startswith('q') else a[a.car == (g == 'car')]
        emp = s[s.employed]
        by = {
            'employed': s.groupby('year').employed.mean(),
            'wage': emp.groupby('year').wage.mean(),
            'minutes': emp[~emp.pool].groupby('year').distance.mean(),
            'fare': emp.groupby('year').fare.mean(),
            'tenant': s.groupby('year').tenant.mean(),
            'rent': s[s.tenant].groupby('year').rent_pc.mean(),
            'net': s.groupby('year').net.mean(),
        }
        for o, x in by.items():
            for y, v in x.items():
                out[(g, o, y)] = v
    return out


def incidence(ag, d):
    """Rows (year, measure, value) of the Otimizado fare cut's incidence in one run"""
    rows = []
    path = os.path.join(d, 'fare_subsidy.csv')
    f = pd.read_csv(path, sep=';', header=None, names=['month', 'subsidy', 'external']) if os.path.exists(path) \
        else None
    if f is not None:
        f['year'] = pd.to_datetime(f.month).dt.year
    for y, a in ag[ag.carless_paid].groupby('year'):
        gap = (a.bill0 - a.bill).sum()
        if gap <= 0:
            continue
        gain = a.fare0 - a.fare
        firm = (a.bill0 - a.fare0) - (a.bill - a.fare)
        emp = ~a.pool
        rows += [(y, 'subsidy', gap),
                 (y, 'employees_share', gain[emp].sum() / gap),
                 (y, 'own_account_share', gain[a.pool].sum() / gap),
                 (y, 'firms_share', firm.sum() / gap),
                 (y, 'employees_no_gain', (gain[emp] <= 1e-12).mean())]
        allemp = ag[(ag.year == y) & ag.employed & (ag.last_wage > 0)]
        q = pd.qcut(allemp.income_pc.rank(method='first'), 5, labels=False) + 1
        qa = q.reindex(a.index)
        for k in range(1, 6):
            rows.append((y, 'gain_q%d' % k, gain[qa == k].sum() / gap))
        if f is not None:
            jan = f[(f.year == y) & (pd.to_datetime(f.month).dt.month == 1)].subsidy.sum()
            rows.append((y, 'check_subsidy', gap / jan if jan > 0 else np.nan))
            rows.append((y, 'paid_subsidy', f[f.year == y].subsidy.sum()))
            rows.append((y, 'paid_external', f[f.year == y].external.sum()))
    return rows


def one(job):
    """Group outcomes of the three scenarios of one city and seed, and the Otimizado incidence"""
    city, seed, dirs = job
    base, p, npools = load(dirs['base'])
    c = base[(base.year == COHORT_YEAR) & (base.age >= 16) & (base.age <= 69)].dropna(subset=['income_pc'])
    c = c.drop_duplicates('id').set_index('id')
    cohort = pd.DataFrame({'q': 'q' + (pd.qcut(c.income_pc.rank(method='first'), 5, labels=False) + 1).astype(str),
                           'car': c.has_car.astype(bool)})
    res = {'base': group_outcomes(base, cohort)}
    pools = {'base': npools}
    inc = []
    for s in SCENARIOS[1:]:
        if s not in dirs:
            continue
        ag, _, pools[s] = load(dirs[s])
        res[s] = group_outcomes(ag, cohort)
        if s == 'otimizado':
            inc = incidence(ag, dirs[s])
    return city, seed, res, inc, pools, len(cohort)


def paired(a, b, kind, wage_b):
    if kind == 'pct':
        return 100 * (a / b - 1)
    if kind == 'pt':
        return 100 * (a - b)
    if kind == 'wage':
        return 100 * (a - b) / wage_b
    return a - b


def window_mean(res, g, o, y0, y1):
    v = [x for (gg, oo, y), x in res.items() if gg == g and oo == o and y0 <= y <= y1]
    return np.mean(v) if v else np.nan


def summarise(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    n = len(x)
    mean = x.mean() if n else np.nan
    sd = x.std(ddof=1) if n > 1 else np.nan
    t = mean / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan
    return mean, sd, t, n


def main():
    r = runs(ROOT)
    jobs = {}
    for (s, city, i), d in r.items():
        if s in SCENARIOS and (not CITIES or city in CITIES):
            jobs.setdefault((city, i), {})[s] = d
    jobs = [(city, i, dirs) for (city, i), dirs in sorted(jobs.items()) if 'base' in dirs]
    if not jobs:
        sys.exit('No finished base runs in ' + ROOT)
    os.makedirs(OUT, exist_ok=True)
    print('Cities and seeds:', len(jobs), 'in', ROOT)
    with Pool(min(5, len(jobs))) as pool:
        results = pool.map(one, jobs)

    rows, inc_rows, levels = [], [], []
    for city, seed, res, inc, npools, ncohort in results:
        print('{} seed {}: cohort {}, own-account pools {}'.format(city, seed, ncohort, npools))
        for eff, s in EFFECTS.items():
            if s not in res:
                continue
            for g in GROUPS:
                for w, (y0, y1) in WINDOWS.items():
                    wage_b = window_mean(res['base'], g, 'wage', y0, y1)
                    for o, kind in OUTCOMES.items():
                        a = window_mean(res[s], g, o, y0, y1)
                        b = window_mean(res['base'], g, o, y0, y1)
                        rows.append((city, eff, g, o, w, seed, paired(a, b, kind, wage_b)))
        for g in GROUPS:
            for w, (y0, y1) in WINDOWS.items():
                for o in OUTCOMES:
                    levels.append((city, g, o, w, window_mean(res['base'], g, o, y0, y1)))
        inc_rows += [(city, seed, y, m, v) for y, m, v in inc]

    long = pd.DataFrame(rows, columns=['city', 'effect', 'group', 'outcome', 'window', 'seed', 'delta'])
    summary = (long.groupby(['city', 'effect', 'group', 'outcome', 'window'], sort=False).delta
               .apply(lambda x: pd.Series(summarise(x), index=['mean', 'sd', 't', 'n'])).unstack().reset_index())
    summary.to_csv(os.path.join(OUT, 'grupos.csv'), sep=';', index=False)
    lev = pd.DataFrame(levels, columns=['city', 'group', 'outcome', 'window', 'value']) \
        .groupby(['city', 'group', 'outcome', 'window'], sort=False).value.mean()

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 500)
    for city in sorted(summary.city.unique()):
        c = summary[summary.city == city].copy()
        c['cell'] = c.apply(lambda x: '{:+.2f} ({:+.1f})'.format(x['mean'], x['t']), axis=1)
        text = ['== {} (n = {} seeds), cohort aged 16-69 in base January {}, groups fixed there'.format(
            city, int(c.n.max()), COHORT_YEAR)]
        base = lev.loc[city].unstack('group')[GROUPS]
        text += ['Base levels:', base.to_string(float_format=lambda v: '{:.4g}'.format(v)), '']
        for eff in EFFECTS:
            e = c[c.effect == eff]
            if e.empty:
                continue
            tab = e.pivot_table(index=['outcome', 'window'], columns='group', values='cell', aggfunc='first')
            tab = tab.reindex([(o, w) for o in OUTCOMES for w in WINDOWS])[GROUPS]
            text += ['-- ' + eff + ' (mean (t))', tab.to_string(), '']
        text = '\n'.join(text)
        print(text)
        with open(os.path.join(OUT, 'grupos_{}.txt'.format(city.replace(' ', '_'))), 'w') as f:
            f.write(text)

    if inc_rows:
        inc = pd.DataFrame(inc_rows, columns=['city', 'seed', 'year', 'measure', 'value'])
        inc['window'] = inc.year.map(lambda y: next((w for w, (a, b) in WINDOWS.items() if a <= y <= b), None))
        per = inc.groupby(['city', 'seed', 'window', 'measure'], sort=False).value
        # Shares are averaged over Januaries; money is summed over the window
        money = {'subsidy', 'paid_subsidy', 'paid_external'}
        w = per.mean().where(~per.mean().index.get_level_values('measure').isin(money), per.sum()).reset_index()
        piv = w.pivot_table(index=['city', 'window', 'seed'], columns='measure', values='value')
        piv['municipal_share'] = 1 - piv.paid_external / piv.paid_subsidy
        cols = ['employees_share', 'own_account_share', 'firms_share', 'employees_no_gain'] + \
            ['gain_q%d' % k for k in range(1, 6)] + ['municipal_share', 'check_subsidy']
        out = piv[cols].groupby(['city', 'window']).agg(['mean', 'std'])
        out.to_csv(os.path.join(OUT, 'incidencia.csv'), sep=';')
        tab = piv[cols].groupby(['city', 'window']).mean().reindex(
            [(c, w) for c in sorted(piv.index.get_level_values(0).unique()) for w in WINDOWS])
        sd = piv[cols].groupby(['city', 'window']).std().max()
        text = ['== Otimizado fare cut: shares of the subsidy, mean over seeds of the Januaries of each window',
                tab.round(3).to_string(), '', 'Largest sd over seeds of any cell, by column:',
                sd.round(3).to_string()]
        text = '\n'.join(text)
        print(text)
        with open(os.path.join(OUT, 'incidencia.txt'), 'w') as f:
            f.write(text)


if __name__ == '__main__':
    main()
