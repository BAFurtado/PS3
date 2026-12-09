from collections import defaultdict

import numpy as np
import pandas as pd

from agents.firm import Firm
from agents.house import House


class FirmData:
    """ Firm growth is the mean monthly change in the number of RAIS establishments per municipality between the
    two years of the data """
    def __init__(self, year):
        # APs of 2000 and of 2010 are different geographies, each with its own files
        # If year == 2000, data refers to years 2002 and 2012
        # If year == 2010, data refers to years 2010 and 2021 (input/ap_estabelecimentos_10_21.csv, commit 9fa3844)
        self.num_emp_t0 = self._load(f'input/firms_by_APs{year}_t0_full.csv')
        self.num_emp_t1 = self._load(f'input/firms_by_APs{year}_t1_full.csv')

        self.deltas = {}
        self.avg_monthly_deltas = {}
        for mun_code, num_emp_t0 in self.num_emp_t0.items():
            num_emp_t1 = self.num_emp_t1[mun_code]
            delta = num_emp_t1 - num_emp_t0
            self.deltas[mun_code] = delta
            if year == 2000:
                num_months = 12 * 10
            else:
                num_months = 12 * 11
            self.avg_monthly_deltas[mun_code] = delta/num_months

    def _load(self, fname):
        """ Returns the sum of firms of each AP by municipality (all APs summed) """
        num_emp_aps = pd.read_csv(fname, sep=';')
        num_emp = defaultdict(int)
        for idx, row in num_emp_aps.iterrows():
            mun_code = int(str(row['AP'])[:7])
            num_emp[mun_code] += row['num_firms']
            num_emp[int(row['AP'])] = row['num_firms']
        return num_emp


def region_probabilities(regions, firms_by_region):
    """Probability that an entrant in the municipality starts in each of its regions: half by the regions' mean firm
    profit (negative counted as 0), half by their mean staff"""
    avg_profit, avg_n_emp = {}, {}
    for region_id in regions:
        firms = firms_by_region[region_id]
        if firms:
            avg_profit[region_id] = max(0, sum(f.profit for f in firms)/len(firms))
            avg_n_emp[region_id] = max(0, sum(f.num_employees for f in firms)/len(firms))
        else:
            avg_profit[region_id] = 0
            avg_n_emp[region_id] = 0
    region_ps = []
    sum_profit = sum(avg_profit.values())
    sum_n_emp = sum(avg_n_emp.values())
    for region_id in regions:
        if sum_profit == 0 and sum_n_emp == 0:
            region_ps.append(0.0001)
        else:
            p_profit = avg_profit[region_id]/sum_profit if sum_profit != 0 else 0
            p_n_emp = avg_n_emp[region_id]/sum_n_emp if sum_n_emp != 0 else 0
            region_ps.append((p_profit + p_n_emp)/2)
    return region_ps / np.sum(region_ps)


def enter(sim, region, sector=None):
    """One entrant in region: funded by owners outside the ACP under FIRM_CAPITAL_MONTHS, else with a drawn balance.
    sector None: drawn from the ACP shares"""
    if sim.PARAMS.get('FIRM_CAPITAL_MONTHS', 0) > 0:
        fund_entrant(sim, region, sector)
        return
    sectors = None if sector is None else [sector]
    firm = list(sim.generator.create_firms(1, region, firm_sectors=sectors).values())[0]
    sim.firms[firm.id] = firm
    sim.ledger['firm_entry'] += firm.total_balance


def unserved_demand(sim):
    """Last month's unserved demand by (municipality code, sector), Government and Construction excluded: quantity
    each firm refused times its price, plus household money sent outside a municipality with no stocked firm of the
    sector (RegionalMarket.local_missing)"""
    out = defaultdict(float)
    for f in sim.firms.values():
        if f.pool or f.sector in ('Government', 'Construction') or f.unmet_quantity <= 0:
            continue
        out[(f.region_id[:7], f.sector)] += f.unmet_quantity * f.prices
    for key, money in getattr(sim.regional_market, 'local_missing', {}).items():
        if key[1] not in ('Government', 'Construction') and money > 0:
            out[key] += money
    return out


def firm_growth(sim):
    """ Create new firms according to average historical growth (FIRM_ENTRY)
        Location within the municipality is more likely on regions with growth of profit and employees
        """

    # Group firms by region
    firms_by_region = defaultdict(list)
    for firm in sim.firms.values():
        firms_by_region[firm.region_id].append(firm)

    if sim.PARAMS.get('FIRM_ENTRY', 'rais') == 'unserved':
        return firm_growth_unserved(sim, firms_by_region)

    # For each municipality
    for mun_code, regions in sim.mun_to_regions.items():
        # Get growth based on historical data
        growth = sim.generator.firm_data.avg_monthly_deltas[int(mun_code)] * sim.PARAMS['PERCENTAGE_ACTUAL_POP']
        # Round the value and use the remainder as probability
        growth = round(growth)+int(sim.seed_np.random()<growth-round(growth))

        # Ignoring shrinkage for now
        if growth <= 0:
            continue

        region_ps = region_probabilities(regions, firms_by_region)

        # For each new firm, randomly select its region based on the probabilities we computed
        # and then create the new firm
        for _ in range(growth):
            region_id = sim.seed_np.choice(regions, size=1, replace=True, p=region_ps)[0]
            enter(sim, sim.regions[region_id])


def firm_growth_unserved(sim, firms_by_region):
    """FIRM_ENTRY 'unserved': the month's ACP total of entrants (the sum of each municipality's 'rais' draw) placed by
    municipality and sector in proportion to unserved_demand; 'rais' when there is none"""
    rais = []
    for mun_code in sim.mun_to_regions:
        growth = sim.generator.firm_data.avg_monthly_deltas[int(mun_code)] * sim.PARAMS['PERCENTAGE_ACTUAL_POP']
        growth = round(growth)+int(sim.seed_np.random()<growth-round(growth))
        rais += [(mun_code, None)] * max(0, growth)
    if not rais:
        return
    demand = {k: v for k, v in unserved_demand(sim).items() if k[0] in sim.mun_to_regions}
    picks = rais
    if demand:
        keys = list(demand)
        w = np.array([demand[k] for k in keys])
        picks = [keys[i] for i in sim.seed_np.choice(len(keys), size=len(rais), replace=True, p=w / w.sum())]
    for mun_code, sector in picks:
        regions = sim.mun_to_regions[mun_code]
        region_ps = region_probabilities(regions, firms_by_region)
        region_id = sim.seed_np.choice(regions, size=1, replace=True, p=region_ps)[0]
        enter(sim, sim.regions[region_id], sector)


def project_floor(sim):
    """Cost of one median project (ConstructionFirm.plan_house) at the dearest license price: its land (LOT_COST
    share) plus the median building cost it advances as wages before the first sale. Fixed at start-up, like the
    other capital scales."""
    if not hasattr(sim, '_project_floor'):
        costs = [h.size * House.step(h.region_id, h.quality) for h in sim.houses.values()]
        values = sim.house_values
        works = [values.build_cost(h.region_id, h.size, h.quality, values.mean_productivity)
                 for h in sim.houses.values()]
        if House.land_base:
            median = float(np.median(costs)) if costs else 0.0
            land = max(House.land_cost(r.id, r.license_price * median, sim.PARAMS['LOT_COST'])
                       for r in sim.regions.values())
        else:
            licence = max(r.license_price * House.scale(r.id) for r in sim.regions.values())
            cost = licence * float(np.median(costs)) if costs else 0.0
            land = cost * sim.PARAMS['LOT_COST']
        sim._project_floor = land + float(np.median(works))
    return sim._project_floor


SECTOR_PRODUCTIVITY = pd.read_csv('input/sector_productivity.csv', sep=';').set_index('sector')['productivity']


def education_factors(params):
    """SECTOR_PRODUCTIVITY_EDUCATION 'census': {sector: m / m_s}, m_s the mean qualification ** PRODUCTIVITY_EXPONENT
    of the sector's Census 2010 employees (V6930 1-3, aged 17-69) in all municipalities of input/own_account_2010.csv,
    m the same mean over all their employees. Each level's years of study are those the generator assigns
    (world/education.YEARS), equally likely. A sector staffed at its Census education mix produces its national
    output per job."""
    from world.education import YEARS
    pe = params['PRODUCTIVITY_EXPONENT']
    value = {level: float(np.mean([y ** pe for y in years])) for level, years in YEARS.items()}
    t = pd.read_csv('input/own_account_2010.csv', sep=';')
    t = t[(t.position == 'employee') & (t.sector != 'Unknown')]
    t = t.assign(q=t.level.map(value) * t.persons)
    by_sector = t.groupby('sector').q.sum() / t.groupby('sector').persons.sum()
    overall = t.q.sum() / t.persons.sum()
    return (overall / by_sector).to_dict()


def set_sector_productivity(sim, firms):
    """Each firm's output per unit of labour is its sector's national output per job relative to the mean
    (input/sector_productivity.csv), except builders, whose cost is in money (world/house_values.py). Under
    SECTOR_PRODUCTIVITY_EDUCATION 'census' both are divided by the sector's Census education (education_factors);
    own-account pools keep theirs."""
    factors = None
    if sim.PARAMS.get('SECTOR_PRODUCTIVITY_EDUCATION', 'off') == 'census':
        if getattr(sim, '_education_factors', None) is None:
            sim._education_factors = education_factors(sim.PARAMS)
        factors = sim._education_factors
    for f in firms:
        f.sector_productivity = 1.0 if f.sector == 'Construction' else float(SECTOR_PRODUCTIVITY[f.sector])
        if factors is not None and not getattr(f, 'pool', False):
            f.sector_productivity *= factors.get(f.sector, 1.0)


def set_productivity_level(sim):
    """PRODUCTIVITY_MAGNITUDE_DIVISOR such that the value added of the private firms'
    staff capacity, capacity x (1 - the sector's national input coefficients, less TAX_CONSUMPTION, or with TAX_RATES
    'data' the sector's tax on all its sales, when PRODUCTIVITY_VA is 'net'), equals the 2010 market value added per
    resident of the run's municipalities (input/municipal_va_2010.csv) times the agents living there, a month, in model
    money, firms producing the value added that is not own-account income. Set after start-up hiring; returns the
    divisor."""
    va = pd.read_csv('input/municipal_va_2010.csv', sep=';').set_index('cod_mun')
    muns = [int(m) for m in sim.mun_to_regions if int(m) in va.index]
    residents = sum(1 for a in sim.agents.values()
                    if a.family is not None and a.family.region_id and int(a.family.region_id[:7]) in va.index)
    target = (va.loc[muns, 'va_market'].sum() / va.loc[muns, 'pop'].sum() * residents / 12
              / sim.PARAMS['REAIS_PER_MONEY_UNIT'])
    target *= 1 - sim.regional_market.pools.mixed_share
    va_share = 1 - pd.read_csv('input/technical_matrix.csv').set_index('sector').sum(axis=0)
    if sim.PARAMS.get('PRODUCTIVITY_VA', 'gross') == 'net':
        if Firm.product_tax_sales is not None:
            va_share -= pd.Series(Firm.product_tax_sales).reindex(va_share.index).fillna(0.0)
        else:
            va_share -= sim.PARAMS['TAX_CONSUMPTION']
    pe = sim.PARAMS['PRODUCTIVITY_EXPONENT']
    labour = sum(f.total_qualification(pe) * f.sector_productivity * va_share[f.sector]
                 for f in sim.firms.values() if f.sector != 'Government' and not f.pool)
    sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR'] = labour / target
    return sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']


def capital_need(sim, sector, capacity):
    """FIRM_CAPITAL_MONTHS of monthly cost; a builder CONSTRUCTION_CAPITAL_MONTHS, and at least one median project"""
    need = sim.PARAMS['FIRM_CAPITAL_MONTHS'] * capacity
    if sector == 'Construction':
        need = max(sim.PARAMS['CONSTRUCTION_CAPITAL_MONTHS'] * capacity, project_floor(sim))
    return need


def own_account_need(sim, capacity):
    """An own-account pool's buffer, FIRM_CAPITAL_MONTHS of its cost"""
    return sim.PARAMS['FIRM_CAPITAL_MONTHS'] * capacity


def sector_capacity(sim):
    """Median capacity value of the staffed firms of each sector, the scale of a new firm's monthly cost"""
    pe, pd_ = sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']
    values = defaultdict(list)
    for f in sim.firms.values():
        if f.own_account:
            continue
        v = f.capacity_value(pe, pd_)
        if v > 0:
            values[f.sector].append(v)
    return {k: float(np.median(v)) for k, v in values.items()}


def size_initial_capital(sim):
    """After start-up hiring: FIRM_CAPITAL_MONTHS > 0 sizes each firm's capital to its months of cost (unstaffed
    firms: the sector median); GOV_REVISED leaves Government with none, as it spends only its budget."""
    months = sim.PARAMS.get('FIRM_CAPITAL_MONTHS', 0)
    gov_revised = sim.PARAMS.get('GOV_REVISED', False)
    if months <= 0 and not gov_revised:
        return
    pe, pd_ = sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']
    medians = sector_capacity(sim) if months > 0 else {}
    for f in sim.firms.values():
        if gov_revised and f.sector == 'Government':
            f.total_balance = 0.0
            continue
        if months > 0 and f.own_account:
            f.total_balance = own_account_need(sim, f.capacity_value(pe, pd_))
            f.cold_start_share = 1 / months
        elif months > 0:
            capacity = f.capacity_value(pe, pd_) or medians.get(f.sector, 0.0)
            f.total_balance = capital_need(sim, f.sector, capacity)
            f.cold_start_share = 1 / months


def pay_out_national(sim):
    """Each private firm's cash above its capital buffer (a builder's cash net of wages already owed) leaves it; the
    investment rate of it goes to the ACP's investment fund, the rest to owners outside. UNSTAFFED_BUFFER: a firm with
    no capacity value (no staff) keeps the buffer of its sector's median capacity, the scale of an entrant's capital"""
    pe, pd_ = sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']
    medians = sector_capacity(sim) if sim.PARAMS.get('UNSTAFFED_BUFFER', False) else {}
    paid = 0.0
    for firm in sim.firms.values():
        if firm.sector == 'Government':
            continue
        if firm.pool:
            continue
        cash = firm.free_cash() if firm.sector == 'Construction' else firm.total_balance
        capacity = firm.capacity_value(pe, pd_) or medians.get(firm.sector, 0.0)
        excess = cash - capital_need(sim, firm.sector, capacity)
        if excess > 0:
            firm.total_balance -= excess
            paid += excess
    invested = paid * sim.investment_rate
    sim.investment_fund += invested
    sim.ledger['profits_out'] -= paid - invested
    sim.profit_share_paid = paid


def fund_entrant(sim, region, sector=None):
    """A new firm enters with the capital it needs, from owners outside the ACP; sector None: drawn from the
    SECTOR_SHARES shares"""
    if sector is None:
        p = sim.generator.sector_shares()
        if sim.PARAMS.get('GOV_REVISED', False):
            p = p.drop('Government', errors='ignore')
            p = p / p.sum()
        sector = sim.seed_np.choice(list(p.index), p=list(p.values))
    capacity = sector_capacity(sim).get(sector, 0.0)
    need = capital_need(sim, sector, capacity)
    if need <= 0:
        sim.firm_entry_unfunded += 1
        return None
    firm = list(sim.generator.create_firms(1, region, firm_sectors=[sector]).values())[0]
    firm.total_balance = need
    sim.ledger['firm_entry'] += need
    firm.cold_start_share = 1 / sim.PARAMS['FIRM_CAPITAL_MONTHS']
    sim.firms[firm.id] = firm
    return firm


def firm_exit(sim):
    """FIRM_EXIT_MONTHS > 0: firms insolvent (balance <= 0) or idle (no staff, no sales) for that many months in a
    row exit. Reads last month's sales (before reset_amount_sold). Government and own-account pools never exit;
    Construction only when it has no house for sale, under construction or awaiting hand-over."""
    months = sim.PARAMS.get('FIRM_EXIT_MONTHS', 0)
    if months <= 0:
        return
    leaving = []
    for firm in sim.firms.values():
        if firm.sector == 'Government' or firm.pool:
            continue
        firm.months_insolvent = firm.months_insolvent + 1 if firm.total_balance <= 0 else 0
        firm.months_idle = firm.months_idle + 1 if not firm.employees and firm.amount_sold == 0 else 0
        if firm.sector == 'Construction' and (firm.houses_for_sale or firm.building or firm.commissioned):
            continue
        if firm.months_insolvent >= months:
            leaving.append((firm, 'insolvent'))
        elif firm.months_idle >= months:
            leaving.append((firm, 'idle'))
    for firm, reason in leaving:
        exit_firm(sim, firm, reason)


def exit_firm(sim, firm, reason):
    """Removes firm from every structure that holds firms and moves it to sim.firm_grave. Staff become
    unemployed; remaining capital goes in equal parts to the surviving firms of its sector (or, if none, to the
    families); a negative balance is written off and recorded in sim.firm_exit_writeoff."""
    for agent in list(firm.employees.values()):
        agent.firm_id = None
        agent.set_commute(None)
        if sim.fgts is not None:
            sim.fgts.release(agent)
    firm.employees.clear()
    del sim.firms[firm.id]
    if firm.total_balance > 0:
        heirs = [f for f in sim.firms.values() if f.sector == firm.sector]
        if heirs:
            for f in heirs:
                f.total_balance += firm.total_balance / len(heirs)
        else:
            families = [f for f in sim.families.values() if f.members]
            for f in families:
                f.update_balance(firm.total_balance / len(families))
    else:
        sim.firm_exit_writeoff -= firm.total_balance
        sim.ledger['firm_writeoff'] -= firm.total_balance
    firm.total_balance = 0.0
    for product in firm.inventory.values():
        product.quantity = 0
    firm.exit_date = sim.clock.days
    firm.exit_reason = reason
    sim.firm_grave[firm.id] = firm
    # Structures that keep firms across months
    for house in sim.houses.values():
        house._firm_distances.pop(firm.id, None)
    lm = sim.labor_market
    lm.available_postings = [f for f in lm.available_postings if f is not firm]
    for mun, firms in sim.funds.mun_gov_firms.items():
        if firm in firms:
            firms.remove(firm)
