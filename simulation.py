import copy
import datetime
import json
import math
import os
import pickle
import random
import sys
import secrets
from collections import defaultdict

import numpy as np
import pandas as pd

import analysis
import conf
import markets
from world import Generator, demographics, clock, population
from world.firms import firm_growth, firm_exit, size_initial_capital, set_productivity_level, pay_out_national, set_sector_productivity
from world.funds import Funds
from analysis.money import money_stock_total
from world.geography import Geography, STATES_CODES, state_string
from agents import Agent, House
from agents.firm import Firm, ConstructionFirm, plans_sales, import_parity, import_price
from world.transport import TransportNetwork, CommuteAcceptance
from world.participation import Participation
from world.startup_jobs import startup_quotas
from world.social_transfers import SocialTransfers
from world.own_account import OwnAccountPools, posting_education, posting_education_by_municipality
from world.fgts import FgtsAccounts
from world.house_values import HouseValues, class_tables
from world.selfbuild import SelfBuild
from world.headship import Headship
from markets.goods import RegionalMarket, External
from markets.labor import car_wage_deciles, job_search, labour_flows
from world.cars import CarOwnership, cars_covered
from world.location import LocationChoice


def resolve_seed(params):
    """Return the seed for this run.

    An explicit per-run `SEED` in PARAMS takes precedence: sensitivity runs give the
    same seed to every policy configuration of a replication, so a treated run and its
    baseline differ only by the policy and their difference is an exact counterfactual.
    Without one, fall back to conf.RUN — a fresh random seed per run under
    KEEP_RANDOM_SEED, otherwise the fixed conf.RUN['SEED'].
    """
    seed = params.get("SEED")
    if seed is None:
        seed = (
            secrets.randbelow(2 ** 32)
            if conf.RUN["KEEP_RANDOM_SEED"]
            else conf.RUN.get("SEED", 0)
        )
    return int(seed)


class Simulation:
    def __init__(self, params, output_path):
        self.PARAMS = copy.copy(params)
        self.tax_data()
        self.geo = Geography(params, self.PARAMS["STARTING_DAY"].year)
        self.regional_market = RegionalMarket(self)
        self.clock = clock.Clock(self.PARAMS["STARTING_DAY"])
        self.output = analysis.Output(self, output_path)
        self.stats = analysis.Statistics(params)
        self.logger = analysis.Logger(hex(id(self))[-5:])
        self.funds = Funds(self)
        self._seed = resolve_seed(self.PARAMS)
        # Record the seed actually used, so a run is reproducible from its own config.
        self.PARAMS["SEED"] = self._seed
        self.seed = random.Random(self._seed)
        self.seed_np = np.random.RandomState(self._seed)
        self.generator = Generator(self)
        # POLICY_MELHORIAS upgrades quality .5 to 1 on the label classes only
        if self.PARAMS.get('POLICY_MELHORIAS') and self.PARAMS.get('HOUSE_CLASS_VALUES', 'label') == 'census':
            raise ValueError("POLICY_MELHORIAS needs HOUSE_CLASS_VALUES 'label': its upgrade from quality .5 to 1 is "
                             "defined on the label classes, not on the Census dwelling classes")
        # HOUSE_CLASS_VALUES 'census': value steps and rooms by dwelling class from the Census 2010 sample
        House.steps, House.rooms = class_tables() if self.PARAMS.get('HOUSE_CLASS_VALUES', 'label') == 'census' \
            else ({}, {})
        # Generate the external supplier
        self.avg_prices = 1
        # TAX_ROUTING 'data': no tax on imports returns to the ACP
        self.external = External(self, 0.0 if self.PARAMS.get('TAX_ROUTING', 'legacy') == 'data'
                                 else self.PARAMS["TAXES_STRUCTURE"]["consumption_equal"])
        self.mun_pops = defaultdict(int)
        self.house_values = None
        self.reg_pops = defaultdict(int)
        self.demographics = demographics
        self.grave = list()
        # Exited firms by id (FIRM_EXIT_MONTHS), with exit_date and exit_reason set
        self.firm_grave = dict()
        # Negative balances written off at exit (money already paid out that the firm did not have)
        self.firm_exit_writeoff = 0.0
        # MARRIAGE 'census': yearly union rates, read at the first month
        self.union_rates = None
        # Money crossing the ACP's boundary, cumulative by channel (analysis/money.py), and the stock it started with
        self.ledger = defaultdict(float)
        self.money_initial = 0.0
        # FGTS_ACCOUNT: workers' FGTS accounts (world/fgts.py), set at initialisation
        self.fgts = None
        # SELF_BUILT: self-built housing (world/selfbuild.py), set at initialisation
        self.self_build = None
        # HOUSEHOLD_FORMATION 'headship': household targets from Census headship rates (world/headship.py)
        self.headship = None
        # The ACP's Census income per person aged 10+ at the start, in model money
        self.income_per_person = 0.0
        # Firms' cash above the buffers paid out this month
        # Rent resident landlords received this month (markets/rentmarket.py:collect_rent)
        self.rent_received = 0.0
        # Negotiated house sales since the last stats row: (price paid, list price, sold by a firm)
        self.house_sales = []
        self.profit_share_paid = 0.0
        # Corporate FBCF / gross operating surplus, and the money set aside for investment
        self.investment_rate = 0.0
        self.investment_fund = 0.0
        # Entries skipped because the sector's incumbents had too little capital above their buffer
        self.firm_entry_unfunded = 0
        self.mun_to_regions = defaultdict(set)
        # Who is in the labour force (world/participation.py)
        self.participation = None
        # Federal benefits paid to residents (world/social_transfers.py)
        self.social_transfers = None
        # Own-account work (world/own_account.py)
        self.own_account = None
        # POSTING_EDUCATION 'census': {sector (None: all): (levels, probabilities)} of a vacancy's education
        self.posting_education = None
        # Read necessary files — loaded as dicts for fast O(1) lookup in demographics
        self.m_men, self.m_women, self.f = dict(), dict(), dict()

        for state in self.geo.states_on_process:
            m_men = pd.read_csv(
                "input/Demografia/2_Mortality/mortality_men_%s.csv" % state,
                header=0,
                decimal=".",
            ).set_index("age")
            m_men.columns = m_men.columns.astype(str)
            self.m_men[state] = m_men.to_dict('index')

            m_women = pd.read_csv(
                "input/Demografia/2_Mortality/mortality_women_%s.csv" % state,
                header=0,
                decimal=".",
            ).set_index("age")
            m_women.columns = m_women.columns.astype(str)
            self.m_women[state] = m_women.to_dict('index')

            f = pd.read_csv(
                "input/Demografia/1_Fertility/fertility_%s.csv" % state,
                header=0,
                decimal=".",
            ).set_index("age")
            f.columns = f.columns.astype(str)
            self.f[state] = f.to_dict('index')

        # Travel-time matrix between APs, if the processing ACPs have one (world/transport.py)
        self.transport = TransportNetwork(self.PARAMS, self.geo.processing_acps, self.logger.logger)
        if self.transport.matrix is not None:
            self.transport.update(self.PARAMS['STARTING_DAY'])
        self.data_fallbacks()
        self.labor_market = markets.LaborMarket(self, self.seed, self.seed_np)
        self.housing = markets.HousingMarket()
        self.heads = population.HouseholdsHeads(self)
        self.pops, self.total_pop = population.load_pops(
            self.geo.mun_codes, self.PARAMS, self.geo.year
        )
        # Interest
        # Average interest rate - Earmarked new operations - Households - Real estate financing - Market rates
        # PORT. Taxa média de juros das operações de crédito com recursos direcionados - Pessoas físicas -
        # Financiamento imobiliário com taxas de mercado. BC series 433. 25497. 4390.
        # Values before 2011-03-01 when the series began are set at the value of 2011-03-01. After, mean.
        interest = pd.read_csv(f"input/interest_{self.PARAMS['INTEREST']}.csv")
        interest.date = pd.to_datetime(interest.date)
        self.interest = interest.set_index("date")
        # sbpe/fgts rates are regulated independently of SELIC; governed by INTEREST_HOUSING param.
        housing_key = self.PARAMS.get('INTEREST_HOUSING', 'media')
        housing_interest = pd.read_csv(f"input/planhab_funds/interest_housing_{housing_key}.csv")
        housing_interest.date = pd.to_datetime(housing_interest.date)
        self.housing_interest = housing_interest.set_index("date")

        # Subsidies configuration: convert flat value to per-sector defaultdict
        level = self.PARAMS['ECO_INVESTMENT_SUBSIDIES']
        self.PARAMS['ECO_INVESTMENT_SUBSIDIES'] = defaultdict(lambda: level)
        # Targeted sectors: zero out non-targeted sectors if enabled
        if self.PARAMS['TARGETED_SUBSIDIES']:
            sectors = pd.read_csv('input/emissions_sectors.csv', dtype={'mun_code': str}).isic_12
            for sector in sectors:
                if sector not in self.PARAMS['TARGETED_SECTORS']:
                    self.PARAMS['ECO_INVESTMENT_SUBSIDIES'][sector] = 0

    def update_pop(self, old_region_id, new_region_id):
        if old_region_id and new_region_id:
            # Agents are moving from the old to the new region
            self.mun_pops[old_region_id[:7]] -= 1
            self.reg_pops[old_region_id] -= 1
            self.mun_pops[new_region_id[:7]] += 1
            self.reg_pops[new_region_id] += 1
        elif old_region_id is None:
            # New agents are coming into the new region
            self.mun_pops[new_region_id[:7]] += 1
            self.reg_pops[new_region_id] += 1
        elif new_region_id is None:
            # Agents have died
            self.mun_pops[old_region_id[:7]] -= 1
            self.reg_pops[old_region_id] -= 1

    def generate(self):
        """Spawn or load regions, agents, houses, families, and firms"""
        save_file = "{}.agents".format(self.output.save_name)
        if not os.path.isfile(save_file) or conf.RUN["FORCE_NEW_POPULATION"]:
            self.logger.logger.info("Creating new agents")
            # Key moment when creation of agents happen!
            regions = self.generator.create_regions()
            agents, houses, families, firms = self.generator.create_all(regions)
            agents = {
                a: agents[a] for a in agents.keys() if agents[a].address is not None
            }
            with open(save_file, "wb") as f:
                pickle.dump([agents, houses, families, firms, regions], f)
        else:
            self.logger.logger.info("Loading existing agents")
            with open(save_file, "rb") as f:
                agents, houses, families, firms, regions = pickle.load(f)
            # This Generator did not mint these ids, so its counter is behind them.
            self.generator.resume_ids(agents, houses, families, firms)

        # Initialize populations directly
        for agent in agents.values():
            r_id = agent.region_id
            mun_code = r_id[:7]
            self.reg_pops[r_id] += 1
            self.mun_pops[mun_code] += 1
        return regions, agents, houses, families, firms, self.generator.central

    def run(self, log=True):
        """Runs the simulation"""
        self.logger.logger.info("Starting run.")
        self.logger.logger.info("Output: {}".format(self.output.path))
        if log:
            self.logger.logger.info(
                "Params: {}".format(json.dumps(self.PARAMS, indent=4, default=str))
            )
            self.logger.logger.info("Seed: {}".format(self._seed))

            self.logger.logger.info("Running...")
        starting_day = self.PARAMS["STARTING_DAY"]
        total_days = self.PARAMS["TOTAL_DAYS"]
        while self.clock.days < starting_day + datetime.timedelta(days=total_days):
            self.daily()
            if self.clock.months == 1 and conf.RUN["SAVE_TRANSIT_DATA"]:
                self.output.save_transit_data(self, "start")
            if self.clock.new_month:
                self.monthly()
            if self.clock.new_quarter:
                self.quarterly()
            if self.clock.new_year:
                self.yearly()
            self.clock.days += datetime.timedelta(days=1)

        if conf.RUN["PRINT_FINAL_STATISTICS_ABOUT_AGENTS"]:
            self.logger.log_outcomes(self)

        if conf.RUN["SAVE_TRANSIT_DATA"]:
            self.output.save_transit_data(self, "end")
        self.output.close()
        self.logger.logger.info("Simulation completed.")

    @property
    def rent_ratio(self):
        """Monthly rent / house price"""
        return self.house_values.rent_ratio if self.house_values else self.PARAMS['INITIAL_RENTAL_PRICE']

    def initialize(self):
        """Initiating simulation"""
        self.logger.logger.info("Initializing...")

        (
            self.regions,
            self.agents,
            self.houses,
            self.families,
            self.firms,
            self.central,
        ) = self.generate()
        # The run's draws start from the seed whether the population was created or loaded from file
        self.seed.seed(self._seed)
        self.seed_np.seed(self._seed)
        self.central.ledger = self.ledger
        self.house_values = HouseValues(self.PARAMS)
        House.price_scale = self.house_values.price_scale
        for house in self.houses.values():
            house.price *= House.price_scale
        House.area_scale = {}
        House.land_base = {}
        House.land_index = None
        rent_level = self.PARAMS.get('RENT_LEVEL', 'legacy')
        if rent_level in ('census', 'census_ap'):
            if rent_level == 'census_ap':
                House.land_base = self.house_values.census_rent_scale(self.houses.values(), self.regions, 'acp')
            House.area_scale = self.house_values.census_rent_scale(self.houses.values(), self.regions,
                                                                   'ap' if rent_level == 'census_ap' else 'acp')
            for house in self.houses.values():
                factor = House.area_scale.get(house.region_id, 1.0)
                house.price *= factor
                if house.rent_data is not None:
                    house.rent_data = house.rent_data[0] * factor, house.rent_data[1]
        if self.PARAMS.get('LAND_RULE', 'share') == 'residual':
            House.set_land_index(self.houses.values(), self.regions)
        House.build_mix = None
        if House.steps:
            House.set_build_mix(self.houses.values())
        # Also for a population loaded from file
        set_sector_productivity(self, self.firms.values())
        Agent.wage_profile = self.wage_profile()
        self.initial_income_by_weight()
        self.initial_money_from_income()
        for family in self.families.values():
            family.start_permanent_income()

        if self.transport.matrix is not None:
            self.transport.check_coverage(self.regions.keys())
            self.transport.calibrate_cost(self.regions, self.reg_pops)

        self.pop_start = dict(self.mun_pops)
        self.pop_growth = population.census_growth(self.pop_start)

        # Group regions into their municipalities
        for region_id in self.regions.keys():
            mun_code = region_id[:7]
            self.mun_to_regions[mun_code].add(region_id)
        # Region order feeds the sequence of random draws downstream, so it must be
        # stable across processes.
        for mun_code, regions in self.mun_to_regions.items():
            self.mun_to_regions[mun_code] = sorted(regions)
        self.participation = Participation(self.mun_to_regions, self._seed,
                                           self.PARAMS.get('PARTICIPATION_EDUCATION', False))
        # Monthly separation and job-finding rates (LABOUR_FLOWS); 'education': {level: rate}, and layoffs pick an
        # employee with probability proportional to the separation rate of the employee's level
        flows = self.PARAMS.get('LABOUR_FLOWS', 'legacy')
        if flows in ('data', 'education'):
            self.separation_rate, self.job_finding = labour_flows(by_level=flows == 'education')
        else:
            self.separation_rate, self.job_finding = self.PARAMS.get('NATURAL_SEPARATION_RATE', 0.0), None
        if flows == 'education':
            from world.own_account import level
            separation = self.separation_rate
            Firm.layoff_weight = staticmethod(lambda agent: separation[level(agent)])
        else:
            Firm.layoff_weight = None
        # ON_THE_JOB_SEARCH 'pme': {level: monthly search rate of employees}; job_moves: this month's rows of
        # job_moves.csv
        self.search_rate = job_search() if self.PARAMS.get('ON_THE_JOB_SEARCH', 'off') == 'pme' else None
        self.job_moves = []
        # POSTING_EDUCATION_SCREEN: this month's rows of hiring_screen.csv
        self.hiring_screen = []
        self.stats.participation = self.participation
        self.social_transfers = SocialTransfers(self.mun_to_regions, self.PARAMS['REAIS_PER_MONEY_UNIT'],
                                               self.PARAMS.get('PENSIONS', 'rgps'))
        self.investment_rate = float(pd.read_csv('input/investment_rate_2015.csv', sep=';').investment_rate.iloc[0])
        ConstructionFirm.planned = self.PARAMS.get('CONSTRUCTION_PLAN', 'pipeline') == 'sales'
        # CONSTRUCTION_OFFER 'trailing': months of pay a builder's offer averages, 0 for this month's pay
        ConstructionFirm.offer_months = (int(self.PARAMS['CONSTRUCTION_ACC_CASH_FLOW'])
                                         if self.PARAMS.get('CONSTRUCTION_OFFER', 'month') == 'trailing' else 0)
        # CONSTRUCTION_PAY 'trailing': months of value added a builder's wage bill averages, 0 for this month's
        ConstructionFirm.pay_months = (int(self.PARAMS['CONSTRUCTION_ACC_CASH_FLOW'])
                                       if self.PARAMS.get('CONSTRUCTION_PAY', 'month') == 'trailing' else 0)
        Firm.vale_transporte = self.PARAMS['PUBLIC_TRANSIT_COST']
        # TRANSPORT_MONEY 'fare': the monthly fare bill (set_fare_bill), None otherwise
        self.fare_mode = self.PARAMS.get('TRANSPORT_MONEY', 'distance') == 'fare'
        Firm.fare_bill = 0.0 if self.fare_mode else None
        # FARE_SUBSIDY: the bill at FARE_INCOME_SHARE less the bill in force (set_fare_bill)
        self.fare_gap = 0.0
        subsidy = self.PARAMS.get('FARE_SUBSIDY', 'off')
        if subsidy not in ('off', 'gap', 'external'):
            raise ValueError("FARE_SUBSIDY is 'off', 'gap' or 'external', not {!r}".format(subsidy))
        self.fare_subsidy = subsidy != 'off'
        if self.fare_subsidy and not (self.fare_mode and self.PARAMS.get('GOV_REVISED', False)):
            raise ValueError("FARE_SUBSIDY needs TRANSPORT_MONEY 'fare' and GOV_REVISED")
        # CAR_OWNERSHIP 'census': car status by ACP and wage decile, Census 2010 (world/cars.py); 'census2022': that
        # table at the Census 2022 private-vehicle share of commuters; 'deciles' draws it from
        # WAGE_TO_CAR_OWNERSHIP_QUANTILES for job candidates with a wage
        self.car_ownership = None
        if self.PARAMS.get('CAR_OWNERSHIP', 'census') in ('census', 'census2022'):
            self.car_ownership = CarOwnership(self.geo.processing_acps, self._seed, self.PARAMS['CAR_OWNERSHIP'])
        # COMMUTE_ACCEPTANCE 'census' / 'census2022': candidates accept offers with a probability falling in commute
        # minutes
        self.commute_acceptance = None
        acceptance = self.PARAMS.get('COMMUTE_ACCEPTANCE', 'off')
        if acceptance != 'off':
            if self.transport.matrix is None or not self.PARAMS.get('TRANSPORT_WEIGHTS'):
                raise ValueError("COMMUTE_ACCEPTANCE %r needs TRANSPORT_WEIGHTS and its travel-time matrix" % acceptance)
            if self.PARAMS.get('TRANSPORT_BASE', 'partner') == 'census2022':
                if acceptance != 'census2022':
                    raise ValueError("TRANSPORT_BASE 'census2022' needs COMMUTE_ACCEPTANCE 'census2022' or 'off'")
                # P(t) fitted on the Census-scaled minutes
                acceptance = 'census2022_census_base'
            self.commute_acceptance = CommuteAcceptance(self.geo.processing_acps, self.PARAMS['TRANSPORT_WEIGHTS'],
                                                        acceptance)
        # LOCATION_CHOICE 'logit': families trade housing for commuting time (world/location.py)
        self.location_choice = None
        if self.PARAMS.get('LOCATION_CHOICE', 'off') == 'logit':
            if self.transport.matrix is None:
                raise ValueError("LOCATION_CHOICE 'logit' needs a travel-time matrix")
            self.location_choice = LocationChoice(self)
        # The salary (before the worker's contributions) as a share of the gross wage, and as a multiple of the wage paid
        Firm.salary_share = self.PARAMS.get('SALARY_SHARE', 1.0)
        self.salary_factor = Firm.salary_share / (1 - self.PARAMS['TAX_LABOR']) if 'SALARY_SHARE' in self.PARAMS else 1.0
        self.fgts = FgtsAccounts(self) if self.PARAMS.get('FGTS_ACCOUNT', False) else None
        Firm.fgts = self.fgts
        self.self_build = SelfBuild(self) if self.PARAMS.get('SELF_BUILT', False) else None
        if self.PARAMS.get('HOUSEHOLD_FORMATION', 'unions') == 'headship':
            if self.PARAMS['MARRIAGE'] != 'census':
                raise ValueError("HOUSEHOLD_FORMATION 'headship' needs MARRIAGE 'census'")
            self.headship = Headship(self)
        if self.PARAMS.get('POSTING_EDUCATION', 'off') == 'census':
            self.posting_education = posting_education(self.mun_to_regions)
        elif self.PARAMS.get('POSTING_EDUCATION', 'off') == 'municipality':
            self.posting_education = posting_education_by_municipality(self.mun_to_regions)
        if self.PARAMS.get('POSTING_EDUCATION_SCREEN', False) and self.posting_education is None:
            raise ValueError("POSTING_EDUCATION_SCREEN needs POSTING_EDUCATION 'census' or 'municipality'")
        for key in ('HIRING_SAMPLE', 'HIRING_SAMPLE_STARTUP'):
            if self.PARAMS.get(key) in ('commute', 'commute_only') and self.commute_acceptance is None:
                raise ValueError("%s %r needs COMMUTE_ACCEPTANCE" % (key, self.PARAMS[key]))
            if self.PARAMS.get(key) == 'gravity' and self.transport.matrix is None:
                raise ValueError("%s 'gravity' needs a travel-time matrix" % key)
        if self.PARAMS.get('HIRING_RULE', 'score') == 'applications':
            if self.posting_education is None or self.commute_acceptance is None:
                raise ValueError("HIRING_RULE 'applications' needs POSTING_EDUCATION 'census' and COMMUTE_ACCEPTANCE")
            self.labor_market.load_applications(self.mun_to_regions)
        self.own_account = OwnAccountPools(self)
        self.regional_market.pools = self.own_account
        # The pool's share of value added is no longer firms'
        Firm.wage_shares = self.own_account.firm_wage_shares(
            pd.read_csv('input/firm_income_2015.csv', sep=';').set_index('sector').wage_share.to_dict())

        # First jobs allocated
        # Create an existing job market
        self.labor_market.look_for_jobs(self.agents)
        total = actual = self.labor_market.num_candidates
        actual_unemployment = self.stats.global_unemployment_rate
        # Share of the active left without a job
        target = self.participation.unemployment
        self.own_account.start(self.labor_market.candidates, target)
        self.labor_market.candidates = [c for c in self.labor_market.candidates if c.firm_id is None]
        actual = self.labor_market.num_candidates
        # STARTUP_JOBS 'census': the firm jobs still missing to the target, less Government's, placed by municipality
        startup_quota = None
        if self.PARAMS.get('STARTUP_JOBS', 'off') == 'census':
            gov_staff = sum(f.num_employees for f in self.firms.values() if f.sector == 'Government')
            gov_missing = max(0, self.labor_market.gov_target(self) - gov_staff)
            jobs = max(0, math.ceil(actual - target * total) - gov_missing)
            startup_quota = startup_quotas(self.firms.values(), self.geo.processing_acps, jobs)
        self.labor_market.startup = True
        while actual / total > target:
            before = actual
            # Government is staffed to its RAIS headcount by gov_hire_fire, not by one post per firm:
            # otherwise it takes start-up hires in proportion to its firm count, and sheds the excess in month 1.
            self.labor_market.gov_hire_fire(self)
            n_gov = len(self.labor_market.available_postings)
            self.labor_market.hire_fire(self.firms, 1, initialize=True, startup_quota=startup_quota)
            # No more posts than the jobs still missing to the target
            self.labor_market.cap_postings(n_gov, math.ceil(actual - target * total))
            # assign_post matches no one with fewer than two postings
            unmatched = len(self.labor_market.available_postings) < 2
            self.labor_market.assign_post(actual_unemployment, None, self.PARAMS)
            self.labor_market.look_for_jobs(self.agents)
            actual = self.labor_market.num_candidates
            # Nobody hired or fired: every later pass would repeat this one
            if unmatched and actual == before:
                break
        self.labor_market.startup = False
        self.labor_market.reset()
        if self.car_ownership is not None:
            self.car_ownership.update(self.agents.values(), None)
        divisor = set_productivity_level(self)
        self.logger.logger.info(f'PRODUCTIVITY_MAGNITUDE_DIVISOR {divisor:.4f}')
        size_initial_capital(self)

        for i, family in enumerate(self.families.values()):
            head_family = max(family.members.values(), key=lambda x: x.last_wage)
            head_family.set_head_family()

        # Update initial pop
        for region in self.regions.values():
            region.pop = self.reg_pops[region.id]
        self.money_initial = money_stock_total(self)
        self.central.equity_target = self.central.equity()

    def tax_data(self):
        """TAX_RATES 'data': the 2010 rates replace the TAX_* values; the product tax rates go to Firm"""
        Firm.product_tax = Firm.product_tax_sales = None
        if self.PARAMS.get('TAX_RATES', 'legacy') != 'data':
            return
        product = pd.read_csv('input/product_tax_2010.csv', sep=';').set_index('sector')
        Firm.product_tax, Firm.product_tax_sales = product.domestic.to_dict(), product.sales.to_dict()
        rates = pd.read_csv('input/taxes_2010.csv', sep=';').set_index('tax').rate
        shares = pd.read_csv('input/tax_shares_2010.csv', sep=';').set_index('acp')
        acps = [a for a in self.PARAMS['PROCESSING_ACPS'] if a in shares.index]
        self.PARAMS.update(TAX_LABOR=float(rates['labour']), TAX_FIRM=float(rates['firm']),
                           TAX_RENT=float(rates['rent']), SALARY_SHARE=float(rates['salary_share']),
                           TAX_PROPERTY=float(shares.loc[acps, 'iptu_rate'].mean() if acps
                                              else shares.iptu_rate.median()))

    def leave_labour_force(self):
        """Employed agents no longer active leave their job, which the firm may refill"""
        for agent in self.agents.values():
            if agent.firm_id is not None and not self.participation.is_active(agent):
                firm = self.firms.get(agent.firm_id)
                if firm is not None and agent.id in firm.employees:
                    del firm.employees[agent.id]
                    firm.pending_replacements += 1
                agent.firm_id = None
                agent.set_commute(None)
                if self.fgts is not None:
                    self.fgts.release(agent)

    def wage_profile(self):
        """The run's ACP row of input/wage_dispersion_2010.csv ('BRASIL' if it has none)"""
        table = pd.read_csv('input/wage_dispersion_2010.csv', sep=';').set_index('acp')
        acps = [a for a in self.geo.processing_acps if a in table.index]
        row = table.loc[acps[0] if len(acps) == 1 else 'BRASIL']
        return float(row.age_b1), float(row.age_b2), float(row.resid_sd), self._seed

    def initial_income_by_weight(self):
        """Each area's initial Census income is shared among its families in proportion to the
        wage weights of their members aged 10+, instead of per person"""
        alpha = self.PARAMS['PRODUCTIVITY_EXPONENT']
        by_region = defaultdict(list)
        for family in self.families.values():
            if family.region_id is not None:
                by_region[family.region_id].append(family)
        for families in by_region.values():
            total = sum(f.permanent_income for f in families)
            weights = [sum(m.wage_weight(alpha) for m in f.members.values() if m.age >= 10) for f in families]
            if total > 0 and sum(weights) > 0:
                for f, w in zip(families, weights):
                    f.permanent_income = total * w / sum(weights)

    def initial_money_from_income(self):
        """Each family's members aged 10+ hold WEALTH_TARGET_MONTHS of its Census income per
        person (its initial permanent income over them), times their own draw over the draw's mean"""
        income, adults = 0.0, 0
        for family in self.families.values():
            n = sum(1 for m in family.members.values() if m.age >= 10)
            if n:
                self.generator.money_from_income(family.members.values(), family.permanent_income / n)
                income += family.permanent_income
                adults += n
        self.income_per_person = income / adults if adults else 0.0

    def daily(self):
        pass

    def search_on_the_job(self):
        """ON_THE_JOB_SEARCH 'pme': each employee aged 17-69 of a firm (own-account workers apart) joins the month's
        job seekers with the PME 2010 search rate of its education level; returns the employees and the seekers by
        level"""
        from world.own_account import level
        eligible = [a for a in self.agents.values() if a.firm_id is not None and 16 < a.age < 70
                    and a.family is not None and a.firm_id in self.firms
                    and not (self.firms[a.firm_id].own_account or self.firms[a.firm_id].pool)]
        draws = self.seed_np.random(len(eligible))
        employees, seekers = defaultdict(int), defaultdict(int)
        searchers = []
        for a, r in zip(eligible, draws):
            k = level(a)
            employees[k] += 1
            if r < self.search_rate[k]:
                seekers[k] += 1
                searchers.append(a)
        self.labor_market.on_the_job = set(searchers)
        self.labor_market.candidates += searchers
        return employees, seekers

    def data_fallbacks(self):
        """Settings whose data cover some ACPs only. Without a travel-time matrix: LOCATION_CHOICE 'off',
        COMMUTE_ACCEPTANCE 'off', and a HIRING_SAMPLE or HIRING_SAMPLE_STARTUP that reads minutes ('gravity',
        'commute', 'commute_only') 'metro'. CAR_OWNERSHIP 'census2022' is 'census' where a processing ACP has no
        Census 2022 row. Each change is logged."""
        changes = {}
        if self.transport.matrix is None:
            if self.PARAMS.get('LOCATION_CHOICE', 'off') != 'off':
                changes['LOCATION_CHOICE'] = 'off'
            if self.PARAMS.get('COMMUTE_ACCEPTANCE', 'off') != 'off':
                changes['COMMUTE_ACCEPTANCE'] = 'off'
            for key in ('HIRING_SAMPLE', 'HIRING_SAMPLE_STARTUP'):
                if self.PARAMS.get(key) in ('gravity', 'commute', 'commute_only'):
                    changes[key] = 'metro'
        if self.PARAMS.get('CAR_OWNERSHIP') == 'census2022' and not cars_covered(self.geo.processing_acps, 'census2022'):
            changes['CAR_OWNERSHIP'] = 'census'
        for key, value in changes.items():
            self.logger.logger.info('%s %r -> %r: no data for %s', key, self.PARAMS[key], value,
                                    ', '.join(self.geo.processing_acps))
            self.PARAMS[key] = value

    def set_fare_bill(self):
        """TRANSPORT_MONEY 'fare': the monthly fare bill is FARE_INCOME_SHARE times the mean of last month's salaries
        of agents in a job with a positive wage, 0 before any wage is paid. A firm employee's salary is its wage paid
        times salary_factor, an own-account worker's its pay."""
        wages = [a.last_wage * (1.0 if self.firms[a.firm_id].pool else self.salary_factor)
                 for a in self.agents.values()
                 if a.firm_id is not None and a.firm_id in self.firms and a.last_wage is not None and a.last_wage > 0]
        mean = float(np.mean(wages)) if wages else 0.0
        Firm.fare_bill = self.fare_share() * mean if wages else 0.0
        self.fare_gap = max(0.0, self.PARAMS['FARE_INCOME_SHARE'] - self.fare_share()) * mean

    def pay_fare_subsidy(self):
        """FARE_SUBSIDY 'gap': for each agent without a private vehicle paid a wage this month (firm employee or
        own-account worker), fare_gap goes into its home region's transport treasure and is owed by the home
        municipality's public investment (Funds.charge_fare_subsidy). FARE_SUBSIDY 'external': the same, paid from
        outside the ACP"""
        self.funds.fare_subsidy_month = self.funds.fare_subsidy_external_month = 0.0
        if self.fare_gap <= 0:
            return
        for agent in self.agents.values():
            if agent.wage_paid > 0 and not agent.has_car and agent.firm_id is not None and agent.family is not None:
                region_id = agent.family.house.region_id
                self.regions[region_id].collect_taxes(self.fare_gap, 'transport')
                self.funds.fare_subsidy_due[region_id[:7]] += self.fare_gap
                self.funds.fare_subsidy_month += self.fare_gap

    def fare_share(self):
        """FARE_INCOME_SHARE, moved toward FARE_INCOME_SHARE_FUTURE by the share of the future network in force: 0 on
        the base network, the phi of a TRANSPORT_SCHEDULE, 1 on a named future state"""
        share = self.PARAMS['FARE_INCOME_SHARE']
        future = self.PARAMS.get('FARE_INCOME_SHARE_FUTURE')
        if future is None or self.transport.matrix is None:
            return share
        spec = self.transport.spec_at(self.clock.days)
        phi = (0.0 if spec == 'base' else 1.0) if isinstance(spec, str) else spec
        return share + phi * (future - share)

    def monthly(self):
        if self.fare_mode:
            self.set_fare_bill()
        if self.transport.matrix is not None:
            self.transport.update(self.clock.days)
            # Keep commutes current with the network in force and with house moves; own-account workers have none
            for agent in self.agents.values():
                if agent.firm_id is not None and agent.family is not None:
                    firm = self.firms.get(agent.firm_id)
                    if firm is not None and not firm.pool:
                        agent.set_commute(firm, self.transport)
        if self.location_choice is not None:
            self.location_choice.prepare()
        # Set interest rates
        interests = self.interest[
            self.interest.index.date == self.clock.days][['interest', 'mortgage', ]].iloc[0]
        mask = self.housing_interest.index.normalize() == pd.to_datetime(self.clock.days)
        housing_interests = self.housing_interest.loc[mask].iloc[0]

        mortgage = housing_interests['mortgage'] if 'mortgage' in housing_interests else interests['mortgage']
        values = [interests['interest'], mortgage, housing_interests['sbpe'], housing_interests['fgts']]
        self.central.set_interest(*values)

        current_unemployment = self.stats.global_unemployment_rate

        # Create new land licenses.
        # Small cities have fewer neighborhoods but proportionally more free urban land,
        # so we ensure a city-wide floor: effective rate = max(per-region param, floor/n_regions).
        licenses_per_region = self.PARAMS["EXPECTED_LICENSES_PER_REGION"]
        min_city_monthly = self.PARAMS.get("LICENSE_MIN_CITY_MONTHLY", 0)
        if min_city_monthly > 0:
            n_regions = len(self.regions)
            licenses_per_region = max(licenses_per_region, min_city_monthly / n_regions)
        for region in self.regions.values():
            region.licenses += self.seed_np.poisson(lam=licenses_per_region)

        # Firms that stayed insolvent or idle leave, then new firms enter according to average historical growth
        firm_exit(self)
        firm_growth(self)

        # Update firm products
        prod_exponent = self.PARAMS["PRODUCTIVITY_EXPONENT"]
        prod_magnitude_divisor = self.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"]
        [f.reset_amount_sold() for f in self.firms.values()]
        # Build sector→firm map once per month and pass to update_product_quantity
        sector_firm_map = {}
        for f in self.firms.values():
            sector_firm_map.setdefault(f.sector, []).append(f)
        # Private firms other than builders produce for last month's demand plus the stock target; builders plan on the
        # house pipeline and Government's headcount is set by its budget
        plan = self.PARAMS.get("INVENTORY_TARGET_RATIO", 0.0)
        self.own_account.produce(prod_exponent, prod_magnitude_divisor)
        for firm in self.firms.values():
            firm.update_product_quantity(prod_exponent, prod_magnitude_divisor,
                                         self.regional_market,
                                         self.firms,
                                         self.seed,
                                         sector_firm_map,
                                         plan if plans_sales(firm) else None)

        # Call demographics
        # Update agent life cycles
        for state in self.geo.states_on_process:
            mortality_men = self.m_men[state]
            mortality_women = self.m_women[state]
            fertility = self.f[state]

            state_str = state_string(state, STATES_CODES)

            birthdays = defaultdict(list)
            for agent in self.agents.values():
                if (
                    self.clock.months == agent.month
                    and agent.region_id[:2] == state_str
                ):
                    birthdays[agent.age].append(agent)

            demographics.check_demographics(
                self,
                birthdays,
                self.clock.year,
                mortality_men,
                mortality_women,
                fertility,
            )

        # Calculate head_rate as input for immigration adjustments
        self.stats.calculate_head_rate(self.families.values(), self.clock.days.strftime("%Y-%m-%d"))

        # Adjust population for immigration
        population.immigration(self)

        # Adjust families for marriages
        if self.PARAMS['MARRIAGE'] == 'census':
            population.unions(self)
        else:
            population.marriage(self)

        # Firms initialization
        for firm in self.firms.values():
            firm.present = self.clock.days

        # FAMILIES CONSUMPTION -- using payment received from previous month
        for family in self.families.values():
            family.update_permanent_income(self.central, self.central.interest)
        # Equalize money within family members
        # Tax consumption when doing sales are realized
        if self.self_build is not None:
            self.self_build.reserve()
        self.regional_market.consume()
        if self.self_build is not None:
            self.self_build.pay()
        # Government firms consumption
        self.regional_market.government_consumption()
        # Investment demand from last month's payout
        self.regional_market.firm_investment()
        # Exports to the rest of Brazil
        self.external.final_consumption()
        # Make rent payments
        self.housing.process_monthly_rent(self)
        # Collect loan repayments
        self.central.collect_loan_payments(self)

        # FIRMS
        # Accessing dictionary parameters outside the loop for performance
        tax_labor = self.PARAMS["TAX_LABOR"]
        tax_firm = self.PARAMS["TAX_FIRM"]
        is_policy_active = self.clock.days > self.PARAMS['STARTING_DAY'] + datetime.timedelta(self.PARAMS['ECO_POLICY_DAYS'])
        tax_emission = self.PARAMS["TAX_EMISSION"] if is_policy_active else 0
        relevance_unemployment = self.PARAMS["RELEVANCE_UNEMPLOYMENT_SALARIES"]
        sticky = self.PARAMS["STICKY_PRICES"]
        markup = self.PARAMS["MARKUP"]
        const_cash_flow = self.PARAMS["CONSTRUCTION_ACC_CASH_FLOW"]
        price_ruggedness = self.PARAMS["PRICE_RUGGEDNESS"]
        inventory_target_ratio = self.PARAMS.get("INVENTORY_TARGET_RATIO", 0.0)
        price_markup_cap = self.PARAMS.get("PRICE_MARKUP_CAP", 0.25)
        demand_signal_unmet = self.PARAMS.get("DEMAND_SIGNAL_UNMET", False)
        price_demand_response = self.PARAMS.get("PRICE_DEMAND_RESPONSE", 0.0)
        price_refusal_cap = self.PARAMS.get("PRICE_REFUSAL_CAP", False)
        tax_transport = self.PARAMS["TAX_TRANSPORT"]
        plan = inventory_target_ratio
        self.avg_prices, _ = self.stats.update_price(self.firms, mid_simulation_calculus=True)
        # Tradable firms price against the tradable average, capped at import parity, with no price response to refused
        # demand; the others against the non-tradable average
        tradables = set(self.PARAMS['TRADABLE_SECTORS'])
        avg_t, avg_n = self.stats.group_prices(self.firms, tradables)
        avg_t, avg_n = avg_t or self.avg_prices, avg_n or self.avg_prices
        parity_ceiling = import_parity(self.PARAMS)
        for agent in self.agents.values():
            agent.wage_paid = 0.0
        for firm in self.firms.values():
            # Tax workers when paying salaries
            firm.make_payment(
                self.regions,
                current_unemployment,
                prod_exponent,
                tax_labor,
                relevance_unemployment,
                tax_transport)
            # Firms update generated externalities, based on own sector and this month's revenue
            firm.create_externalities(self.regions, tax_emission, self.PARAMS['EMISSIONS_PARAM'],
                                      self.PARAMS['EMISSIONS_BASE'])
            # Tax firms before profits: (revenue - salaries paid)
            firm.pay_taxes(self.regions, tax_firm)
            # Profits are after taxes
            firm.calculate_profit()
            # Check whether it is necessary to update prices
            tradable = firm.sector in tradables
            firm.decision_on_prices_production(
                sticky,
                markup,
                self.seed_np,
                self.price_reference(tradable, avg_t, avg_n),
                prod_exponent,
                prod_magnitude_divisor,
                const_cash_flow,
                price_ruggedness,
                inventory_target_ratio,
                price_markup_cap,
                demand_signal_unmet,
                0.0 if tradable else price_demand_response,
                parity_ceiling[firm.sector] if tradable else None,
                plan if plans_sales(firm) else None,
                price_refusal_cap,
            )
            firm.invest_eco_efficiency(
                self.regional_market,
                self.regions,
                self.seed_np)
        if self.fare_subsidy:
            self.pay_fare_subsidy()

        pay_out_national(self)
        self.social_transfers.pay(self)

        # Construction firms
        # Probability depends (strongly) on market supply
        if self.PARAMS["OFFER_SIZE_ON_PRICE"]:
            vacancy = self.stats.vacancy_rate
        else:
            vacancy = .1
        construction_firms = [f for f in self.firms.values() if f.sector == 'Construction' and not f.own_account]

        for firm in construction_firms:
            # See if firm can build a house
            firm.plan_house(
                self.regions.values(),
                self.PARAMS,
                self,
                self.seed_np,
                vacancy,
            )
            # See whether a house has been completed. If so, register. Else, continue
            house = firm.build_house(self.regions, self.generator)
            if house is not None:
                self.houses[house.id] = house

        # Initiating Labor Market
        # AGENTS
        self.leave_labour_force()
        self.labor_market.look_for_jobs(self.agents)
        # LABOUR_FLOWS 'data': a job seeker meets the month's posts with the observed job-finding rate
        if self.job_finding is not None:
            candidates = self.labor_market.candidates
            draws = self.seed_np.random(len(candidates))
            if isinstance(self.job_finding, dict):
                from world.own_account import level
                self.labor_market.candidates = [c for c, r in zip(candidates, draws) if r < self.job_finding[level(c)]]
            else:
                self.labor_market.candidates = [c for c, r in zip(candidates, draws) if r < self.job_finding]
        self.labor_market.candidates = self.own_account.pin(self.labor_market.candidates)
        if self.search_rate is not None:
            searched = self.search_on_the_job()

        # FIRMS
        # Government labor first (initialization is for all firms, government specific is monthly)
        self.labor_market.gov_hire_fire(self)
        # Check if new employee needed. Check if firing is necessary
        # 3-way criteria: Wages/sales, profits, and increase production
        self.labor_market.hire_fire(self.firms, self.PARAMS["LABOR_MARKET"],
                                    fire_unpaid_months=self.PARAMS.get("FIRE_UNPAID_MONTHS", 0),
                                    planned_growth=self.PARAMS.get("PLANNED_GROWTH_POSTS", False),
                                    replace_separations=self.PARAMS.get("REPLACE_SEPARATIONS", False),
                                    gov_headcount_only=self.PARAMS.get("GOV_REVISED", False),
                                    shed_excess=True)

        # Job Matching
        # Sample used only to calculate wage deciles
        agent_values = list(self.agents.values())
        sample_size = math.floor(len(agent_values) * 0.5)
        wage_deciles = car_wage_deciles(self.seed.sample(agent_values, sample_size))
        del agent_values
        if self.car_ownership is not None:
            self.car_ownership.update(self.agents.values(), wage_deciles)
        self.labor_market.assign_post(current_unemployment, wage_deciles, self.PARAMS)
        if self.search_rate is not None:
            moves = self.labor_market.moves
            self.job_moves = [(k, searched[0][k], searched[1][k], moves[k]) for k in sorted(self.search_rate)]
            moves.clear()
        if self.PARAMS.get('POSTING_EDUCATION_SCREEN', False):
            counts = self.labor_market.screen_counts
            self.hiring_screen = [(k,) + tuple(counts[k]) for k in (1, 2, 3, 4)]
            counts.clear()
        self.own_account.monthly(current_unemployment)

        # Natural job separation: workers quit/reach contract end at an exogenous monthly rate.
        # Runs after matching so separated workers miss this month's pool and must wait
        # until next month — creating a minimum one-month unemployment spell per separation.
        sep_rate = self.separation_rate
        if sep_rate:
            eligible = [a for a in self.agents.values() if a.firm_id is not None and 16 < a.age < 70
                        and not self.firms[a.firm_id].own_account]
            draws = self.seed_np.random(len(eligible))
            if isinstance(sep_rate, dict):
                from world.own_account import level
                to_separate = [a for a, r in zip(eligible, draws) if r < sep_rate[level(a)]]
            else:
                to_separate = [a for a, s in zip(eligible, draws < sep_rate) if s]
            for agent in to_separate:
                firm = self.firms.get(agent.firm_id)
                if firm is not None and agent.id in firm.employees:
                    del firm.employees[agent.id]
                    firm.pending_replacements += 1
                agent.firm_id = None
                agent.set_commute(None)
                if self.fgts is not None:
                    self.fgts.release(agent)

        # Initiating Real Estate Market
        # Tax transaction taxes (ITBI) when selling house
        # Property tax (IPTU) collected. One twelfth per month
        house_prices = [h.price for h in self.houses.values()]
        house_price_quantiles = np.quantile(house_prices, q=np.cumsum(self.PARAMS["PERC_HOUSE_CATEGORIES"]).tolist())

        self.housing.housing_market(self, house_price_quantiles)
        for house in self.houses.values():
            house.pay_property_tax(self)

        # Family investments
        for fam in self.families.values():
            fam.invest(self.central, self.clock.year, self.clock.months, self.PARAMS)

        self.central.accrue_deposit_interest(datetime.date(self.clock.year, self.clock.months, 1))
        self.central.settle_with_national_bank()
        # Using all collected taxes to improve public services
        bank_taxes = self.central.collect_taxes()

        # Separate funds for region index update and separate for the policy case. Also, buy from intermediate market
        self.funds.invest_taxes(self.clock.year, bank_taxes)

        # Apply policies (when they are tested)
        self.funds.apply_policies()
        self.funds.buy_public_works()

        # Pass monthly information to be stored in Statistics
        self.output.save_stats_report(self, bank_taxes)
        self.stats.update_funds_base(self.clock.year)
        # Getting regional GDP
        self.output.save_regional_report(self)

        self.save_data("MONTHLY")

        if conf.RUN["PRINT_STATISTICS_AND_RESULTS_DURING_PROCESS"]:
            self.logger.info(self.clock.days)

    def price_reference(self, tradable, avg_t, avg_n):
        """Reference price of the inventory rule: P_imp under PRICE_ANCHOR 'national', else the average price of the
        firm's group, tradable (avg_t) or not (avg_n)"""
        if self.PARAMS.get('PRICE_ANCHOR', 'average') == 'national':
            return import_price(self.PARAMS)
        return avg_t if tradable else avg_n

    def quarterly(self):
        self.save_data("QUARTERLY")

    def yearly(self):
        self.save_data("ANNUALLY")

    def save_data(self, periodicity):
        """The SAVE_DATA files, at SAVE_DATA_PERIDIOCITY, from the year SAVE_DATA_FROM on"""
        first = conf.RUN.get("SAVE_DATA_FROM")
        if conf.RUN["SAVE_DATA_PERIDIOCITY"] == periodicity and (first is None or self.clock.year >= first):
            self.output.save_data(self)


def compute_region_price_stats(houses):
    """
    Precompute approximate region-level housing prices.
    Returns:
        dict: region_id -> dict with summary stats
    """
    prices_per_size_by_region = defaultdict(list)

    for h in houses:
        prices_per_size_by_region[h.region_id].append(h.price / h.size)

    region_stats = {}
    for region_id, prices_per_size in prices_per_size_by_region.items():
        if prices_per_size:
            region_stats[region_id] = {
                "median": np.median(prices_per_size),
            }
        else:
            region_stats[region_id] = {
                "median": 0.0,
            }

    return region_stats