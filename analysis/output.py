import json
import logging
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import conf
from analysis.money import LEDGER_CHANNELS, money_stock
from markets.goods import household_refused_coverable

# Files written as CSV (small, used by averaging pipeline)
_CSV_FILES = {'stats', 'regional', 'time', 'head', 'neighbourhood', 'sales'}
# Files written as Parquet (large per-agent/family/firm data)
_PARQUET_FILES = {'firms', 'banks', 'houses', 'agents', 'families', 'grave', 'construction'}

AGENTS_PATH = 'StoragedAgents'
if not os.path.exists(AGENTS_PATH):
    os.mkdir(AGENTS_PATH)

# These are the params which specifically affect agent generation.
# We check when these change so we know to re-generate the agent population.
GENERATOR_PARAMS = [
    'MEMBERS_PER_FAMILY',
    'HOUSE_VACANCY',
    'PERCENTAGE_ACTUAL_POP',
    'EXPECTED_LICENSES_PER_REGION',
    'STARTING_DAY',
    'REAIS_PER_MONEY_UNIT'
]

BENEFICIARY_STATS_COLUMNS = ('families_count', 'beneficiary_families', 'beneficiary_permanent_income',
                             'beneficiary_total_income')
HOUSE_SALES_COLUMNS = ('house_sales', 'house_sales_paid', 'house_sales_list', 'house_sales_new',
                       'house_sales_new_paid')
BENEFICIARY_REGIONAL_COLUMNS = ('families_count', 'families_total_permanent_income', 'beneficiary_families',
                                'beneficiary_permanent_income')

OUTPUT_DATA_SPEC = {
    'stats': {
        'avg': {
            'groupings': ['month'],
            'columns': 'ALL'
        },
        'columns': ['month',
                    'pop',
                    'price_level',
                    'gdp_level',
                    'gdp_growth_rate',
                    'gdp_change',
                    'unemployment',
                    'firms_median_employment',
                    "firms_total_employment",
                    'families_median_permanent_income',
                    'families_wages_received',
                    'families_commuting',
                    'families_savings',
                    'families_helped',
                    'new_families',
                    'amount_subsidised',
                    'perc_policy_money_spent',
                    'firms_total_profit',
                    'firms_median_profit',
                    'share_firms_positive_profit',
                    'firms_median_stock',
                    'firms_avg_eco_eff',
                    'firms_median_wage_paid',
                    'firms_wage_per_worker',
                    'workers_median_wage',
                    'firms_median_innovation_investment',
                    'emissions',
                    'gini_index',
                    'average_utility',
                    'pct_zero_consumption',
                    'rent_default',
                    'inflation',
                    'average_qli',
                    'house_vacancy',
                    'house_price',
                    'house_rent',
                    'house_quality',
                    'number_domiciles',
                    'affordable',
                    'p_delinquent',
                    'equally',
                    'locally',
                    'fpm',
                    'bank',
                    'emissions_fund',
                    'ext_amount_sold',
                    # Deciles of rent / permanent income among renting families.
                    # Named distinctly from the affordability_decis_* of earlier
                    # batches, which measure a different quantity: the two column
                    # families must never be pooled.
                    # rent_burden_decis_5 == affordability_median by construction.
                    'rent_burden_decis_1',
                    'rent_burden_decis_2',
                    'rent_burden_decis_3',
                    'rent_burden_decis_4',
                    'rent_burden_decis_5',
                    'rent_burden_decis_6',
                    'rent_burden_decis_7',
                    'rent_burden_decis_8',
                    'rent_burden_decis_9',
                    'rent_burden_decis_10',
                    'affordability_median',
                    # Share of renters whose permanent income is <= 0. Their rent
                    # burden is undefined and lands in the top decile, so this is
                    # what makes rent_burden_decis_10 readable. affordability_median
                    # keeps its original definition for comparability with the
                    # submitted density paper.
                    'pct_renters_zero_income',
                    'perc_fgts_used',
                    'perc_sbpe_used',
                    "active_loans",
                    "loan_requested",
                    "loan_approved",
                    "loan_approval_rate",
                    "credit_stock",
                    "bank_balance",
                    "pct_firms_increase_production",
                    # Every rejection path in Central.request_loan has a counter
                    # here, so approved + all denied_* reconciles exactly to
                    # loan_requested. Adding a path without a counter here breaks
                    # that identity; check_smoke_batch.py asserts it.
                    "denied_existing_loan",
                    "denied_invalid_term",
                    "denied_zero_capped_amount",
                    "denied_no_loan_needed",
                    "denied_affordability",
                    "denied_recursos_fgts",
                    "denied_recursos_sbpe",
                    "denied_funding_keyerror",
                    "denied_liquidity_reserve",
                    "denied_bank_limit",
                    # Firm demography: stock, and entries and exits since the previous month
                    "firms_count",
                    "firms_entered",
                    "firms_exited",
                    # Quantity refused for lack of stock / (sold + refused), goods firms (Construction's amount_sold
                    # also counts house sales in money). Recorded whether or not DEMAND_SIGNAL_UNMET acts on it
                    "firms_unmet_share",
                    # Diagnostic, same goods firms: quantity demanded (sold + refused) and refused, by buyer type; and
                    # household money that found no firm of the sector with stock (never reaches a firm)
                    "demand_household", "unmet_household",
                    "demand_government", "unmet_government",
                    "demand_input", "unmet_input",
                    "demand_external", "unmet_external",
                    "household_no_stock",
                    # Diagnostic of matching: household refused quantity that the same sector's leftover stock could
                    # have covered, right after the household round and at month end (after government and external)
                    "unmet_household_coverable", "unmet_household_coverable_end",
                    # Household money firms returned for lack of stock, after any HOUSEHOLD_RETRY (not counting
                    # household_no_stock)
                    "household_unserved",
                    # Household money spent outside the ACP, part of ext_imports
                    "household_imports",
                    # External account: monthly imports and exports (ext_recycled is 0); cumulative net position and
                    # external public funding
                    "ext_imports",
                    "ext_exports",
                    "ext_recycled",
                    "ext_net_position",
                    "ext_public_funding",
                    # Money (analysis/money.py): stock by holder at month end, household bank deposits (held as cash
                    # by the bank), money crossing the ACP's boundary by channel (cumulative, inflows positive) and
                    # the change of the stock no channel explains, which must stay at rounding level
                    "money_total",
                    "money_households",
                    "money_firms",
                    "money_public",
                    "money_bank",
                    "money_deposits",
                    *[f"money_{c}" for c in LEDGER_CHANNELS],
                    "money_unexplained",
                    # Average price of the firms with staff in TRADABLE_SECTORS and of the others
                    "price_tradable",
                    "price_nontradable",
                    # Sum of families' permanent income
                    "families_total_permanent_income",
                    # Firms' cash above their buffers paid out this month
                    "firms_profit_share_paid",
                    # Output over labour capacity this month, private firms other than builders
                    "firms_utilisation",
                    # Sum of families' income this month: wages paid, profit shares and social transfers
                    "families_total_income",
                    # Investment bought this month, local and imported
                    "firms_investment",
                    # Own-account workers and their earnings this month
                    "own_account_workers",
                    "own_account_earnings",
                    # Sum of families' wages this month, the factor that puts a wage on the Census basis (wages and
                    # salaries, before the worker's contributions and income tax: SALARY_SHARE / (1 - TAX_LABOR) with
                    # TAX_RATES 'data', else 1) and the taxes on products collected this month
                    "families_total_wages",
                    "wage_census_factor",
                    "taxes_products",
                    # Rent resident landlords received this month, before the tax on it
                    "families_rent_received",
                    # Families this month; of them, those a housing programme gave a house or an upgrade
                    # (Family.programme): their number, summed permanent income and income this month
                    *BENEFICIARY_STATS_COLUMNS,
                    # Sales negotiated in the housing market this month (programme purchases excluded): number,
                    # summed price paid and summed list price; the same number and price paid for new houses,
                    # sold by construction firms
                    *HOUSE_SALES_COLUMNS,
                    ]
    },
    'families': {
        'avg': {
            'groupings': ['month', 'mun_id'],
            'columns': ['house_price', 'house_rent', 'total_wage', 'savings', 'num_members']
        },
        'columns': ['month', 'id', 'mun_id', 'house_price', 'house_rent',
                    'total_wage', 'savings', 'num_members', 'permanent_income', 'programme']
    },
    'banks': {
        'avg': {
            'groupings': ['month'],
            'columns': 'ALL'
        },
        'columns': ['month', 'balance', 'active_loans', 'mortgage_rate', 'p_delinquent_loans',
                    'mean_loan_age', 'min_loan', 'max_loan', 'mean_loan']
    },
    'houses': {
        'avg': {
            'groupings': ['month', 'mun_id'],
            'columns': ['price', 'on_market']
        },
        'columns': ['month', 'id', 'x', 'y', 'size', 'price', 'rent', 'quality', 'qli',
                    'on_market', 'family_id', 'region_id', 'mun_id']
    },
    'firms': {
        'avg': {
            'groupings': ['month', 'firm_id'],
            'columns': ['total_balance$', 'number_employees',
                        'stocks', 'amount_produced', 'price', 'amount_sold',
                        'revenue', 'profit', 'wages_paid']
        },
        'columns': ['month', 'firm_id', 'region_id', 'mun_id',
                    'long', 'lat', 'total_balance$', 'number_employees',
                    'stocks', 'amount_produced', 'price', 'amount_sold',
                    'revenue', 'profit', 'wages_paid', 'input_cost',
                    'emissions', 'eco_eff', 'innov_investment', ' sector']
    },
    'construction': {
        'avg': {
            'groupings': ['month', 'firm_id'],
            'columns': ['total_balance$', 'number_employees',
                        'stocks', 'amount_produced', 'price', 'amount_sold',
                        'revenue', 'profit', 'wages_paid']
        },
        'columns': ['month', 'firm_id', 'region_id', 'mun_id',
                    'long', 'lat', 'total_balance$', 'number_employees',
                    'stocks', 'amount_produced', 'price', 'amount_sold',
                    'revenue', 'profit', 'wages_paid']
    },
    'regional': {
        'avg': {
            'groupings': ['month', 'mun_id'],
            'columns': 'ALL'
        },
        'columns': ['month',
                    'mun_id',
                    'commuting',
                    'pop',
                    'gdp_region',
                    'regional_gini',
                    'regional_house_values',
                    'regional_unemployment',
                    'qli_index',
                    # The two per-capita drivers of the QLI update, exactly as
                    # Region.update_qli saw them this month: municipal value added and
                    # public money applied, both monthly flows over municipal population.
                    # qli_gdp_pc is NOT gdp_percapita below, which is firm revenue rather
                    # than value added. QLI_SPEND_NORM is calibrated off their ratio.
                    'qli_gdp_pc',
                    'qli_spend_pc',
                    'gdp_percapita',
                    'treasure',
                    'equally',
                    'locally',
                    'fpm',
                    'licenses',
                    'affordability_ratio',
                    'median_permanent_income',
                    'median_affordability',
                    # MCMV acquisition diagnostics, per municipality-month.
                    # The six mcmv_stop_* columns are mutually exclusive 0/1
                    # indicators, so their average over runs reads as the
                    # probability of each stopping reason. See
                    # world/funds.py:buy_houses_give_to_families.
                    'mcmv_eligible',
                    'mcmv_units_available',
                    'mcmv_units_bought',
                    'mcmv_money_topup',
                    'mcmv_money_start',
                    'mcmv_money_residual',
                    'mcmv_stop_no_eligible',
                    'mcmv_stop_no_units',
                    'mcmv_stop_families_exhausted',
                    'mcmv_stop_budget',
                    'mcmv_stop_indivisible',
                    'mcmv_stop_units_exhausted',
                    # Melhorias, the second OGU programme, on its own pot.
                    # money_start is topup plus the residual carried over from
                    # previous months; money_residual carries into the next one.
                    'melhorias_eligible',
                    'melhorias_upgrades',
                    'melhorias_money_topup',
                    'melhorias_money_start',
                    'melhorias_money_residual',
                    # Mutually exclusive 0/1 stopping reasons, as for MCMV. Money and
                    # construction capacity are separate constraints: melhorias_stop_budget
                    # is a pot that could not cover a work, melhorias_stop_no_capacity a
                    # work no local builder could take this month.
                    'melhorias_stop_no_eligible',
                    'melhorias_stop_no_builder',
                    'melhorias_stop_no_capacity',
                    'melhorias_stop_budget',
                    'melhorias_stop_families_exhausted',
                    # Families in the municipality and their summed permanent income; the same for those a housing
                    # programme gave a house or an upgrade (Family.programme)
                    *BENEFICIARY_REGIONAL_COLUMNS]
    },
    'neighbourhood': {
        'avg': {
            'groupings': ['month', 'mun_id'],
            'columns': 'ALL'
        },
        'columns': ['month', 'mun_id', 'neigh_id', 'pop', 'neighbourhood_gdp',
                    'neighbourhood_gdp_percapita', 'neighbourhood_commuting', 'neighbourhood_gini',
                    # Region-level QLI. `regional` is aggregated to mun_id, so this is the
                    # only place intra-municipal QLI dispersion can be measured.
                    'neighbourhood_qli']
    }
}


FIRM_DEMOGRAPHY_COLUMNS = ('firms_count', 'firms_entered', 'firms_exited')
EXTERNAL_ACCOUNT_COLUMNS = ('ext_imports', 'ext_exports', 'ext_recycled', 'ext_net_position', 'ext_public_funding')
MONEY_COLUMNS = tuple(c for c in OUTPUT_DATA_SPEC['stats']['columns'] if c.startswith('money_'))
DEMAND_BY_BUYER_COLUMNS = tuple(f'{k}_{b}' for b in ('household', 'government', 'input', 'external')
                                for k in ('demand', 'unmet')) + ('household_no_stock',)
MATCHING_COLUMNS = ('unmet_household_coverable', 'unmet_household_coverable_end')


def _legacy_stats_columns_no_fgts_accounts():
    """`stats` layout of 04a4985 (2026-12-09): no money_fgts_accounts."""
    return [c for c in OUTPUT_DATA_SPEC['stats']['columns'] if c != 'money_fgts_accounts']


def _legacy_stats_columns_no_house_sales():
    """`stats` layout of 803c602 (2026-10-22): no house_sales columns."""
    return [c for c in _legacy_stats_columns_no_fgts_accounts() if c not in HOUSE_SALES_COLUMNS]


def _legacy_stats_columns_no_beneficiary():
    """`stats` layout of ps3-model-2026 (b1f809b): no families_count or beneficiary columns."""
    return [c for c in _legacy_stats_columns_no_house_sales() if c not in BENEFICIARY_STATS_COLUMNS]


def _legacy_stats_columns_no_rent_received():
    """`stats` layout of a6eabbb (2026-10-08): no families_rent_received."""
    return [c for c in _legacy_stats_columns_no_beneficiary() if c != 'families_rent_received']


def _legacy_stats_columns_no_census_basis():
    """`stats` layout of f2d2598 (2026-10-08): no families_total_wages, wage_census_factor, taxes_products."""
    return [c for c in _legacy_stats_columns_no_rent_received()
            if c not in ('families_total_wages', 'wage_census_factor', 'taxes_products')]


def _legacy_stats_columns_no_worker_wage():
    """`stats` layout of 34e0ae5 (2026-10-06): no workers_median_wage."""
    return [c for c in _legacy_stats_columns_no_census_basis() if c != 'workers_median_wage']


def _legacy_stats_columns_no_own_account():
    """`stats` layout of 5044d09 (2026-10-02): no own_account_workers, own_account_earnings."""
    return [c for c in _legacy_stats_columns_no_worker_wage() if c not in ('own_account_workers', 'own_account_earnings')]


def _legacy_stats_columns_no_investment():
    """`stats` layout with families_total_income (2026-10-02): no money_profits_out, no firms_investment."""
    return [c for c in _legacy_stats_columns_no_own_account() if c not in ('money_profits_out', 'firms_investment')]


def _legacy_stats_columns_no_income():
    """`stats` layout of 9795a66 (2026-10-01): no families_total_income."""
    return [c for c in _legacy_stats_columns_no_investment() if c != 'families_total_income']


def _legacy_stats_columns_no_social_transfers():
    """`stats` layout of 7b66b6b (2026-10-01): no money_social_transfers."""
    return [c for c in _legacy_stats_columns_no_income() if c != 'money_social_transfers']


def _legacy_stats_columns_no_utilisation():
    """`stats` layout of 5e52587 (2026-09-30): no firms_utilisation."""
    return [c for c in _legacy_stats_columns_no_social_transfers() if c != 'firms_utilisation']


def _legacy_stats_columns_no_profit_share():
    """`stats` layout of df8dab4 (2026-09-30): no firms_profit_share_paid."""
    return [c for c in _legacy_stats_columns_no_utilisation() if c != 'firms_profit_share_paid']


def _legacy_stats_columns_no_total_income():
    """`stats` layout of 08e0835 (2026-09-30): no families_total_permanent_income."""
    return [c for c in _legacy_stats_columns_no_profit_share() if c != 'families_total_permanent_income']


def _legacy_stats_columns_no_bank_profit():
    """`stats` layout of 0ddb69e (2026-09-30): no money_bank_profit_out."""
    return [c for c in _legacy_stats_columns_no_total_income() if c != 'money_bank_profit_out']


def _legacy_stats_columns_no_fgts_repaid():
    """`stats` layout of 4a1f843 (2026-09-30): no money_fgts_sbpe_repaid."""
    return [c for c in _legacy_stats_columns_no_bank_profit() if c != 'money_fgts_sbpe_repaid']


def _legacy_stats_columns_no_group_prices():
    """`stats` layout of 9144723 (2026-09-30): no price_tradable / price_nontradable."""
    return [c for c in _legacy_stats_columns_no_fgts_repaid() if c not in ('price_tradable', 'price_nontradable')]


def _legacy_stats_columns_no_household_imports():
    """`stats` layout of 0ff157f (2026-09-30): household_unserved but no household_imports."""
    return [c for c in _legacy_stats_columns_no_group_prices() if c != 'household_imports']


def _legacy_stats_columns_no_unserved():
    """`stats` layout of 9ec883b (2026-09-30): matching diagnostic but no household_unserved."""
    return [c for c in _legacy_stats_columns_no_household_imports() if c != 'household_unserved']


def _legacy_stats_columns_no_matching():
    """`stats` layout of d74a535 (2026-09-30): demand by buyer type but no matching diagnostic."""
    return [c for c in _legacy_stats_columns_no_unserved() if c not in MATCHING_COLUMNS]


def _legacy_stats_columns_no_demand_by_buyer():
    """`stats` layout of 1830dcd (2026-09-30): firms_unmet_share but no demand by buyer type."""
    return [c for c in _legacy_stats_columns_no_matching() if c not in DEMAND_BY_BUYER_COLUMNS]


def _legacy_stats_columns_no_unmet():
    """`stats` layout before 2026-09-30: no firms_unmet_share."""
    return [c for c in _legacy_stats_columns_no_demand_by_buyer() if c != 'firms_unmet_share']


def _legacy_stats_columns_no_money():
    """`stats` layout before 2026-09-29 (evening): no money stock and ledger columns."""
    return [c for c in _legacy_stats_columns_no_unmet() if c not in MONEY_COLUMNS]


def _legacy_stats_columns_no_external_account():
    """`stats` layout before 2026-09-29: no external account columns."""
    return [c for c in _legacy_stats_columns_no_money() if c not in EXTERNAL_ACCOUNT_COLUMNS]


def _legacy_stats_columns_no_firm_demography():
    """`stats` layout before 2026-09-28: no firm demography columns."""
    return [c for c in _legacy_stats_columns_no_external_account() if c not in FIRM_DEMOGRAPHY_COLUMNS]


def _legacy_stats_columns():
    """`stats` layout used by batches before 2026-08-01: no
    denied_zero_capped_amount, no pct_renters_zero_income, and the decile block
    carries affordability_decis_* rather than rent_burden_decis_*."""
    dropped = {'denied_zero_capped_amount', 'denied_no_loan_needed', 'workers_median_wage', 'families_total_wages',
               'wage_census_factor', 'taxes_products', 'families_rent_received',
               'pct_renters_zero_income', *FIRM_DEMOGRAPHY_COLUMNS, *EXTERNAL_ACCOUNT_COLUMNS, *MONEY_COLUMNS,
               *BENEFICIARY_STATS_COLUMNS, *HOUSE_SALES_COLUMNS}
    cols = [c for c in OUTPUT_DATA_SPEC['stats']['columns'] if c not in dropped]
    return [c.replace('rent_burden_decis_', 'affordability_decis_') for c in cols]


def _legacy_regional_columns_no_beneficiary():
    """`regional` layout of ps3-model-2026 (b1f809b): no families_count, families_total_permanent_income or
    beneficiary columns."""
    return [c for c in OUTPUT_DATA_SPEC['regional']['columns'] if c not in BENEFICIARY_REGIONAL_COLUMNS]


def _legacy_regional_columns_no_qli_drivers():
    """`regional` layout before the QLI drivers were emitted: no qli_gdp_pc and no
    qli_spend_pc, i.e. every run made before the fiscal leg of QLI existed (40 fields).

    Every older layout below is a subset of this one, since they all predate it.
    """
    return [c for c in _legacy_regional_columns_no_beneficiary()
            if c not in ('qli_gdp_pc', 'qli_spend_pc')]


def _legacy_regional_columns():
    """`regional` layout before the MCMV allocation diagnostics were added (18)."""
    return [c for c in _legacy_regional_columns_no_qli_drivers()
            if not c.startswith(('mcmv_', 'melhorias_'))]


def _legacy_regional_columns_no_melhorias_stops():
    """`regional` layout whose melhorias block is the five count-and-money fields
    only, carrying no stop_* indicators (35)."""
    return [c for c in _legacy_regional_columns_no_qli_drivers()
            if not c.startswith('melhorias_stop_')]


def _legacy_regional_columns_single_pot():
    """`regional` layout with the MCMV diagnostics but no per-programme pots: no
    mcmv_money_topup and no melhorias block (29)."""
    return [c for c in _legacy_regional_columns_no_qli_drivers()
            if c != 'mcmv_money_topup' and not c.startswith('melhorias_')]


LEGACY_COLUMNS = {
    'stats': [_legacy_stats_columns_no_fgts_accounts(), _legacy_stats_columns_no_house_sales(), _legacy_stats_columns_no_beneficiary(),_legacy_stats_columns_no_rent_received(), _legacy_stats_columns_no_census_basis(), _legacy_stats_columns_no_worker_wage(), _legacy_stats_columns_no_own_account(), _legacy_stats_columns_no_investment(), _legacy_stats_columns_no_income(), _legacy_stats_columns_no_social_transfers(), _legacy_stats_columns_no_utilisation(), _legacy_stats_columns_no_profit_share(), _legacy_stats_columns_no_total_income(), _legacy_stats_columns_no_bank_profit(), _legacy_stats_columns_no_fgts_repaid(), _legacy_stats_columns_no_group_prices(), _legacy_stats_columns_no_household_imports(), _legacy_stats_columns_no_unserved(), _legacy_stats_columns_no_matching(), _legacy_stats_columns_no_demand_by_buyer(), _legacy_stats_columns_no_unmet(),
              _legacy_stats_columns_no_money(), _legacy_stats_columns_no_external_account(),
              _legacy_stats_columns_no_firm_demography(),
              _legacy_stats_columns()],
    'regional': [_legacy_regional_columns_no_beneficiary(),
                 _legacy_regional_columns_no_qli_drivers(),
                 _legacy_regional_columns_no_melhorias_stops(),
                 _legacy_regional_columns_single_pot(),
                 _legacy_regional_columns()],
}


def columns_for(kind, n_fields):
    """Column names for a headerless output file that has `n_fields` fields.

    stats.csv and regional.csv are written without a header, so anything reading
    a run directory produced by an older version of this file must use the layout
    that matches *that* file rather than the current spec. Passing too many names
    to pandas silently shifts the surplus into the index instead of failing, so
    resolve the width here and raise when nothing fits.
    """
    current = OUTPUT_DATA_SPEC[kind]['columns']
    if len(current) == n_fields:
        return current
    for legacy in LEGACY_COLUMNS.get(kind, []):
        if len(legacy) == n_fields:
            return legacy
    raise ValueError(
        'No known {} layout has {} columns (current spec has {}).'.format(
            kind, n_fields, len(current)))


class Output:
    """Manages simulation outputs"""

    def __init__(self, sim, output_path):
        all_files = ['stats', 'regional', 'time', 'firms', 'banks',
                     'houses', 'agents', 'families', 'grave', 'construction',
                     'head', 'neighbourhood', 'sales', 'job_moves', 'fare_subsidy',
                     'hiring_screen']

        self.sim = sim
        self.times = []
        self.path = output_path
        self.transit_path = os.path.join(self.path, 'transit')
        if not os.path.exists(self.path):
            os.makedirs(self.path)
            os.makedirs(self.transit_path)

        for p in all_files:
            ext = 'parquet' if p in _PARQUET_FILES else 'csv'
            path = os.path.join(self.path, '{}.{}'.format(p, ext))
            setattr(self, '{}_path'.format(p), path)
            if os.path.exists(path):
                os.remove(path)

        self._pq_writers = {}

        self.save_name = '{}/{}_states_{}_acps_{}'.format(
            AGENTS_PATH,
            '_'.join([str(self.sim.PARAMS[name]) for name in GENERATOR_PARAMS]),
            '_'.join(sim.geo.states_on_process),
            '_'.join(sim.geo.processing_acps_codes))
        # Firm sectors, education, the rounding of the Census cells and partners are drawn when the population is
        # created; the suffix keeps these files apart from those of earlier versions of the model
        self.save_name += '_sectors_{}_education_census_rounding_remainder_matching_census'.format(
            self.sim.PARAMS['SECTOR_SHARES'])
        if self.sim.PARAMS['MARRIAGE'] == 'census':
            self.save_name += '_couples'
        if self.sim.PARAMS.get('HOUSE_CLASS_VALUES', 'label') == 'census':
            self.save_name += '_classes_census'
        if self.sim.PARAMS.get('STARTUP_ROUNDING', 'remainder') == 'random':
            self.save_name += '_rounding_random'

    def _write_parquet(self, name, path, data_dict):
        table = pa.table(data_dict)
        # Promote integer columns to float64 so the schema is stable across
        # quarterly batches: a numeric column that happens to be all-zero
        # (inferred as int64) in one batch but has fractional values in
        # another would otherwise crash ParquetWriter.write_table with a
        # schema mismatch.
        for i, field in enumerate(table.schema):
            if pa.types.is_integer(field.type):
                table = table.set_column(i, field.name, table.column(i).cast(pa.float64()))
        if name not in self._pq_writers:
            self._pq_writers[name] = pq.ParquetWriter(path, table.schema, compression='snappy')
        self._pq_writers[name].write_table(table)

    def close(self):
        for writer in self._pq_writers.values():
            writer.close()
        self._pq_writers.clear()

    def save_stats_report(self, sim, bank_taxes):
        # Banks
        bank = sim.central
        active = bank.active_loans()
        n_active = len(active)
        pop = len(sim.agents)
        p_delinquent = len(bank.delinquent_loans()) / n_active if n_active else 0

        firm_results = sim.stats.calculate_firms_metrics(sim.firms)
        # Work income received this month, net of the labour tax, by each worker of a firm that paid; with TAX_RATES
        # 'data', the Census measure: compensation (pay / (1 - TAX_LABOR)) x wages and salaries over compensation
        paid = [a.wage_paid for a in sim.agents.values()
                if a.firm_id is not None and a.wage_paid > 0 and sim.firms[a.firm_id].wages_paid > 0]
        census_factor = (sim.PARAMS['SALARY_SHARE'] / (1 - sim.PARAMS['TAX_LABOR']) if 'SALARY_SHARE' in sim.PARAMS
                         else 1.0)
        workers_median_wage = float(np.median(paid)) * census_factor if paid else 0.0
        price_level, inflation = sim.stats.update_price(sim.firms)
        gdp_level, gdp_growth_rate, gdp_change = sim.stats.calculate_gdp_and_eco_efficiency(sim.firms, sim.regions)
        unemployment = sim.stats.update_unemployment(sim.agents.values(), True, True)

        families_results = sim.stats.calculate_families_metrics(sim.families)
        commuting = sim.stats.update_commuting(sim.families.values())

        average_qli = sim.stats.average_qli(sim.regions)

        house_results = sim.stats.calculate_house_metrics(sim.houses)

        mun_applied_treasure = defaultdict(int)
        mun_applied_treasure['bank'] = bank_taxes
        families_helped = sim.funds.families_subsided
        amount_subsidised = sim.funds.money_applied_policy
        perc_policy_money_spent = sim.funds.perc_policy_money_spent
        # Reset for monthly (not cumulative) statistics
        sim.funds.families_subsided, sim.funds.money_applied_policy = 0, 0
        for k in ['equally', 'locally', 'fpm']:
            mun_applied_treasure[k] = sum(r.applied_treasure[k] for r in sim.regions.values())
        emissions_fund = sum(r.treasure['emissions'] for r in sim.regions.values())
        perc_fgts, perc_sbpe = sim.central.funding_usage_month(
            sim.clock.year,
            sim.clock.months,
            sim.regions.values()
        )
        # External
        ext_amount_sold = sim.external.get_external_amount_sold()

        stats_row = {
            "month": sim.clock.days,
            "pop": pop,
            "price_level": price_level,
            "gdp_level": gdp_level,
            "gdp_growth_rate": gdp_growth_rate,
            "gdp_change": gdp_change,
            "unemployment": unemployment,
            "firms_median_employment": firm_results["workers"],
            "firms_total_employment": firm_results["firms_total_employment"],
            "families_median_permanent_income": families_results["median_permanent_income"],
            "families_total_permanent_income": families_results["total_permanent_income"],
            "families_total_income": families_results["total_income"],
            "families_wages_received": families_results["median_wages"],
            "families_commuting": commuting,
            "families_savings": families_results["total_savings"],
            "families_helped": families_helped,
            'new_families': families_results["new_families"],
            "amount_subsidised": amount_subsidised,
            "perc_policy_money_spent": perc_policy_money_spent,
            "firms_total_profit": firm_results["aggregate_profits"],
            "firms_median_profit": firm_results["median_profit"],
            "share_firms_positive_profit": firm_results["share_firms_positive_profit"],
            "firms_median_stock": firm_results["median_stock"],
            "firms_avg_eco_eff": firm_results["eco_efficiency"],
            "firms_median_wage_paid": firm_results["median_wages"],
            "firms_wage_per_worker": firm_results["median_wage_per_worker"],
            "workers_median_wage": workers_median_wage,
            "firms_median_innovation_investment": firm_results["innovation_investment"],
            "emissions": firm_results["emissions"],
            "gini_index": families_results["gini"],
            "average_utility": families_results["avg_utility"],
            "pct_zero_consumption": families_results["zero_consumption_ratio"],
            "rent_default": families_results["rent_default_ratio"],
            "inflation": inflation,
            "average_qli": average_qli,
            "house_vacancy": house_results["vacancy_rate"],
            "house_price": house_results["average_house_price"],
            "house_rent": house_results["average_rent_price"],
            "house_quality": house_results["mean_quality"],
            "number_domiciles": house_results['number_domiciles'],
            "affordable": families_results["affordability_ratio"],
            "p_delinquent": p_delinquent,
            "equally": mun_applied_treasure["equally"],
            "locally": mun_applied_treasure["locally"],
            "fpm": mun_applied_treasure["fpm"],
            "bank": mun_applied_treasure["bank"],
            "emissions_fund": emissions_fund,
            "ext_amount_sold": ext_amount_sold,
            "affordability_median": families_results["median_affordability"],
            "pct_renters_zero_income": families_results["zero_income_renter_share"],
            "perc_fgts_used": perc_fgts,
            "perc_sbpe_used": perc_sbpe,
            "active_loans": n_active,
            "loan_requested": bank.loan_stats["requested"],
            "loan_approved": bank.loan_stats["approved"],
            "loan_approval_rate": bank.loan_stats["approved"] / bank.loan_stats["requested"] if bank.loan_stats[
                "requested"] else 0,
            "credit_stock": bank._outstanding_loans,
            "bank_balance": bank.balance,
            "pct_firms_increase_production": firm_results["pct_increase_production"],
            "denied_existing_loan": bank.loan_stats["denied_existing_loan"],
            "denied_invalid_term": bank.loan_stats["denied_invalid_term"],
            "denied_zero_capped_amount": bank.loan_stats["denied_zero_capped_amount"],
            "denied_no_loan_needed": bank.loan_stats["denied_no_loan_needed"],
            "denied_affordability": bank.loan_stats["denied_affordability"],
            "denied_recursos_fgts": bank.loan_stats["denied_recursos_fgts"],
            "denied_recursos_sbpe": bank.loan_stats["denied_recursos_sbpe"],
            "denied_funding_keyerror": bank.loan_stats["denied_funding_keyerror"],
            "denied_liquidity_reserve": bank.loan_stats["denied_liquidity_reserve"],
            "denied_bank_limit": bank.loan_stats["denied_bank_limit"],
        }

        # Firm demography, by id so that any removal counts as an exit
        firm_ids = set(sim.firms)
        prev_ids = getattr(self, '_prev_firm_ids', None)
        stats_row["firms_count"] = len(firm_ids)
        stats_row["firms_entered"] = len(firm_ids - prev_ids) if prev_ids is not None else 0
        stats_row["firms_exited"] = len(prev_ids - firm_ids) if prev_ids is not None else 0
        goods = [f for f in sim.firms.values() if f.sector != 'Construction']
        unmet = sum(f.unmet_quantity for f in goods)
        demanded = unmet + sum(f.amount_sold for f in goods)
        stats_row["firms_unmet_share"] = unmet / demanded if demanded > 0 else 0.0
        for b in ('household', 'government', 'input', 'external'):
            recs = [f.demand_by_buyer[b] for f in goods if f.demand_by_buyer and b in f.demand_by_buyer]
            stats_row[f"unmet_{b}"] = sum(r[1] for r in recs)
            stats_row[f"demand_{b}"] = sum(r[0] + r[1] for r in recs)
        stats_row["household_no_stock"] = getattr(sim.regional_market, 'household_no_stock', 0.0)
        stats_row["unmet_household_coverable"] = getattr(sim.regional_market, 'household_refused_coverable', 0.0)
        stats_row["unmet_household_coverable_end"] = household_refused_coverable(goods)
        stats_row["household_unserved"] = getattr(sim.regional_market, 'household_unserved', 0.0)
        stats_row["household_imports"] = getattr(sim.regional_market, 'household_imports', 0.0)
        ext = sim.external
        stats_row["ext_imports"] = ext.last_month['imports']
        stats_row["ext_exports"] = ext.last_month['exports']
        stats_row["ext_recycled"] = 0.0
        stats_row["ext_net_position"] = ext.net_position
        stats_row["ext_public_funding"] = sim.funds.external_public_funding
        if getattr(sim, 'fare_subsidy', False):
            # FARE_SUBSIDY 'gap': the month's subsidy paid and the part the budgets could not pay (from outside)
            with open(self.fare_subsidy_path, 'a') as fp:
                fp.write('%s;%.6f;%.6f\n' % (sim.clock.days, sim.funds.fare_subsidy_month,
                                             sim.funds.fare_subsidy_external_month))
        stock = money_stock(sim)
        stats_row["money_total"] = sum(stock.values())
        for k, v in stock.items():
            stats_row[f"money_{k}"] = v
        stats_row["money_deposits"] = bank.total_deposits()
        for c in LEDGER_CHANNELS:
            stats_row[f"money_{c}"] = sim.ledger[c]
        stats_row["money_unexplained"] = stats_row["money_total"] - sim.money_initial - sum(sim.ledger.values())
        stats_row["firms_profit_share_paid"] = sim.profit_share_paid
        stats_row["firms_investment"] = sim.regional_market.monthly_investment
        owners = [a for f in sim.firms.values() if f.own_account for a in f.employees.values()]
        stats_row["own_account_workers"] = len(owners)
        stats_row["own_account_earnings"] = sum((a.last_wage or 0.0) + (a.last_profit_share or 0.0) for a in owners)
        stats_row["families_total_wages"] = sum(f.total_wage() for f in sim.families.values())
        stats_row["wage_census_factor"] = census_factor
        stats_row["taxes_products"] = sim.funds.product_taxes_month
        stats_row["families_rent_received"] = sim.rent_received
        beneficiaries = [f for f in sim.families.values() if getattr(f, 'programme', None)]
        stats_row["families_count"] = len(sim.families)
        stats_row["beneficiary_families"] = len(beneficiaries)
        stats_row["beneficiary_permanent_income"] = sum(f.permanent_income for f in beneficiaries)
        stats_row["beneficiary_total_income"] = sum(
            f.total_wage() + sum(m.last_profit_share + m.last_transfer for m in f.members.values())
            for f in beneficiaries)
        sales = sim.house_sales
        new = [s for s in sales if s[2]]
        stats_row["house_sales"] = len(sales)
        stats_row["house_sales_paid"] = sum(s[0] for s in sales)
        stats_row["house_sales_list"] = sum(s[1] for s in sales)
        stats_row["house_sales_new"] = len(new)
        stats_row["house_sales_new_paid"] = sum(s[0] for s in new)
        if 'sales' in conf.RUN['SAVE_DATA'] and sales:
            # One row per sale this month: region, price paid, listed price, new house
            with open(self.sales_path, 'a') as fp:
                for paid, listed, is_new, region_id in sales:
                    fp.write('%s;%s;%.6f;%.6f;%d\n' % (sim.clock.days, region_id, paid, listed, is_new))
        sim.house_sales = []
        if sim.job_moves:
            # ON_THE_JOB_SEARCH: one row per education level, employees, employed job seekers, job-to-job moves
            with open(self.job_moves_path, 'a') as fp:
                for row in sim.job_moves:
                    fp.write('%s;%d;%d;%d;%d\n' % ((sim.clock.days,) + row))
            sim.job_moves = []
        if sim.hiring_screen:
            # POSTING_EDUCATION_SCREEN: one row per education level, unemployed active agents, postings with that
            # minimum, hires at, above and below it
            with open(self.hiring_screen_path, 'a') as fp:
                for row in sim.hiring_screen:
                    fp.write('%s;%d;%d;%d;%d;%d;%d\n' % ((sim.clock.days,) + row))
            sim.hiring_screen = []
        from agents.firm import UNPLANNED_SECTORS
        planned =[f for f in sim.firms.values() if f.sector not in UNPLANNED_SECTORS]
        capacity = sum(f.last_capacity for f in planned)
        stats_row["firms_utilisation"] = sum(f.last_produced for f in planned) / capacity if capacity else 0.0
        stats_row["price_tradable"], stats_row["price_nontradable"] = sim.stats.group_prices(
            sim.firms, set(sim.PARAMS.get('TRADABLE_SECTORS', ('Agriculture', 'Mining', 'Manufacturing'))))
        self._prev_firm_ids = firm_ids

        for i, v in enumerate(families_results["rent_burden_decis"], start=1):
            stats_row[f"rent_burden_decis_{i}"] = v

        columns = OUTPUT_DATA_SPEC["stats"]["columns"]
        row = ";".join(str(stats_row[c]) for c in columns) + "\n"

        with open(self.stats_path, "a") as f:
            f.write(row)

        logger = (logging.getLogger('bank'))
        #logger.info(dict(sim.central.loan_stats))

    def save_regional_report(self, sim):
        reports = []
        agents_by_mun = defaultdict(list)
        families_by_mun = defaultdict(list)
        for agent in sim.agents.values():
            mun_id = agent.region_id[:7]
            agents_by_mun[mun_id].append(agent)

        for family in sim.families.values():
            families_by_mun[family.region_id[:7]].append(family)

        # Pre-compute firm revenue per municipality in O(n_firms) — avoids O(n_firms × n_muns) loop
        mun_firm_revenue = defaultdict(float)
        for firm in sim.firms.values():
            mun_firm_revenue[firm.region_id[:7]] += firm.revenue

        # aggregate regions into municipalities,
        # in case they are APs
        municipalities = defaultdict(list)
        for region in sim.regions.values():
            mun_id = region.id[:7]
            municipalities[mun_id].append(region)

        for mun_id, regions in municipalities.items():
            mun_pop = sum(r.pop for r in regions)
            mun_gdp = sum(r.gdp for r in regions)
            mun_agents = agents_by_mun[mun_id]
            mun_families = families_by_mun[mun_id]
            GDP_mun_capita = mun_firm_revenue[mun_id] / mun_pop if mun_pop > 0 else 0
            commuting = sim.stats.update_commuting(mun_families)
            mun_gini = sim.stats.calculate_regional_gini(mun_families)
            mun_house_values = sim.stats.calculate_avg_regional_house_price(mun_families)
            mun_unemployment = sim.stats.update_unemployment(mun_agents)
            region.total_commute = commuting

            families_regional_metrics = sim.stats.calculate_families_metrics(mun_families)
            mun_beneficiaries = [f for f in mun_families if getattr(f, 'programme', None)]

            mun_cumulative_treasure = 0
            licenses = 0
            for r in regions:
                mun_cumulative_treasure += sum(r.cumulative_treasure.values())
                licenses += r.licenses

            mun_applied_treasure = defaultdict(int)
            for k in ['equally', 'locally', 'fpm']:
                mun_applied_treasure[k] = sum(r.applied_treasure[k] for r in regions)

            # average QLI of regions
            mun_qli = sum(r.index for r in regions) / len(regions)
            # Both QLI drivers are municipal quantities, so every region in the
            # municipality carries the same value; read the first one.
            qli_gdp_pc = regions[0].qli_gdp_pc
            qli_spend_pc = regions[0].qli_spend_pc

            # The two OGU pots (and hence both diag dicts) are keyed on the 6-digit
            # IBGE prefix; mun_id here carries all 7 digits.
            mcmv = sim.funds.mcmv_diag.get(mun_id[:6]) if hasattr(sim.funds, 'mcmv_diag') else None
            if mcmv is None:
                mcmv = sim.funds.blank_mcmv_diag()
            melhorias = sim.funds.melhorias_diag.get(mun_id[:6]) if hasattr(sim.funds, 'melhorias_diag') else None
            if melhorias is None:
                melhorias = sim.funds.blank_melhorias_diag()

            reports.append(
                '%s;%s;%.3f;%d;%.3f;%.4f;%.3f;%.4f;%.5f;%.6f;%.6f;%.3f;%.6f;%.6f;%.6f;%.6f;%s;%.6f;%.6f;%.6f'
                ';%d;%d;%d;%.2f;%.2f;%.2f;%d;%d;%d;%d;%d;%d'
                ';%d;%d;%.2f;%.2f;%.2f;%d;%d;%d;%d;%d'
                ';%d;%.2f;%d;%.2f'
                % (sim.clock.days, mun_id, commuting, mun_pop, mun_gdp, mun_gini, mun_house_values,
                   mun_unemployment, mun_qli, qli_gdp_pc, qli_spend_pc,
                   GDP_mun_capita, mun_cumulative_treasure,
                   mun_applied_treasure['equally'],
                   mun_applied_treasure['locally'],
                   mun_applied_treasure['fpm'],
                   licenses,
                   families_regional_metrics['affordability_ratio'],
                   families_regional_metrics['median_permanent_income'],
                   families_regional_metrics['median_affordability'],
                   mcmv['eligible'],
                   mcmv['units_available'],
                   mcmv['units_bought'],
                   mcmv['money_topup'],
                   mcmv['money_start'],
                   mcmv['money_residual'],
                   mcmv['stop_no_eligible'],
                   mcmv['stop_no_units'],
                   mcmv['stop_families_exhausted'],
                   mcmv['stop_budget'],
                   mcmv['stop_indivisible'],
                   mcmv['stop_units_exhausted'],
                   melhorias['eligible'],
                   melhorias['upgrades'],
                   melhorias['money_topup'],
                   melhorias['money_start'],
                   melhorias['money_residual'],
                   melhorias['stop_no_eligible'],
                   melhorias['stop_no_builder'],
                   melhorias['stop_no_capacity'],
                   melhorias['stop_budget'],
                   melhorias['stop_families_exhausted'],
                   len(mun_families),
                   sum(f.permanent_income for f in mun_families),
                   len(mun_beneficiaries),
                   sum(f.permanent_income for f in mun_beneficiaries),
                   ))

        with open(self.regional_path, 'a') as f:
            f.write('\n' + '\n'.join(reports))

    def save_neighbourhood_data(self, sim):
        neighbourhood_families = defaultdict(list)
        neighbourhood_gini = dict()
        neighbourhood_commute = dict()
        for family in sim.families.values():
            neighbourhood_families[family.region_id].append(family)
        for r in neighbourhood_families.keys():
            families = neighbourhood_families[r]
            neighbourhood_gini[r] = sim.stats.calculate_regional_gini(families)
            commute_value = sim.stats.update_commuting(families)
            self.sim.regions[r].total_commute = commute_value
            neighbourhood_commute[r] = commute_value
        with open(self.neighbourhood_path, 'a') as fp:
            for region in sim.regions.values():
                fp.write('%s; %s; %s; %d; %.3f; %.3f; %.3f; %.3f; %.5f \n' %
                         (sim.clock.days, region.id[:7], region.id, region.pop, region.gdp,
                          region.gdp / region.pop if region.pop else 0.0,
                          neighbourhood_commute.get(region.id, 0),
                          neighbourhood_gini.get(region.id, 0),
                          region.index))

    def save_sales_data(self, sim):
        """Sales are written every month with the stats (save_stats_report)"""

    def save_data(self, sim):
        # firms data is necessary for plots,
        # so always save
        # self.save_banks_data(sim)

        for each in conf.RUN['SAVE_DATA']:
            # Skip b/c they are saved anyway above
            if each == 'banks':
                continue
            save_fn = getattr(self, 'save_{}_data'.format(each))
            save_fn(sim)

    def save_firms_data(self, sim):
        day = sim.clock.days
        firms_data = {
            'month': [], 'firm_id': [], 'region_id': [], 'mun_id': [],
            'long': [], 'lat': [], 'total_balance': [], 'number_employees': [],
            'stocks': [], 'amount_produced': [], 'price': [], 'amount_sold': [],
            'revenue': [], 'profit': [], 'wages_paid': [], 'input_cost': [],
            'emissions': [], 'eco_eff': [], 'innov_investment': [], 'sector': [],
            'increase_production': [], 'unmet_quantity': []
        }
        construction_data = {
            'month': [], 'firm_id': [], 'region_id': [], 'mun_id': [],
            'long': [], 'lat': [], 'total_balance': [], 'number_employees': [],
            'stocks': [], 'amount_produced': [], 'price': [], 'amount_sold': [],
            'revenue': [], 'profit': [], 'wages_paid': []
        }
        for firm in sim.firms.values():
            firms_data['month'].append(day)
            firms_data['firm_id'].append(firm.id)
            firms_data['region_id'].append(firm.region_id)
            firms_data['mun_id'].append(firm.region_id[:7])
            firms_data['long'].append(firm.address.x)
            firms_data['lat'].append(firm.address.y)
            firms_data['total_balance'].append(float(firm.total_balance))
            firms_data['number_employees'].append(firm.num_employees)
            firms_data['stocks'].append(float(firm.total_quantity))
            firms_data['amount_produced'].append(firm.amount_produced)
            firms_data['price'].append(float(firm.prices))
            firms_data['amount_sold'].append(firm.amount_sold)
            firms_data['revenue'].append(float(firm.revenue))
            firms_data['profit'].append(float(firm.profit))
            firms_data['wages_paid'].append(float(firm.wages_paid))
            firms_data['input_cost'].append(float(firm.input_cost))
            firms_data['emissions'].append(float(firm.last_emissions))
            firms_data['eco_eff'].append(float(firm.env_efficiency))
            firms_data['innov_investment'].append(float(firm.inno_inv))
            firms_data['sector'].append(firm.sector)
            firms_data['increase_production'].append(firm.increase_production)
            firms_data['unmet_quantity'].append(float(firm.unmet_quantity))
            if firm.sector == 'Construction' and not firm.pool:
                construction_data['month'].append(day)
                construction_data['firm_id'].append(firm.id)
                construction_data['region_id'].append(firm.region_id)
                construction_data['mun_id'].append(firm.region_id[:7])
                construction_data['long'].append(firm.address.x)
                construction_data['lat'].append(firm.address.y)
                construction_data['total_balance'].append(float(firm.total_balance))
                construction_data['number_employees'].append(firm.num_employees)
                construction_data['stocks'].append(float(firm.total_quantity))
                construction_data['amount_produced'].append(len(firm.houses_built))
                construction_data['price'].append(float(firm.mean_house_price()))
                construction_data['amount_sold'].append(firm.n_houses_sold)
                construction_data['revenue'].append(float(firm.revenue))
                construction_data['profit'].append(float(firm.profit))
                construction_data['wages_paid'].append(float(firm.wages_paid))

        self._write_parquet('firms', self.firms_path, firms_data)
        if construction_data['month']:
            self._write_parquet('construction', self.construction_path, construction_data)

    def save_agents_data(self, sim):
        day = sim.clock.days
        data = {
            'month': [], 'region_id': [], 'gender': [], 'x': [], 'y': [],
            'id': [], 'age': [], 'qualification': [], 'firm_id': [],
            'family_id': [], 'money': [], 'distance': [], 'has_car': [], 'last_wage': []
        }
        for agent in sim.agents.values():
            data['month'].append(day)
            data['region_id'].append(agent.region_id)
            data['gender'].append(agent.gender)
            data['x'].append(agent.address.x)
            data['y'].append(agent.address.y)
            # Newborns carry integer ids, everyone else a string id
            data['id'].append(str(agent.id))
            data['age'].append(agent.age)
            data['qualification'].append(agent.qualification)
            data['firm_id'].append(agent.firm_id)
            data['family_id'].append(agent.family.id)
            data['money'].append(agent.money)
            data['distance'].append(agent.distance)
            data['has_car'].append(bool(agent.has_car))
            # The last wage received, kept after a separation
            data['last_wage'].append(float(agent.last_wage or 0.0))
        self._write_parquet('agents', self.agents_path, data)

    def save_grave_data(self, sim):
        if sim.grave:
            day = sim.clock.days
            data = {
                'month': [], 'region_id': [], 'gender': [], 'x': [], 'y': [],
                'id': [], 'age': [], 'qualification': [], 'firm_id': [],
                'family_id': [], 'money': [], 'utility': [], 'distance': []
            }
            for agent in sim.grave:
                data['month'].append(day)
                data['region_id'].append(agent.region_id)
                data['gender'].append(agent.gender)
                data['x'].append(agent.address.x if agent.address else None)
                data['y'].append(agent.address.y if agent.address else None)
                data['id'].append(agent.id)
                data['age'].append(agent.age)
                data['qualification'].append(agent.qualification)
                data['firm_id'].append(agent.firm_id)
                data['family_id'].append(agent.family.id if agent.family else None)
                data['money'].append(agent.money)
                data['utility'].append(agent.utility)
                data['distance'].append(agent.distance)
            self._write_parquet('grave', self.grave_path, data)
        sim.grave.clear()

    def save_house_data(self, sim):
        day = sim.clock.days
        data = {
            'month': [], 'id': [], 'x': [], 'y': [], 'size': [], 'price': [],
            'rent': [], 'quality': [], 'qli': [], 'on_market': [],
            'family_id': [], 'region_id': [], 'mun_id': []
        }
        for house in sim.houses.values():
            data['month'].append(day)
            data['id'].append(house.id)
            data['x'].append(house.address.x)
            data['y'].append(house.address.y)
            data['size'].append(house.size)
            data['price'].append(house.price)
            data['rent'].append(house.rent_data[0] if house.rent_data else None)
            data['quality'].append(house.quality)
            data['qli'].append(sim.regions[house.region_id].index)
            data['on_market'].append(house.on_market)
            data['family_id'].append(house.family_id)
            data['region_id'].append(house.region_id)
            data['mun_id'].append(house.region_id[:7])
        self._write_parquet('houses', self.houses_path, data)

    def save_family_data(self, sim):
        day = sim.clock.days
        data = {
            'month': [], 'id': [], 'mun_id': [], 'house_price': [],
            'house_rent': [], 'total_wage': [], 'savings': [], 'num_members': [], 'permanent_income': [],
            'programme': []
        }
        for family in sim.families.values():
            data['month'].append(day)
            data['id'].append(family.id)
            data['mun_id'].append(family.region_id[:7])
            data['house_price'].append(family.house.price if family.house else None)
            data['house_rent'].append(family.house.rent_data[0] if family.house and family.house.rent_data else None)
            data['total_wage'].append(family.total_wage())
            data['savings'].append(family.savings)
            data['num_members'].append(family.num_members)
            data['permanent_income'].append(family.permanent_income)
            data['programme'].append(getattr(family, 'programme', None) or '')
        self._write_parquet('families', self.families_path, data)

    def prepare_dataframe(self, sim):
        """Converts nested dictionary (class range → month → count) into a DataFrame."""
        data = []
        for class_range, months in sim.stats.head_rate.items():
            for month, count in months.items():
                data.append({"month": month, "class_range": class_range, "count": count})
        df = pd.DataFrame(data)

        # Ensure month sorting
        df["month"] = pd.to_datetime(df["month"], errors='coerce').dt.month
        df = df.sort_values("month")
        return df

    def save_head_data(self, sim):
        data = self.prepare_dataframe(sim)
        data.to_csv(self.head_path, index=False)

    def save_banks_data(self, sim):
        bank = sim.central
        active = bank.active_loans()
        n_active = len(active)
        mean_age = sum(l.age for l in active) / n_active if n_active else 0
        p_delinquent = len(bank.delinquent_loans()) / n_active if n_active else 0
        mn, mx, avg = bank.loan_stats_summary()
        data = {
            'month': [sim.clock.days],
            'balance': [bank.balance],
            'active_loans': [n_active],
            'mortgage_rate': [bank.mortgage_rate],
            'p_delinquent_loans': [p_delinquent],
            'mean_loan_age': [mean_age],
            'min_loan': [mn],
            'max_loan': [mx],
            'mean_loan': [avg],
        }
        self._write_parquet('banks', self.banks_path, data)

    def save_transit_data(self, sim, fname):
        region_ids = conf.RUN['LIMIT_SAVED_TRANSIT_REGIONS']
        firms = {}
        for firm in sim.firms.values():
            if region_ids is None or any(firm.region_id.startswith(r_id) for r_id in region_ids):
                firms[firm.id] = (firm.address.x, firm.address.y)

        houses = {}
        for house in sim.houses.values():
            if region_ids is None or any(house.region_id.startswith(r_id) for r_id in region_ids):
                houses[house.id] = (house.address.x, house.address.y)

        agents = {}
        for agent in sim.agents.values():
            if region_ids is None or any(agent.region_id.startswith(r_id) for r_id in region_ids):
                agents[agent.id] = (agent.address.x, agent.address.y, agent.family.house.id, agent.firm_id,
                                    agent.last_wage)

        path = os.path.join(self.transit_path, '{}.json'.format(fname))
        with open(path, 'w') as f:
            json.dump({
                'firms': firms,
                'houses': houses,
                'agents': agents
            }, f,
                indent=4,
                default=str)