import copy
import datetime
from collections import defaultdict, deque
from unicodedata import category

import math

import numpy as np
import pandas as pd
from dateutil import relativedelta

from .house import House
from .product import Product

# Sectors left at capacity output and their own staffing rules (Construction only under CONSTRUCTION_PLAN 'pipeline')
UNPLANNED_SECTORS = ('Construction', 'Government')


def plans_sales(firm):
    """Whether the firm produces and staffs for its sales plan"""
    return firm.own_account or firm.sector not in UNPLANNED_SECTORS or (
            firm.sector == 'Construction' and ConstructionFirm.planned)


# Vale-transporte: the employee's part of the public transport fare is capped at this share of the basic wage, the
# employer pays the rest (Lei 7.418/1985, art. 4; Decreto 10.854/2021, art. 114)
VT_WAGE_SHARE = 0.06


def import_price(params):
    """Price of a unit bought from the rest of Brazil: P_imp = 1, since the national input coefficients and
    final-demand shares buy transport margins from Transport"""
    return 1.0


def import_parity(params):
    """Import-parity price ceiling per tradable sector: P_imp = 1 plus the product's national transport margin
    (input/transport_margins.csv)"""
    margins = pd.read_csv('input/transport_margins.csv', sep=';').set_index('sector')['margin']
    return {s: 1.0 + float(margins[s]) for s in params['TRADABLE_SECTORS']}

np.seterr(divide='ignore', invalid='ignore')
initial_input_sectors = {'Agriculture': 0,
                         'Mining': 0,
                         'Manufacturing': 0,
                         'Utilities': 0,
                         'Construction': 0,
                         'Trade': 0,
                         'Transport': 0,
                         'Business': 0,
                         'Financial': 0,
                         'RealEstate': 0,
                         'OtherServices': 0,
                         'Government': 0
                         }

emissions = pd.read_csv('input/emissions_sectors.csv', dtype={'mun_code': str})

class Firm:
    """
    Firms contain all elements connected with firms, their methods to handle production, adding, paying
    and firing employees, maintaining information about their current staff, and available products, as
    well as cash flow. Decisions are based on endogenous variables and products are available when
    searched for by consumers.
    """
    # TAX_RATES 'data': net taxes on products by selling sector, on domestic uses and on all uses
    # (input/product_tax_2010.csv); None: TAX_CONSUMPTION on every sale
    product_tax = None
    product_tax_sales = None
    # Consecutive staffed months with no wages paid (see FIRE_UNPAID_MONTHS). Class-level default so
    # firms restored from population pickles made before the counter existed start at 0.
    months_unpaid = 0
    # Workers lost to natural separation or death since the firm's last labour adjustment (REPLACE_SEPARATIONS).
    pending_replacements = 0
    # Growth vacancies from the last production decision: workers needed to meet sales plus the stock target.
    workers_needed = 1
    # Quantity refused this month for lack of stock (DEMAND_SIGNAL_UNMET); reset with amount_sold
    unmet_quantity = 0.0
    # Diagnostic: this month's sold and refused quantity by buyer type, {buyer: [sold, refused]}; reset with amount_sold
    demand_by_buyer = None
    # Own-account pools (world/own_account.py)
    own_account = False
    # FGTS_ACCOUNT: the run's FgtsAccounts (world/fgts.py), None when off
    fgts = None
    # The own-account workers of a sector (world/own_account.py OwnAccountPool)
    pool = False
    owner = None
    # Eco-efficiency investment this month (invest_eco_efficiency)
    inno_inv = 0.0
    # PUBLIC_TRANSIT_COST, the fare per commute unit, of which employers pay vale-transporte (set by Simulation)
    vale_transporte = None
    # TRANSPORT_MONEY 'fare': a transit commuter's monthly fare bill (set by Simulation); None otherwise
    fare_bill = None
    # The salary (before the worker's contributions) as a share of the gross wage (SALARY_SHARE; set by Simulation)
    salary_share = 1.0
    # LABOUR_FLOWS 'education': an employee's weight in the draw of who is laid off (set by Simulation); None: uniform
    layoff_weight = None
    # Share of capital advanced as revenue in a month without sales (FIRM_CAPITAL_MONTHS sets it to 1/months)
    cold_start_share = 0.001
    # Consecutive months insolvent / idle (FIRM_EXIT_MONTHS); set when the firm exits
    months_insolvent = 0
    # Wage bill as a share of value added, by sector (set by Simulation)
    wage_shares = None
    months_idle = 0
    # Last month's sold plus refused quantity (None before the firm's first production), the
    # workers above what this month's demand needs, and this month's output and labour capacity
    last_demand = None
    workers_excess = 0
    last_produced = 0.0
    last_capacity = 0.0
    # Output per unit of labour relative to the national mean
    sector_productivity = 1.0
    exit_date = None
    exit_reason = None

    def __init__(
            self,
            _id,
            address,
            total_balance,
            region_id,
            profit=1,
            amount_sold=0,
            product_index=0,
            amount_produced=0,
            total_quantity=0,
            wages_paid=0,
            present=datetime.date(2000, 1, 1),
            revenue=0,
            taxes_paid=0,
            input_cost=0,
            prices=None,
            sector=None,
            env_indicators=None,
            env_efficiency = 1
    ):
        if env_indicators is None:
            self.env_indicators = {'emissions': 0}
        self.env_efficiency = env_efficiency
        self.increase_production = False
        self.id = _id
        self.address = address
        self.total_balance = total_balance
        self.region_id = region_id
        self.profit = profit
        self.input_cost = input_cost
        # Pool of workers in a given firm
        self.employees = {}
        # Firms makes existing products from class Products.
        # Products produced are stored by product_id in the inventory
        self.inventory = {}
        self.input_inventory = copy.deepcopy(initial_input_sectors)
        # Amount monthly sold by the firm
        self.amount_sold = amount_sold
        self.product_index = product_index
        self.create_product()
        # Cumulative amount produced by the firm
        self.amount_produced = amount_produced
        self.wages_paid = wages_paid
        self.present = present
        # Monthly income received from sales
        self.revenue = revenue
        self.taxes_paid = taxes_paid
        self.emission_taxes_paid = 0
        self.prices = prices
        self.sector = sector
        self.no_emissions = False
        self.last_emissions = 0
        try:
            self.emissions_base = emissions[emissions.isic_12 == self.sector]['eco'].reset_index(drop=True)[0]
        except KeyError:
            self.no_emissions = True

    # Product procedures ##############################################################################################
    def create_product(self):
        """Check for and create new products.
        Products are only created if the firms' balance is positive."""
        if self.profit > 0:
            dummy_quantity = 0
            dummy_price = 1
            if self.product_index not in self.inventory:
                self.inventory[self.product_index] = Product(
                    self.product_index, dummy_quantity, dummy_price
                )
                self.product_index += 1
            self.prices = sum(p.price for p in self.inventory.values()) / len(self.inventory)


    # These getters assume just one Product per firm
    @property
    def total_quantity(self):
        return self.inventory[0].quantity

    @property
    def prices(self):
        return self.inventory[0].price

    @total_quantity.setter
    def total_quantity(self, value):
        self.inventory[0].quantity = value

    @prices.setter
    def prices(self, value):
        return self.inventory[0].price

    # ECOLOGICAL PROCEDURES ###########################################################################################
    def probability_success(self, eco_investment, eco_lambda):
        """ 
        Returns the probability of success given the amount invested per revenue (I/R)
        """
        return 1 - np.exp(np.clip(- eco_lambda * eco_investment, -700, 700))

    def create_externalities(self, regions, tax_emission, emissions_param, emissions_base='output'):
        """
        Based on empirical data, creates externalities according to money output produced by a given activity.
        Total emissions are multiplied by firm-level env efficiency.
        emissions_base 'output' applies the sector intensity to revenue, 'value_added' to revenue less input cost.
        """
        # Environmental indicators (emissions, water, energy, waste) by municipality and sector
        if not self.no_emissions:
            base = self.revenue if emissions_base == 'output' else self.revenue - self.input_cost
            emissions_this_month = self.env_efficiency * self.emissions_base * base / emissions_param
            self.last_emissions = emissions_this_month
            self.env_indicators['emissions'] += emissions_this_month
            emission_tax = emissions_this_month * tax_emission
            if emission_tax > 0:
                self.emission_taxes_paid = emission_tax
                self.total_balance -= emission_tax
                regions[self.region_id].collect_taxes(emission_tax, "emissions")
            else:
                self.emission_taxes_paid = 0

    def invest_eco_efficiency(self, regional_market, regions, seed_np):
        """
        Reduce overall emissions per wage employed.
        """
        # Decide how much to invest based on expected cost and benefit analysis
        eco_investment, paid_subsidies = self.decision_on_eco_efficiency(regional_market, regions)

        # Check if firm has enough balance
        eco_investment = max(0, min(self.total_balance, eco_investment))
        self.total_balance -= eco_investment
        regional_market.sim.ledger['eco_investment'] -= eco_investment

        # Stochastic process to actually reduce firm-level parameter
        params = regional_market.sim.PARAMS
        # Probability uses I/R (investment as fraction of revenue) as designed by the FOC
        investment_share = eco_investment / max(self.revenue, 1e-6)
        p_success = self.probability_success(investment_share, params['ECO_INVESTMENT_LAMBDA'])
        if p_success > seed_np.rand():
            self.env_efficiency *= params['ENVIRONMENTAL_EFFICIENCY_STEP']
        regions[self.region_id].collect_taxes(-paid_subsidies, "emissions")
        self.total_balance += paid_subsidies
        self.inno_inv = eco_investment

    def decision_on_eco_efficiency(self,regional_market,regions):
        """ 
        Choose how much to invest based on expected emission cost (taxes, reputational costs and intrinsic cost)
        Also accounts for possible environmental policies
        """
        params = regional_market.sim.PARAMS
        today = regional_market.sim.clock.days
        ## Calculate expected emission cost with adaptative expectations
        # Tax cost
        tax_cost = self.emission_taxes_paid
        input_cost = self.input_cost

        # TODO: Implement other emission costs
        reputation_cost, intrinsic_cost = 0,0
        total_cost = tax_cost+reputation_cost+intrinsic_cost+input_cost

        # The next step assumes linearity in costs
        # TODO: Define wether costs are linear or not: we can make any function over total_emission and have
        # expected_cost_reduction = cost(last_emissions)-cost((1-delta)*last_emissions)
        expected_cost_reduction = (1-params['ENVIRONMENTAL_EFFICIENCY_STEP']) * total_cost
        # Skip if within grace period
        is_policy_active = today > params['STARTING_DAY'] + datetime.timedelta(params['ECO_POLICY_DAYS'])
        eco_lambda = params['ECO_INVESTMENT_LAMBDA']
        subsidies = params['ECO_INVESTMENT_SUBSIDIES'][self.sector] if is_policy_active else 0
        if is_policy_active and subsidies and tax_cost >= 0:
            # The emissions fund is filled only by the emission tax. When a tax
            # is levied, gate the subsidy on a positive fund balance; in tax-free
            # (subsidy-only) scenarios pay it regardless, letting the fund go
            # negative so its balance measures the subsidy's fiscal cost.
            if params['TAX_EMISSION'] and regions[self.region_id].treasure['emissions'] <= 0:
                subsidies = 0


        # Profit maximization FOC yields optimal absolute investment I = R·ln(λ·ECR/((1−s)·R))/λ
        if self.revenue > 0:
            eco_investment = (np.log(
                                eco_lambda * expected_cost_reduction / ((1 - subsidies) * self.revenue)) *
                              (self.revenue / eco_lambda))
        else:
            eco_investment = 0

        if eco_investment < 0:
            eco_investment = 0
        paid_subsidies = subsidies * eco_investment
        return eco_investment, paid_subsidies

    # PRODUCTION DEPARTMENT ###########################################################################################
    def choose_firm_per_sector(self, regional_market, firms, seed, market_size,
                               prebuilt_sector_map=None):
        """
        Choose local firms to buy inputs from, optimizing firm selection per sector.
        Accepts an optional prebuilt_sector_map (sector→list of firms) built once per month
        at the simulation level to avoid rebuilding it for every firm call.
        """
        chosen_firms = {}

        if prebuilt_sector_map is None:
            # Fallback: build the map here (slow path)
            sector_map = {}
            for firm in firms.values():
                if firm.id != self.id:
                    sector_map.setdefault(firm.sector, []).append(firm)
        else:
            sector_map = prebuilt_sector_map

        for sector in regional_market._sector_order:
            # Filter by positive inventory and exclude self; direct inventory[0].quantity
            # access avoids the property dispatch overhead on this hot path
            available_firms = [f for f in sector_map.get(sector, [])
                                if f.id != self.id and f.inventory[0].quantity > 0]

            if not available_firms:
                chosen_firms[sector] = None
                continue

            sampled_firms = seed.sample(available_firms, min(len(available_firms), int(market_size)))
            sampled_firms.sort(key=lambda f: f.inventory[0].price)
            chosen_firms[sector] = sampled_firms[:int(market_size)]

        return chosen_firms

    def buy_inputs(self, desired_quantity, regional_market, firms, seed,
                   technical_matrix, external_technical_matrix,
                   prebuilt_sector_map=None):

        self.input_cost = 0
        if self.total_balance <= 0:
            return

        params = regional_market.sim.PARAMS
        freight_cost = import_price(params)
        sectors = regional_market._sector_order

        # Use pre-computed numpy column arrays (avoids pandas.loc on every call)
        local_tc = regional_market._tech_np[self.sector]       # shape (12,)
        external_tc = regional_market._ext_local_np[self.sector]
        total_tc = local_tc + external_tc
        input_ratio = np.where(total_tc > 0, local_tc / total_tc, 0.0)

        # Build inventory and quantity arrays without creating pd.Series
        inv_arr = np.array([self.input_inventory[s] for s in sectors])
        gross_needed = desired_quantity * total_tc
        regional_market.input_need += gross_needed
        net_needed_clipped = np.maximum(gross_needed - inv_arr, 0.0)
        local_needed = input_ratio * net_needed_clipped
        external_needed = net_needed_clipped - local_needed

        # Firm selection
        chosen_firms = self.choose_firm_per_sector(
            regional_market, firms, seed,
            params['INTERMEDIATE_SIZE_MARKET'],
            prebuilt_sector_map
        )

        # One price per sector for budgeting and purchase alike. A sector with no stocked local firm is bought at the
        # average price; it used to be skipped here but bought below, creating the money that paid for it
        prices = [chosen_firms[sector][0].inventory[0].price if chosen_firms[sector]
                  else regional_market.sim.avg_prices for sector in sectors]
        # IMPORT_PRICE 'exogenous': imports cost 1, the initial goods price held in real terms, plus freight, whatever
        # local prices do. 'local' (old model): the price of the local seller the firm would have bought from
        exogenous = params.get('IMPORT_PRICE', 'local') == 'exogenous'
        ext_prices = [1.0] * len(prices) if exogenous else prices

        # Compute total money needed
        money_local_inputs = 0.0
        money_external_inputs = 0.0

        for i, price in enumerate(prices):
            money_local_inputs += local_needed[i] * price
            money_external_inputs += external_needed[i] * ext_prices[i] * freight_cost

        total_money_needed = money_local_inputs + money_external_inputs

        if total_money_needed > 0:
            reduction_factor = min(self.total_balance, total_money_needed) / total_money_needed
        else:
            reduction_factor = 1.0

        self.total_balance -= reduction_factor * total_money_needed

        # Purchase loop
        for i, sector in enumerate(sectors):
            firms_sector = chosen_firms[sector]
            price = prices[i]
            ext_price = ext_prices[i]

            money_local = reduction_factor * local_needed[i] * price
            money_external = reduction_factor * external_needed[i] * ext_price * freight_cost

            if money_local == 0 and money_external == 0:
                continue

            # The sector's own-account part of the local purchase
            to_pool = 0.0
            pools = getattr(regional_market, 'pools', None)
            if pools is not None and money_local > 0:
                pool, share = pools.payable(sector)
                if pool is not None and share > 0 and pool is not self:
                    to_pool = pool.receive(money_local * share, regional_market.sim.regions,
                                           params['TAX_CONSUMPTION'], self.region_id, params['TAX_ON_ORIGIN'])
                    money_local -= to_pool

            # Local purchases
            if firms_sector:
                change = 0.0
                per_firm_money = money_local / len(firms_sector)
                for firm in firms_sector:
                    change += regional_market.intermediate_consumption(
                        per_firm_money, firm
                    )
            else:
                change = money_local

            # What local sellers refused is bought outside: the same quantity at the import price plus freight. The
            # difference is paid from (or, with a cheaper import, returned to) the balance
            if exogenous:
                import_cost = change / price * ext_price * freight_cost
                freight_extra = import_cost - change
            else:
                import_cost = freight_cost * change
                freight_extra = (freight_cost - 1.0) * change
            if self.total_balance > freight_extra:
                self.total_balance -= freight_extra
                money_external += import_cost
            else:
                # Not enough left for the freight: what local sellers did not sell, plus the rest of the balance,
                # buys externally (it used to be dropped, destroying the unsold local money)
                money_external += change + self.total_balance
                self.total_balance = 0.0

            # External purchase
            regional_market.sim.external.intermediate_consumption(
                money_external, ext_price * freight_cost
            )

            # Inventory + cost update
            self.input_inventory[sector] += (
                    (money_local - change + to_pool) / price +
                    money_external / (ext_price * freight_cost)
            )

            self.input_cost += money_local - change + money_external + to_pool

    def update_product_quantity(self, prod_exponent, prod_divisor, regional_market, firms, seed,
                               prebuilt_sector_map=None, plan=None):
        """
        Based on the MIP sector, buys inputs to produce a given money output of the activity, creates externalities
        and creates a price based on cost.
        plan: the stock target ratio r, for firms that plan on sales (plans_sales). Output tops the stock up to last month's demand times
        (1 + r), and to at least r x capacity, within capacity. None: output = capacity.
        """
        quantity = 0
        self.last_capacity = 0.0
        if self.employees and self.inventory:
            capacity = self.capacity(prod_exponent, prod_divisor)
            self.last_capacity = capacity
            desired_quantity = capacity
            if plan is not None and self.last_demand is not None:
                shelf = max(self.last_demand * (1 + plan), plan * capacity) + self.plan_reserve()
                desired_quantity = min(capacity, max(0.0, shelf - self.total_quantity))

            technical_matrix = regional_market.technical_matrix
            external_technical_matrix = regional_market.ext_local_matrix

            # Buy inputs fills up input_inventory
            # Env efficiency reduces the amount of inputs needed, so the firms buys less
            self.buy_inputs(self.env_efficiency * desired_quantity, regional_market, firms, seed,
                            technical_matrix, external_technical_matrix, prebuilt_sector_map)

            # Leontief production constraint using pre-computed numpy arrays
            sectors = regional_market._sector_order
            local_tc = regional_market._tech_np[self.sector]
            external_tc = regional_market._ext_local_np[self.sector]
            input_quantities_needed = self.env_efficiency * desired_quantity * (local_tc + external_tc)

            inv_arr = np.array([self.input_inventory[s] for s in sectors])
            productive_constraint = np.where(
                input_quantities_needed > 0,
                np.clip(inv_arr / input_quantities_needed, 0.0, 1.0),
                1.0  # no input needed for this sector → no constraint
            )
            productive_constraint_numeric = max(float(productive_constraint.min()), 0.0)

            input_used = productive_constraint_numeric * input_quantities_needed
            for i, sector in enumerate(sectors):
                self.input_inventory[sector] -= input_used[i]

            quantity = productive_constraint_numeric * desired_quantity
            self.total_quantity += quantity
            self.amount_produced += quantity
        self.last_produced = quantity
        return quantity

    # Commercial department
    def decision_on_prices_production(
            self,
            sticky_prices,
            markup,
            seed_np,
            avg_prices,
            prod_exponent=None,
            prod_magnitude_divisor=None,
            const_cash_flow=None,
            price_ruggedness=1,
            inventory_target_ratio=0.0,
            price_markup_cap=0.25,
            demand_signal_unmet=False,
            price_demand_response=0.0,
            price_ceiling=None,
            plan=None,
            price_refusal_cap=False,
    ):
        """ Update prices based on inventory and average prices
            Save signal for the labor market
            plan: the stock target ratio r, for firms that plan on sales (plans_sales). workers_excess = workers whose
            output exceeds this month's sold plus refused quantity times (1 + r), and r x capacity.
            price_refusal_cap: the refused-demand rise stops at avg_prices x (1 + price_markup_cap) (and price_ceiling),
            and a price above that does not rise. """
        if plan is not None:
            capacity = self.capacity(prod_exponent, prod_magnitude_divisor)
            need = (max((self.goods_sold() + self.unmet_quantity) * (1 + plan), plan * capacity) +
                    max(0.0, self.plan_reserve() - self.total_quantity))
            self.workers_excess = 0
            if self.num_employees > 0 and capacity > need:
                self.workers_excess = int((capacity - need) / (capacity / self.num_employees))
        # Sticky prices (KLENOW, MALIN, 2010)
        if seed_np.rand() < sticky_prices:
            # DEMAND_SIGNAL_UNMET: demand is what was sold plus what was refused for lack of stock. Buyers do not try
            # another local firm after a refusal, so the refused quantity is not served elsewhere in the ACP
            demand = self.goods_sold() + self.unmet_quantity if demand_signal_unmet else self.goods_sold()
            # PRICE_DEMAND_RESPONSE: share of this month's demand refused for lack of stock. Construction's
            # amount_sold mixes house sales in money with quantities, so it keeps the old rule
            refused_share = 0.0
            if price_demand_response > 0 and self.unmet_quantity > 0 and self.sector != 'Construction':
                refused_share = self.unmet_quantity / (self.amount_sold + self.unmet_quantity)
            for p in self.inventory.values():
                delta_price = seed_np.randint(0, int(2 * markup * 100) + 1) / 100
                productive_capacity = self.capacity(prod_exponent, prod_magnitude_divisor)
                # Firms target a safety-stock buffer above bare productive capacity.
                target = demand * (1 + inventory_target_ratio) + self.plan_reserve()
                low_inventory = (self.total_quantity + productive_capacity) <= target
                if low_inventory:
                    self.increase_production = True
                    # Workers needed to close the gap at current output per worker (see LaborMarket.add_growth_posts)
                    if self.num_employees > 0 and productive_capacity > 0:
                        gap = target - self.total_quantity - productive_capacity
                        self.workers_needed = math.ceil(max(gap, 0) / (productive_capacity / self.num_employees))
                    else:
                        self.workers_needed = 1
                    # Rise freely up to avg_prices * (1 + cap); spatial monopoly premium bounded.
                    ceiling = avg_prices * (1 + price_markup_cap)
                    if price_ceiling is not None:
                        ceiling = min(ceiling, price_ceiling)
                    if p.price < ceiling:
                        p.price = min(p.price * (1 + delta_price), ceiling)
                else:
                    self.increase_production = False  # Lengnick
                    # Fall only if above average, damped by price_ruggedness; never in a month with refused demand
                    if p.price > avg_prices and not refused_share:
                        p.price *= 1 - delta_price * price_ruggedness
                # Refused demand raises the price by θ × refused share, beyond PRICE_MARKUP_CAP (which bounds only the
                # inventory rule): the rationing that labour-bound supply cannot provide
                if refused_share:
                    raised = p.price * (1 + price_demand_response * refused_share)
                    if price_refusal_cap:
                        cap = avg_prices * (1 + price_markup_cap)
                        if price_ceiling is not None:
                            cap = min(cap, price_ceiling)
                        raised = max(p.price, min(raised, cap))
                    p.price = raised
        self.prices = sum(p.price for p in self.inventory.values()) / len(
            self.inventory
        )

    def goods_sold(self):
        """This month's quantity sold, the demand the sales plan reads"""
        return self.amount_sold

    def plan_reserve(self):
        """Stock the sales plan keeps on top of its sales target"""
        return 0.0

    def reset_amount_sold(self):
        # Resetting amount sold to record monthly amounts
        self.last_demand = self.goods_sold() + self.unmet_quantity if self.amount_produced > 0 else None
        self.amount_sold = 0
        self.unmet_quantity = 0.0
        self.demand_by_buyer = None
        self.revenue = 0
        # buy_inputs() only zeroes this when called, which it isn't for firms with no employees.
        self.input_cost = 0

    def _record_demand(self, buyer, sold, refused):
        if self.demand_by_buyer is None:
            self.demand_by_buyer = {}
        rec = self.demand_by_buyer.setdefault(buyer, [0.0, 0.0])
        rec[0] += sold
        rec[1] += refused

    def consumption_tax(self, rate, external):
        """The tax on a sale: `rate`, or with TAX_RATES 'data' the seller's sector rate, a sale to the rest of Brazil
        included"""
        if Firm.product_tax is None:
            return rate
        return Firm.product_tax.get(self.sector, 0.0)

    def sale(self, amount, regions, tax_consumption, consumer_region_id, if_origin, external=False,
             buyer='household'):
        """Sell max amount of products for a given amount of money.
        Each firm always carries exactly one product (inventory key 0), so the original
        loop over inventory is replaced with a direct access.
        buyer ('household', 'government', 'input'; 'external' when external) only labels the diagnostic record.
        """
        if external:
            buyer = 'external'
        tax_consumption = self.consumption_tax(tax_consumption, external)
        if amount > 0:
            product = self.inventory[0]
            if product.quantity > 0:
                bought_quantity = amount / product.price
                actual_amount = amount
                if bought_quantity > product.quantity:
                    self.unmet_quantity += bought_quantity - product.quantity
                    self._record_demand(buyer, 0.0, bought_quantity - product.quantity)
                    bought_quantity = product.quantity
                    actual_amount = bought_quantity * product.price
                self._record_demand(buyer, bought_quantity, 0.0)

                product.quantity -= bought_quantity
                revenue = actual_amount * (1 - tax_consumption)
                self.total_balance += revenue
                self.revenue += revenue

                # TAX_RATES 'data': the tax on a sale to the rest of Brazil is collected where it is produced
                if if_origin or (external and Firm.product_tax is not None):
                    regions[self.region_id].collect_taxes(actual_amount * tax_consumption, "consumption")
                else:
                    if not external:
                        regions[consumer_region_id].collect_taxes(actual_amount * tax_consumption, "consumption")

                self.amount_sold += bought_quantity
                return amount - actual_amount  # change/refund to buyer
            self.unmet_quantity += amount / product.price
            self._record_demand(buyer, 0.0, amount / product.price)
        # No stock or zero amount: full refund
        return amount

    @property
    def num_products(self):
        return len(self.inventory)

    # Accountancy department ########################################################################################
    # Save values in time
    def calculate_profit(self):
        # Calculate profits considering last month wages paid and taxes on firm
        # (labor and consumption taxes are already deducted)
        self.profit = (self.revenue
                       - self.wages_paid
                       - self.taxes_paid
                       - self.input_cost
                       - self.emission_taxes_paid)

    def pay_taxes(self, regions, tax_firm):
        taxes = (self.revenue - self.wages_paid - self.input_cost) * tax_firm
        if taxes >= 0:
            # Revenue minus salaries paid in previous month may be negative.
            # In this case, no taxes are paid
            self.taxes_paid = taxes
            self.total_balance -= taxes
            regions[self.region_id].collect_taxes(self.taxes_paid, "firm")
        else:
            self.taxes_paid = 0

    # Employees' procedures #########
    def total_qualification(self, alpha):
        return sum(
            [employee.qualification ** alpha for employee in self.employees.values()]
        )

    def total_wage_weight(self, alpha):
        """Sum of the staff's weights in the wage split (Agent.wage_weight)"""
        return sum(employee.wage_weight(alpha) for employee in self.employees.values())

    def capacity(self, prod_exponent, prod_divisor):
        """Output the current staff can produce in a month"""
        return self.total_qualification(prod_exponent) / prod_divisor * self.sector_productivity

    def offer_wage(self, unemployment, relevance_unemployment):
        # The wage job seekers compare when the labour market ranks postings: the wage per worker, except for Government
        return self.wage_base(unemployment, relevance_unemployment)

    def wage_base(self, unemployment, relevance_unemployment):
        # The sector's labour share of value added (revenue - inputs), per employee
        # Cold-start fallback: in months with zero sales revenue (typically month 1),
        # advance a small fraction of capital as implicit revenue so workers receive
        # non-zero wages and bootstrap household permanent income.
        effective_revenue = self.revenue if self.revenue > 0 else self.total_balance * self.cold_start_share
        labor_share = Firm.wage_shares[self.sector]
        if self.num_employees > 0:
            return ((effective_revenue - self.input_cost) / self.num_employees) * labor_share
        else:
            return (effective_revenue - self.input_cost) * labor_share

    def make_payment(self, regions, unemployment, alpha, tax_labor, relevance_unemployment, tax_transport=False):
        """ Pay employees based on revenue, relative employee qualification, labor taxes, and alpha param
        """
        if self.employees:
            # Total salary, including labor taxes. Reinstating total salary paid by multiplying wage * num_employees
            total_salary_paid = (
                    self.wage_base(unemployment, relevance_unemployment)
                    * self.num_employees
            )
            if total_salary_paid > 0:
                total_weight = self.total_wage_weight(alpha)
                # FGTS_ACCOUNT: deposits on formal employees' pay, out of the labour tax
                deposits = 0.0
                for employee in self.employees.values():
                    # Making payment according to employees' wage weights.
                    # Deducing it from firms' balance
                    # Deduce LABOR TAXES from employees' salaries as a percentual of each salary
                    gross = total_salary_paid * employee.wage_weight(alpha) / total_weight
                    wage = gross * (1 - tax_labor)
                    if Firm.fgts is not None:
                        deposits += Firm.fgts.deposit(employee, gross)
                    if Firm.fare_bill is not None:
                        # TRANSPORT_MONEY 'fare': the firm pays the bill above VT_WAGE_SHARE of the salary into its
                        # region's transport treasure, and the employee owes the rest (Agent.grab_money)
                        if employee.has_car:
                            employee.fare_due = 0.0
                        else:
                            subsidy = max(0.0, Firm.fare_bill - VT_WAGE_SHARE * Firm.salary_share * gross)
                            employee.fare_due = Firm.fare_bill - subsidy
                            regions[self.region_id].collect_taxes(subsidy, 'transport')
                            self.total_balance -= subsidy
                    elif not employee.has_car:
                        # The employer's part of the fare the employee pays in Agent.pay_transport; not wage
                        units = employee.distance if employee.commute_cost_units is None \
                            else employee.commute_cost_units
                        subsidy = max(0.0, units * Firm.vale_transporte - VT_WAGE_SHARE * gross)
                        employee.money += subsidy
                        self.total_balance -= subsidy
                    if tax_transport:
                        if self.num_employees > 10:
                            transport_tax = wage * tax_transport
                            wage -= transport_tax
                            regions[self.region_id].collect_taxes(transport_tax, "transport")
                    employee.money += wage
                    employee.last_wage = wage
                    employee.wage_paid = wage

                # Transfer collected LABOR TAXES to region
                labor_tax = total_salary_paid * tax_labor - deposits
                regions[self.region_id].collect_taxes(labor_tax, "labor")
                self.total_balance -= total_salary_paid
                self.wages_paid = total_salary_paid
                self.months_unpaid = 0
            else:
                self.wages_paid = 0
                self.months_unpaid += 1
        else:
            # No staff, no wage bill: a stale value would keep entering calculate_profit and pay_taxes
            self.wages_paid = 0
            self.months_unpaid = 0


    # Human resources department #################
    def add_employee(self, employee):
        # Adds a new employee to firms' set
        # Employees are instances of Agents
        self.employees[employee.id] = employee
        employee.firm_id = self.id
        employee.last_sector = self.sector
        if Firm.fgts is not None:
            Firm.fgts.hire(self, employee)

    def obit(self, employee):
        del self.employees[employee.id]
        self.pending_replacements += 1

    def fire(self, seed):
        if self.employees:
            staff = list(self.employees.values())
            if Firm.layoff_weight is None:
                employee = seed.choice(staff)
            else:
                # LABOUR_FLOWS 'education': probability proportional to Firm.layoff_weight(employee)
                w = np.array([Firm.layoff_weight(e) for e in staff], dtype=float)
                if hasattr(seed, 'choices'):
                    employee = seed.choices(staff, weights=w)[0]
                else:
                    employee = staff[seed.choice(len(staff), p=w / w.sum())]
            self.employees[employee.id].firm_id = None
            self.employees[employee.id].set_commute(None)
            if Firm.fgts is not None:
                Firm.fgts.release(employee)
            del self.employees[employee.id]

    def is_worker(self, id_):
        # Returns true if agent is a member of this firm
        return id_ in self.employees

    @property
    def num_employees(self):
        return len(self.employees)

    def get_total_balance(self):
        return self.total_balance

    def capacity_value(self, prod_exponent, prod_divisor):
        """Value of a month's output of the current staff at the current price, the scale of its monthly cost"""
        if not self.employees or not self.inventory:
            return 0.0
        return self.capacity(prod_exponent, prod_divisor) * self.prices

    def __repr__(self):
        return "FirmID: %s, $ %d, Emp. %d, Quant. %d, Address: %s at %s" % (
            self.id,
            self.total_balance,
            self.num_employees,
            self.total_quantity,
            self.address,
            self.region_id,
        )


class AgricultureFirm(Firm):
    pass


class MiningFirm(Firm):
    pass


class ManufacturingFirm(Firm):
    pass


class UtilitiesFirm(Firm):
    pass


class ConstructionFirm(Firm):
    # Land bought, spread by month over CONSTRUCTION_ACC_CASH_FLOW months and recovered before wages (with
    # FIRM_CAPITAL_MONTHS > 0). Class-level default so builders unpickled from an older cache have it.
    land_schedule = None
    # CONSTRUCTION_PLAN 'sales' (set by Simulation). House sales and upgrades received this month (money, in
    # amount_sold), and the stock completed houses used this month and last month
    planned = False
    house_sales = 0.0
    house_materials = 0.0
    last_house_materials = 0.0
    # MCMV_COMMISSION: completed commissioned units not yet handed over, as (house, contract price)
    commissioned = None
    # CONSTRUCTION_OFFER 'trailing' (set by Simulation): months of pay the offer averages, 0 = this month's pay; the pay
    # per worker of the last offer_months months with staff
    offer_months = 0
    pay_history = None
    # CONSTRUCTION_PAY 'trailing' (set by Simulation): months of value added the wage bill averages, 0 = this month's;
    # the value added after land of the last pay_months months
    pay_months = 0
    value_added_history = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.houses_built = []
        self.houses_for_sale = []
        self.building = defaultdict(dict)
        self.cash_flow = defaultdict(float)
        self.monthly_planned_revenue = list()
        self.productivity = 0
        # Seed initial stock so the Leontief self-loop doesn't dead-lock at startup.
        # Without this, cities whose construction matrix is dominated by a local self-loop
        # (like Brasilia) never produce their first unit and never build any houses.
        self.total_quantity = 200
        # Set by plan_house: did this firm find a profitable place to build this month?
        # Used by labor_signals() for hire/fire decisions.
        self.last_plan_found_demand = False

    # Realistic median floor areas (m²) by quality tier, matching Brazilian housing:
    # quality 1 ≈ MCMV Faixa 1 (~45 m²), quality 4 ≈ upscale (~160 m²).
    # Lognormal (mu, sigma) pairs; sigma=0.4 gives realistic spread without extreme outliers.
    _SIZE_PARAMS = {
        1: (np.log(45),  0.4),
        2: (np.log(70),  0.4),
        3: (np.log(110), 0.4),
        4: (np.log(160), 0.4),
    }

    def plan_house(self, regions, params, sim, seed_np, vacancy):
        """Decide where to build with which attributes"""
        # Default: no demand signal found this month (read by labor_signals)
        self.last_plan_found_demand = False

        # Probability depends on size of market
        # Construction responds more strongly to vacancy
        build_sensitivity = params['BUILD_VACANCY_SENSITIVITY']
        # Exponential suppression: probability of skipping grows smoothly with vacancy,
        # asymptotically approaching 1 but never reaching it — construction becomes very rare
        # at high vacancy without ever being categorically forbidden.
        # At 8% vacancy (equilibrium) and sensitivity=6: ~38% skip. At 25%: ~78% skip.
        if seed_np.rand() < 1.0 - np.exp(-vacancy * build_sensitivity):
            return

        # Check whether production capacity does not exceed hired construction
        # for the next construction cash flow period
        monthly_productivity_capacity = self.total_qualification(params["PRODUCTIVITY_EXPONENT"])
        if monthly_productivity_capacity == 0:
            self.increase_production = True

        if not self.building and not self.houses_for_sale:
            # Start building plan
            self.increase_production = True

        elif len(self.houses_for_sale) > params['MAX_HOUSE_STOCK']:
            return

        # Candidate regions for licenses and check of funds to buy license
        regions = [
            r for r in regions
            if r.licenses > 0
            and self.total_balance > r.license_price
        ]
        if not regions:
            return

        # Draw quality first, then size conditional on quality.
        # Low quality → small footprint (cheap absolute price, accessible to FGTS families).
        # High quality → large footprint (high absolute price, upscale market).
        mix = House.build_mix
        if mix is None:
            b, c, d = 0.38, 0.3, 0.1
            building_quality = seed_np.choice([1, 2, 3, 4], p=[1 - (b + c + d), b, c, d])
            mu, sigma = self._SIZE_PARAMS[building_quality]
            building_size = seed_np.lognormal(mu, sigma)
        else:
            # HOUSE_CLASS_VALUES 'census': a class from 2 to 5 at its share of the 2010 stock, size in proportion to
            # Census rooms drawn for the class
            building_quality = int(seed_np.choice(mix['classes'], p=mix['p']))
            rooms, weights = mix['rooms'][building_quality]
            building_size = max(10.0, mix['m2_per_room'] * seed_np.choice(rooms, p=weights))

        # Productivity is drawn once per firm from [1 - MULTIPLIER*MARKUP, 1.0], over its mean in the building cost
        # (world/house_values.py). Lower productivity → higher building cost → fewer profitable projects.
        if not self.productivity:
            self.productivity = seed_np.randint(100 - int(params['CONSTRUCTION_FIRM_MARKUP_MULTIPLIER'] *
                                                params["MARKUP"] * 100), 101) / 100

        # Choose region where construction is most profitable.
        # Expected revenue uses quality-specific price per sqm (quality × region.index),
        # not the market median — cheap houses sell cheap, expensive houses sell dear.
        # Mirror House.update_price()'s vacancy factor here: at high vacancy, listed
        # prices get discounted (down to -35%), so a saturated market should look less
        # profitable to firms deciding whether to build, not just less likely to be
        # attempted (build_sensitivity above).
        def vacancy_factor_at(v):
            return max(min(1 + (params['VACANCY_PRICE_REFERENCE'] - v) * params['OFFER_SIZE_ON_PRICE'],
                           params['MAX_OFFER_PREMIUM']), params['MAX_OFFER_DISCOUNT'])
        vacancy_factor = vacancy_factor_at(vacancy)
        # BUILD_VACANCY_SCOPE 'region': each region at its own vacancy (Housing.update_for_sale)
        build_vacancy = getattr(sim, 'build_vacancy', None) \
            if params.get('BUILD_VACANCY_SCOPE', 'acp') == 'region' else None

        profitable_regions = []
        free_cash = self.free_cash() - params.get('FIRM_CAPITAL_MONTHS', 0) * self.capacity_value(
            params['PRODUCTIVITY_EXPONENT'], params['PRODUCTIVITY_MAGNITUDE_DIVISOR'])
        values = sim.house_values
        for r in regions:
            factor = vacancy_factor if build_vacancy is None else vacancy_factor_at(build_vacancy.get(r.id, vacancy))
            value_step = House.step(r.id, building_quality)
            expected_price = value_step * r.index * building_size * factor * House.scale(r.id)
            # Land at LOT_COST of the house's value (House.land_cost), building at its money cost
            land = House.land_cost(r.id, value_step * r.index * building_size, params["LOT_COST"], r.index)
            works = values.build_cost(r.id, building_size, building_quality, self.productivity)
            profit = expected_price - works - land

            # The firm must be able to pay for the land (LOT_COST share) from cash not owed as wages and above its
            # working-capital buffer (FIRM_CAPITAL_MONTHS), not just hold one license price
            if profit > 0 and free_cash >= land:
                profitable_regions.append(r)

        if not profitable_regions:
            return

        self.last_plan_found_demand = True

        # Building in any profitable region
        region = sim.seed.choice(profitable_regions)
        self.start_project(region, building_size, building_quality,
                           values.build_cost(region.id, building_size, building_quality, self.productivity), params)

    def start_project(self, region, size, quality, works, params, contract=None):
        """Registers a project of `size` and `quality` in `region` whose works cost `works` in money, buys its
        license and land. `contract`: the price a programme pays on completion, for a commissioned unit"""
        idx = max(self.building) + 1 if self.building else 0
        self.building[idx]["region"] = region.id
        self.building[idx]["size"] = size
        self.building[idx]["quality"] = quality
        # Product.quantity increases as construction moves forward and is deducted at once: the building's money
        # cost in construction output at its current price
        self.building[idx]["cost"] = works / self.prices
        if contract is not None:
            self.building[idx]["contract"] = contract

        # Provide temporary cashflow revenue numbers before sales start to trickle in.
        # Additional value per month. Expectations of monthly payments before first sell
        self.monthly_planned_revenue.append(
            self.building[idx]["cost"] * self.prices / params["CONSTRUCTION_ACC_CASH_FLOW"]
        )

        # Buy license
        region.licenses -= 1
        # Land at LOT_COST of the house's value (House.land_cost)
        cost_of_land = House.land_cost(region.id, House.step(region.id, quality) * region.index * size,
                                       params["LOT_COST"], region.index)
        self.total_balance -= cost_of_land
        region.collect_taxes(cost_of_land, "transaction")
        if params.get('FIRM_CAPITAL_MONTHS', 0) > 0:
            # Land is recovered from the next months' revenue before wages, as sales are paid out through
            # cash_flow, so the builder keeps enough back to buy the next plot. Planning runs after this month's
            # payment, so recovery starts next month.
            if self.land_schedule is None:
                self.land_schedule = defaultdict(float)
            months = int(params['CONSTRUCTION_ACC_CASH_FLOW'])
            date = self.present
            for _ in range(months):
                date += relativedelta.relativedelta(months=+1)
                self.land_schedule[date] += cost_of_land / months

    def take_contract(self, regions, params, sim, seed_np, ceiling, works_factor):
        """MCMV_COMMISSION: the firm signs a contract to build one quality-1 unit (class 2 under HOUSE_CLASS_VALUES
        'census') for `ceiling` in a licensed region, drawn at random among those where ceiling - works - land is
        positive and it can pay the land from free cash. The works cost is scaled by `works_factor` {2-digit state
        code: factor}. Returns whether it signed"""
        size = seed_np.lognormal(*self._SIZE_PARAMS[1])
        quality = 2 if House.build_mix is not None else 1
        if not self.productivity:
            self.productivity = seed_np.randint(100 - int(params['CONSTRUCTION_FIRM_MARKUP_MULTIPLIER'] *
                                                params["MARKUP"] * 100), 101) / 100
        free_cash = self.free_cash() - params.get('FIRM_CAPITAL_MONTHS', 0) * self.capacity_value(
            params['PRODUCTIVITY_EXPONENT'], params['PRODUCTIVITY_MAGNITUDE_DIVISOR'])
        profitable = []
        for r in regions:
            if r.licenses <= 0 or self.total_balance <= r.license_price:
                continue
            value = r.index * size if quality == 1 else House.step(r.id, quality) * r.index * size
            land = House.land_cost(r.id, value, params["LOT_COST"], r.index)
            works = sim.house_values.build_cost(r.id, size, quality, self.productivity) * works_factor[r.id[:2]]
            if ceiling - works - land > 0 and free_cash >= land:
                profitable.append((r, works))
        if not profitable:
            return False
        region, works = sim.seed.choice(profitable)
        self.start_project(region, size, quality, works, params, contract=ceiling)
        return True

    def labor_signals(self, params):
        """
        Construction-specific hire/fire signals, replacing the generic
        increase_production/profit pair (which reads off the goods market
        that Construction barely sells into).
        Returns (increase: bool, oversupplied: bool)
        """
        # A firm is capacity-short if it can't yet finish even its cheapest
        # pending house (the same threshold build_house uses to complete one).
        # Comparing against the sum of all pending costs instead would make
        # any firm with multiple queued projects perpetually "short", since
        # total_quantity only needs to clear one project's cost at a time.
        pending_costs = [b["cost"] for b in self.building.values()]
        capacity_short = bool(pending_costs) and min(pending_costs) > self.total_quantity
        oversupplied = len(self.houses_for_sale) > params['MAX_HOUSE_STOCK']
        increase = capacity_short or (self.last_plan_found_demand and not oversupplied)
        return increase, oversupplied

    def build_house(self, regions, generator):
        """Firm decides if house is finished"""
        if not self.building:
            return

        # Not finished
        min_cost_idx = [
            k for k in self.building if self.building[k]["cost"] < self.total_quantity
        ]
        if not min_cost_idx:
            return
        else:
            # Choose the house that entered earlier and for which there is enough material to instantaneously build.
            min_cost_idx = min(min_cost_idx)

        # Finished, expend inputs
        # Remember: if inventory of products is expanded for more than 1, this needs adapting
        building_info = self.building[min_cost_idx]
        paid = min(building_info["cost"], self.total_quantity)
        self.total_quantity -= paid
        self.house_materials += paid

        # Choose random place in region
        region = regions[building_info["region"]]
        probability_urban = generator.seed_np.choice(
            [True, False],
            p=[generator.prob_urban(region), (1 - generator.prob_urban(region))],
        )
        if probability_urban:
            address = generator.get_random_points_in_polygon(
                generator.urban[region.id[:7]]
            )[0]
        else:
            address = generator.get_random_points_in_polygon(region)[0]
        # Create the house
        house_id = generator.gen_id()
        size = building_info["size"]
        quality = building_info["quality"]
        price = (size * House.step(region.id, quality)) * region.index * House.scale(region.id)
        h = House(
            house_id,
            address,
            size,
            price,
            region.id,
            quality,
            owner_id=self.id,
            owner_type=House.Owner.FIRM,
        )

        # Archive the register of the completed house
        del self.building[min_cost_idx]

        # Register accomplishments within firms' house inventory
        self.houses_built.append(h)
        if "contract" in building_info:
            # Commissioned: held for the programme, off the market, until Funds hands it over
            if self.commissioned is None:
                self.commissioned = []
            self.commissioned.append((h, building_info["contract"]))
            return None
        self.houses_for_sale.append(h)

        return h

    # Selling house
    def update_balance(self, amount, acc_months=None, date=datetime.date(2000, 1, 1)):
        self.total_balance += amount
        self.amount_sold += amount
        self.house_sales += amount
        if acc_months is not None:
            acc_months = int(acc_months)
            for i in range(acc_months):
                self.cash_flow[date] += amount / acc_months
                date += relativedelta.relativedelta(months=+1)

    def wage_base(self, unemployment, relevance_unemployment):
        if self.pay_months and self.value_added_history:
            # CONSTRUCTION_PAY 'trailing': the sector's labour share of the mean value added after land over the last
            # pay_months months, at least zero, per employee
            mean = max(sum(self.value_added_history) / len(self.value_added_history), 0.0)
            return mean * Firm.wage_shares[self.sector] / max(self.num_employees, 1)
        # This month's land recovery is a cost before wages, like inputs; not booked as input_cost, so GDP is unchanged
        land = self.land_schedule.get(self.present, 0.0) if self.land_schedule else 0.0
        self.input_cost += land
        try:
            return super().wage_base(unemployment, relevance_unemployment)
        finally:
            self.input_cost -= land

    def goods_sold(self):
        """CONSTRUCTION_PLAN 'sales': goods sold plus the stock last month's completed houses used, without the money
        of house sales"""
        if not ConstructionFirm.planned:
            return self.amount_sold
        return self.amount_sold - self.house_sales + self.last_house_materials

    def plan_reserve(self):
        """CONSTRUCTION_PLAN 'sales': the cost of the cheapest pending house, the next one build_house can complete"""
        if not ConstructionFirm.planned or not self.building:
            return 0.0
        return min(b["cost"] for b in self.building.values())

    def reset_amount_sold(self):
        self.last_house_materials = self.house_materials
        self.house_materials = 0.0
        super().reset_amount_sold()
        self.house_sales = 0.0

    def free_cash(self):
        """Balance not yet owed as wages: sale proceeds are banked at once but paid out through cash_flow over
        CONSTRUCTION_ACC_CASH_FLOW months, so the months still to come are already committed"""
        return self.total_balance - sum(v for d, v in self.cash_flow.items() if d >= self.present)

    def make_payment(self, *args, **kwargs):
        # House sales reach revenue through cash_flow, smoothed over CONSTRUCTION_ACC_CASH_FLOW months.
        # Added once a month, on top of goods sales already in self.revenue, so that wages (inherited
        # Firm.wage_base, net of input_cost), taxes and profit all see both streams.
        # Not done inside wage_base: the labor market calls wage_base repeatedly to rank postings.
        house_revenue = self.cash_flow[self.present]
        # Using temporary planned income before money starts to flow in, advanced from capital only as far as it goes
        if house_revenue == 0 and self.monthly_planned_revenue:
            house_revenue = min(self.monthly_planned_revenue[-1], max(self.free_cash(), 0))
        self.revenue += house_revenue
        if self.pay_months:
            if self.value_added_history is None or self.value_added_history.maxlen != self.pay_months:
                self.value_added_history = deque(self.value_added_history or (), maxlen=self.pay_months)
            # This month's value added after land, as Firm.wage_base measures it (start-up advance included)
            land = self.land_schedule.get(self.present, 0.0) if self.land_schedule else 0.0
            effective_revenue = self.revenue if self.revenue > 0 else self.total_balance * self.cold_start_share
            self.value_added_history.append(effective_revenue - self.input_cost - land)
        if self.offer_months and self.employees:
            if self.pay_history is None or self.pay_history.maxlen != self.offer_months:
                self.pay_history = deque(self.pay_history or (), maxlen=self.offer_months)
            # The pay per worker Firm.make_payment pays this month, zero when wage_base is not positive
            self.pay_history.append(max(self.wage_base(args[1], args[4]), 0.0))
        super().make_payment(*args, **kwargs)

    def offer_wage(self, unemployment, relevance_unemployment):
        # CONSTRUCTION_OFFER 'trailing': the mean pay per worker over the last offer_months months with staff
        if self.offer_months and self.pay_history:
            return sum(self.pay_history) / len(self.pay_history)
        return super().offer_wage(unemployment, relevance_unemployment)

    @property
    def n_houses_sold(self):
        return len(self.houses_built) - len(self.houses_for_sale)

    def mean_house_price(self):
        if not self.houses_built:
            return 0
        t = sum(h.price for h in self.houses_built)
        return t / len(self.houses_built)


class TradeFirm(Firm):
    pass


class TransportFirm(Firm):
    pass


class BusinessFirm(Firm):
    pass


class FinancialFirm(Firm):
    pass


class RealEstateFirm(Firm):
    pass


class OtherServicesFirm(Firm):
    pass


class GovernmentFirm(Firm):
    # Include special method for hiring/firing = fixed number
    # Include special method for setting prices, wages paying, profits, consume (supply total_balance)
    # GOV_REVISED state, set by Funds.settle_government_budget. Class-level defaults so firms unpickled from
    # an older population cache have them.
    budget_first = False
    public_wage = 0.0
    public_offer = 0.0
    purchase_fund = 0.0
    investment_fund = 0.0
    input_fund = 0.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget_proportion = 0
        self._transfer_prev = 0.0
        self._transfer_current = 0.0

    def reset_amount_sold(self):
        super().reset_amount_sold()
        self._transfer_prev = self._transfer_current
        self._transfer_current = 0.0

    def buy_inputs(self, desired_quantity, regional_market, firms, seed,
                   technical_matrix, external_technical_matrix,
                   prebuilt_sector_map=None):
        if not self.budget_first:
            return super().buy_inputs(desired_quantity, regional_market, firms, seed, technical_matrix,
                                      external_technical_matrix, prebuilt_sector_map)
        # GOV_REVISED: inputs are paid from the budget's input fund, not the start-up capital. Public output is valued
        # at cost, so what is spent on inputs is also revenue and public value added stays equal to the payroll.
        # What the fund does not buy joins this month's purchases (consume runs after production).
        capital = self.total_balance
        self.total_balance = self.input_fund
        super().buy_inputs(desired_quantity, regional_market, firms, seed, technical_matrix,
                           external_technical_matrix, prebuilt_sector_map)
        self.purchase_fund += self.total_balance
        self.input_fund = 0.0
        self.total_balance = capital
        self.revenue += self.input_cost

    def consume(self, sim):
        # As long as we provide labor and total_balance, the other methods are OK to use methods from regular firm
        # Consumption: government own consumption is used as update index. Other sectors consume here.
        total_consumption = defaultdict(float)

        execution_rate = sim.PARAMS.get('GOVERNMENT_EXECUTION_RATE', 1.0)
        if self.budget_first:
            demand = sim.regional_market.final_demand
            self.purchase_fund = self.spend_fund(sim, self.purchase_fund * execution_rate,
                                                 demand['GovernmentConsumption'].drop('Government'),
                                                 total_consumption) + self.purchase_fund * (1 - execution_rate)
            self.investment_fund = self.spend_fund(sim, self.investment_fund * execution_rate, demand['FBCF'],
                                                   total_consumption) + self.investment_fund * (1 - execution_rate)
            return total_consumption
        money_to_spend = self.total_balance * execution_rate
        self.total_balance -= money_to_spend
        for sector in sim.regional_market.final_demand.index:
            if sector == 'Government':
                self.total_balance += money_to_spend * sim.regional_market.final_demand['GovernmentConsumption'][sector]
                # Government on consumption is operated as update_index at funds.py
                continue
            # This makes sure that only the final demand percentage of total balance is consumed at other sectors
            # Same as how households consume
            money_this_sector = money_to_spend * sim.regional_market.final_demand['GovernmentConsumption'][sector]
            # Some sectors have 0 value, such as Government, Mining, and Construction (explicit markets are used)
            if money_this_sector == 0:
                continue
            sector_firms = [f for f in sim.firms.values() if f.sector == sector]
            market = sim.seed.sample(sector_firms,
                                     min(len(sector_firms), int(sim.PARAMS['SIZE_MARKET'])))
            market = [firm for firm in market if firm.total_quantity > 0]
            if market:
                chosen_firm = min(market, key=lambda firm: firm.prices)
                # Buy from chosen company
                change = chosen_firm.sale(money_this_sector, sim.regions, sim.PARAMS['TAX_CONSUMPTION'],
                                          self.region_id, sim.PARAMS["TAX_ON_ORIGIN"], buyer='government')
                self.total_balance += change
                total_consumption[sector] += money_this_sector - change
            else:
                self.total_balance += money_this_sector.copy()
        return total_consumption

    def spend_fund(self, sim, money, shares, total_consumption):
        """GOV_REVISED: buy goods with a budget fund (not the firm's capital), split over sectors by shares, from the
        cheapest of a sample of local firms. Returns the money that found no stock, which stays in the fund."""
        left = 0.0
        if money <= 0 or shares.sum() <= 0:
            return money
        # Tradable purchases no local firm served are bought outside at P_imp = 1 plus freight
        shortage_sectors = sim.PARAMS['TRADABLE_SECTORS']
        import_share = sim.regional_market.government_import_share
        freight = import_price(sim.PARAMS)
        for sector, share in (shares / shares.sum()).items():
            money_this_sector = money * share
            if money_this_sector == 0:
                continue
            sim.regional_market.monthly_gov_intended[sector] += money_this_sector
            # The import share of the product is bought outside
            imported = money_this_sector * import_share.get(sector, 0.0)
            if imported > 0:
                sim.external.intermediate_consumption(imported, freight)
                total_consumption[sector] += imported
                money_this_sector -= imported
            pool, share = sim.regional_market.pools.payable(sector)
            if pool is not None and share > 0:
                paid = pool.receive(money_this_sector * share, sim.regions, sim.PARAMS['TAX_CONSUMPTION'],
                                    self.region_id, sim.PARAMS['TAX_ON_ORIGIN'])
                total_consumption[sector] += paid
                money_this_sector -= paid
            sector_firms = [f for f in sim.firms.values() if f.sector == sector]
            market = sim.seed.sample(sector_firms, min(len(sector_firms), int(sim.PARAMS['SIZE_MARKET'])))
            market = [firm for firm in market if firm.total_quantity > 0]
            if market:
                chosen_firm = min(market, key=lambda firm: firm.prices)
                change = chosen_firm.sale(money_this_sector, sim.regions, sim.PARAMS['TAX_CONSUMPTION'],
                                          self.region_id, sim.PARAMS["TAX_ON_ORIGIN"], buyer='government')
            else:
                change = money_this_sector
            if change > 0 and sector in shortage_sectors:
                sim.external.intermediate_consumption(change, freight)
                change = 0.0
            left += change
            total_consumption[sector] += money_this_sector - change
        return left

    def pay_taxes(self, regions, tax_firm):
        # Under GOV_REVISED the government does not tax its own budget
        if self.budget_first:
            self.taxes_paid = 0
            return
        super().pay_taxes(regions, tax_firm)

    def offer_wage(self, unemployment, relevance_unemployment):
        # Under GOV_REVISED the offer is the public wage for an average private worker, set apart from the pay per
        # worker, which rises with the qualification Government already employs (GOV_WAGE_RULE 'premium'). Ranking
        # on the pay per worker would let a well-staffed public sector outbid every firm for the best candidates.
        if self.budget_first and self.public_offer > 0:
            return self.public_offer
        return self.wage_base(unemployment, relevance_unemployment)

    def wage_base(self, unemployment, relevance_unemployment):
        if self.budget_first:
            # Set by Funds.settle_government_budget and funded by its payroll transfer
            return self.public_wage
        # Wages are funded by last month's tax transfer, not total_balance.
        # total_balance conflates initial firm capitalization (large, from world generation)
        # with ongoing tax revenue, causing a massive month-1 wage spike if used directly.
        # invest_taxes() runs after make_payment() in the monthly cycle, so this month's
        # transfer is unavailable; _transfer_prev carries the previous month's amount.
        if self.num_employees == 0 or self._transfer_prev <= 0:
            return 0.0
        unemployment = .04 if unemployment == 0 else unemployment
        labor_share = np.exp(-unemployment * relevance_unemployment)
        return self._transfer_prev / self.num_employees * labor_share

    def assign_proportion(self, value):
        self.budget_proportion = value

    def government_transfer(self, amount):
        """ Government tax transfers credited directly as revenue (no inventory gate) """
        if amount > 0:
            self.total_balance += amount
            self.revenue += amount
            self._transfer_current += amount
        return 0
