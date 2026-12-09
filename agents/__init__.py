import math
from zlib import crc32

import numpy as np

from world.population import marriage_data
from .bank import Central
from .family import Family
from .firm import (
    AgricultureFirm,
    MiningFirm,
    ManufacturingFirm,
    UtilitiesFirm,
    ConstructionFirm,
    TradeFirm,
    TransportFirm,
    BusinessFirm,
    FinancialFirm,
    RealEstateFirm,
    OtherServicesFirm,
    GovernmentFirm,
)
from .house import House
from .region import Region


class Agent:
    """
    This class represent the general citizen of the model. Individual workers.
    Agents have the following variables:
    (a) fixed: id, gender, month of birth, qualification, family_id
    (b) variable: age, money (amount owned at any given moment), saving,
    firm_id, utility, address, distance, region_id.
    """

    # Last month's profit share, read with the wage as income; none is paid. Class-level default so agents unpickled
    # from an older cache have it.
    last_profit_share = 0.0
    # Wage received in this month's payroll, zeroed before each month's payroll
    wage_paid = 0.0
    # This month's federal benefits (world/social_transfers.py)
    last_transfer = 0.0
    # Years of study the agent finishes with (world/education.py)
    target = None
    # Partner in a union (MARRIAGE 'census')
    partner = None
    # Persistent individual earnings factor exp(e), drawn the first time a weight is needed
    earnings = None
    # (age coefficient, age-squared coefficient, residual sd, run seed), set by Simulation
    wage_profile = None
    # Sector of the agent's last employer, kept through unemployment (Firm.add_employee)
    last_sector = None
    # FGTS_ACCOUNT (world/fgts.py): whether the current job is formal, the account balance, months of deposits
    formal = False
    fgts = 0.0
    fgts_months = 0

    # Class for Agents. Citizens of the model
    # Agents live in families, work in firms, consume
    def __init__(
        self,
        id,
        gender,
        age,
        qualification,
        money,
        month,
        firm_id=None,
        family=None,
        distance=0,
        has_car=False
    ):
        self.id = id
        self.gender = gender
        self.age = age
        self.month = month  # Birthday month
        self.qualification = qualification
        self.money = money
        self.firm_id = firm_id
        self.distance = distance
        self.family = family
        self.last_wage = 0
        self.p_marriage = marriage_data.p_marriage(self)
        self.head = False
        self.has_car = has_car

    def wage_factor(self):
        """The Census age profile times the persistent earnings factor exp(e), e ~ N(0, residual sd ** 2); 1 before
        Simulation sets the profile"""
        profile = Agent.wage_profile
        if profile is None:
            return 1.0
        b1, b2, sd, seed = profile
        if self.earnings is None:
            # Own stream per agent and run, apart from Participation's draw on the same id
            self.earnings = math.exp(np.random.RandomState([seed, crc32(str(self.id).encode()), 2]).normal(0.0, sd))
        return math.exp(b1 * self.age + b2 * self.age ** 2) * self.earnings

    def wage_weight(self, alpha):
        """The agent's weight in its employer's wage split: qualification ** alpha times wage_factor"""
        if Agent.wage_profile is None:
            return self.qualification ** alpha
        return self.qualification ** alpha * self.wage_factor()

    @property
    def address(self):
        return self.family.address

    @property
    def region_id(self):
        return self.family.region_id

    @property
    def is_minor(self):
        return self.age < 16

    @property
    def is_retired(self):
        return self.age > 70

    # Commute in the units the transit costs are calibrated in (see set_commute). None, the default for
    # agents unpickled from older caches, charges on distance as before.
    commute_cost_units = None

    def pay_transport(self, money, params, regions):
        # TODO. Check how much money is being collected as well as proportion of distance/wages
        units = self.distance if self.commute_cost_units is None else self.commute_cost_units
        if self.has_car:
            cost_transport = units * params['PRIVATE_TRANSIT_COST']
        else:
            cost_transport = units * params['PUBLIC_TRANSIT_COST']
        # Collect taxes to the municipality
        regions[self.family.house.region_id].collect_taxes(cost_transport, 'transport')
        return money - cost_transport

    # TRANSPORT_MONEY 'fare': the fare owed for the last wage paid, and the fare paid out of this month's money
    fare_due = 0.0
    fare_paid = 0.0

    def grab_money(self, params, regions):
        money = self.money
        self.money = 0
        if params.get('TRANSPORT_MONEY', 'distance') == 'fare':
            # The fare owed goes to the home region's transport treasure
            self.fare_paid, self.fare_due = self.fare_due, 0.0
            if self.fare_paid > 0:
                regions[self.family.house.region_id].collect_taxes(self.fare_paid, 'transport')
            return money - self.fare_paid
        if self.is_employed:
            money = self.pay_transport(money, params, regions)
        return money

    @property
    def belongs_to_family(self):
        return self.family is not None

    def set_head_family(self):
        self.head = True

    @property
    def is_employed(self):
        return self.firm_id is not None

    @property
    def is_employable(self):
        return not self.is_retired and not self.is_minor and not self.is_employed

    def set_commute(self, firm, transport=None):
        """Set (cache) commute according to their employer firm.
        With a travel-time matrix, distance holds minutes and the cost is charged on minutes converted to
        distance units (TransportNetwork.cost_factor), so the transit cost parameters keep their calibration."""
        if firm is None:
            self.distance = 0
            self.commute_cost_units = 0
        elif transport is not None and transport.matrix is not None:
            self.distance = transport.minutes_between(self.family.house.region_id, firm.region_id, self.has_car)
            self.commute_cost_units = self.distance * transport.cost_factor
        else:
            self.distance = self.distance_to_firm(firm)
            self.commute_cost_units = self.distance

    def __repr__(self):
        return (
            "Ag. ID: %s, %s, Qual. %s, Age: %s, Money $ %.2f, Firm: %s"
            % (
                self.id,
                self.gender,
                self.qualification,
                self.age,
                self.money,
                self.firm_id
            )
        )

    def distance_to_firm(self, firm):
        return self.family.house.distance_to_firm(firm)
