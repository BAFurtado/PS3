"""SELF_BUILT: self-built housing. A new household (union, separation, immigrant family) that finds no house to buy or
rent buys a plot in its municipality, at LOT_COST of the value of a finished class-2 house (House.land_cost, paid to the
region as builders pay for land), and moves into a class-.5 house at once. Each month it pays the materials of the
finished house, up to the house's rent (price x RENTAL_YIELD / 12): the payment is set aside before consumption, as
rent and loan instalments are, and spent on products in the shares of the Construction column of
input/technical_matrix.csv. Materials cost the low building standard (HouseValues.cost_per_m2 at quality 1) times the
state's Sinapi materials share (input/sinapi_materials.csv) per m². When they are paid the house becomes class 2 at its
finished size. Works stop if the house changes owner.

Region: drawn within the municipality in proportion to its houses of classes .5, 1 and 2 at the start. Sizes: one
quantile of the Census rooms of each class (House.rooms), so the finished house is at least as large as the first one,
times the stock's m² per room (House.build_mix)."""
from collections import defaultdict

import numpy as np
import pandas as pd

from agents.house import House
from world.house_values import UF

START, FINISHED = .5, 2
LOW_STANDARD = 1


class SelfBuild:
    def __init__(self, sim):
        if not House.steps or House.build_mix is None:
            raise ValueError("SELF_BUILT needs HOUSE_CLASS_VALUES 'census'")
        self.sim = sim
        self.rng = np.random.RandomState(sim.seed_np.randint(2 ** 31 - 1))
        self.materials_share = pd.read_csv('input/sinapi_materials.csv', sep=';').set_index('uf').materials.to_dict()
        tm = pd.read_csv('input/technical_matrix.csv').set_index('sector')['Construction']
        tm = tm[tm > 0]
        self.shares = tm / tm.sum()
        counts = defaultdict(lambda: defaultdict(int))
        for h in sim.houses.values():
            if h.quality in (.5, 1, 2):
                counts[h.region_id[:7]][h.region_id] += 1
        self.regions = {m: (list(c), np.array(list(c.values()), dtype=float) / sum(c.values()))
                        for m, c in counts.items()}
        # house id: [owner family id, materials owed, finished size]
        self.works = {}
        # (year, municipality, kind): count, kinds tried, no_plot, started, finished, stopped; and money paid
        self.counts = defaultdict(float)

    def sizes(self, mun):
        """Sizes of the first and the finished house at one quantile of the Census rooms of each class"""
        u = self.rng.random_sample()
        out = []
        for q in (START, FINISHED):
            rooms, weights = House.rooms[mun][q]
            order = np.argsort(rooms)
            cum = np.cumsum(weights[order]) / weights.sum()
            out.append(House.build_mix['m2_per_room'] * rooms[order][min(np.searchsorted(cum, u), len(cum) - 1)])
        return max(10.0, out[0]), max(10.0, out[0], out[1])

    def start(self, family, mun):
        """The family buys a plot and moves into its first house; False when its savings do not cover the plot"""
        sim = self.sim
        key = sim.clock.year, mun
        self.counts[key + ('tried',)] += 1
        if mun not in self.regions or mun not in House.rooms:
            self.counts[key + ('no_plot',)] += 1
            return False
        ids, p = self.regions[mun]
        region = sim.regions[ids[self.rng.choice(len(ids), p=p)]]
        size, finished = self.sizes(mun)
        plot = House.land_cost(region.id, House.step(region.id, FINISHED) * region.index * finished,
                               sim.PARAMS['LOT_COST'], region.index)
        if family.savings < plot:
            self.counts[key + ('no_plot',)] += 1
            return False
        family.savings -= plot
        region.collect_taxes(plot, 'transaction')
        materials = (finished * sim.house_values.cost_per_m2(region.id, LOW_STANDARD)
                     * self.materials_share[UF[int(region.id[:2])]])
        generator = sim.generator
        if self.rng.random_sample() < generator.prob_urban(region):
            address = generator.get_random_points_in_polygon(generator.urban[mun])[0]
        else:
            address = generator.get_random_points_in_polygon(region)[0]
        price = size * House.step(region.id, START) * region.index * House.scale(region.id)
        house = House(generator.gen_id(), address, size, price, region.id, START, owner_id=family.id,
                      owner_type=House.Owner.FAMILY)
        sim.houses[house.id] = house
        family.owned_houses.append(house)
        family.move_in(house)
        self.works[house.id] = [family.id, materials, finished]
        self.counts[key + ('started',)] += 1
        self.counts[key + ('plot',)] += plot
        return True

    def owner(self, house_id):
        """The family paying for the house's materials, None when works stop (house gone, sold or owner gone)"""
        owner_id = self.works[house_id][0]
        house = self.sim.houses.get(house_id)
        family = self.sim.families.get(owner_id)
        if house is None or family is None or house.owner_id != owner_id or not house.family_owner:
            del self.works[house_id]
            if family is not None:
                family.works_due = 0.0
            mun = house.region_id[:7] if house is not None else ''
            self.counts[(self.sim.clock.year, mun, 'stopped')] += 1
            return None
        return family

    def reserve(self):
        """Before consumption: each owner sets aside this month's payment, the materials owed up to the house's rent"""
        rent_ratio = self.sim.PARAMS['RENTAL_YIELD'] / 12
        for house_id in list(self.works):
            family = self.owner(house_id)
            if family is not None:
                family.works_due = min(self.works[house_id][1], self.sim.houses[house_id].price * rent_ratio)

    def pay(self):
        """After consumption: owners buy materials with the payment set aside; paid-up houses become class 2"""
        sim = self.sim
        market = sim.regional_market
        shares = self.shares.reindex(market.technical_matrix.index).dropna()
        shares = shares / shares.sum()
        for house_id in list(self.works):
            family = self.owner(house_id)
            if family is None:
                continue
            payment = min(family.works_due, max(0.0, family.savings))
            family.works_due = 0.0
            if payment <= 0:
                continue
            family.savings -= payment
            change = market.buy_final(payment, shares)
            family.savings += change
            works = self.works[house_id]
            works[1] -= payment - change
            house = sim.houses[house_id]
            key = sim.clock.year, house.region_id[:7]
            self.counts[key + ('materials',)] += payment - change
            if works[1] <= 1e-9:
                region = sim.regions[house.region_id]
                house.quality, house.size = FINISHED, works[2]
                house.price = house.size * House.step(region.id, FINISHED) * region.index * House.scale(region.id)
                del self.works[house_id]
                self.counts[key + ('finished',)] += 1
