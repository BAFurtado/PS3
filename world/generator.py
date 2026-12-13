"""
This is the module that uses input data to generate the artificial agent entities (instances) used in the model.
First, regions - the actual municipalities - are created using shapefile input of real limits and real urban/rural
areas. Then, Agents are created and bundled into families, given population measures. Then, houses and firms are created
and families are allocated to their first houses.
"""
import logging
from collections import defaultdict
import uuid

import pandas as pd
import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from agents import (
    Agent,
    Family,
    Region,
    House,
    Central,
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
from .education import Education
from .family_matching import SpouseEducation
from .firms import FirmData, set_sector_productivity
from .own_account import level
from .population import region_counts
from .shapes import prepare_shapes
from .startup_jobs import census_firm_quotas

logger = logging.getLogger("generator")

sectors = {'Agriculture': AgricultureFirm,
           'Business': BusinessFirm,
           'Construction': ConstructionFirm,
           'Financial': FinancialFirm,
           'Government': GovernmentFirm,
           'Manufacturing': ManufacturingFirm,
           'Mining': MiningFirm,
           'OtherServices': OtherServicesFirm,
           'RealEstate': RealEstateFirm,
           'Trade': TradeFirm,
           'Transport': TransportFirm,
           'Utilities': UtilitiesFirm
           }

# Necessary input Data
prop_urban = pd.read_csv("input/Demografia/3_Percent_Urban/Munic_Percent_Urban_2000_2010_2022.csv")
# Percentage of firms by input output sector: RAIS 2010 in the IBGE nível 12 classification of the input-output matrix
# (auxiliary/sector_shares_ibge12.py)
perc_firms_sector_ibge12 = pd.read_csv('input/sector_shares_ibge12.csv', sep=';')
# Census 2010 employee shares in the same classification (auxiliary/sector_shares_census.py)
perc_firms_sector_census = pd.read_csv('input/sector_shares_census.csv', sep=';')
house_qual_areap = pd.read_csv('input/dpp_2010_quali.csv', dtype={'areap': str})
# HOUSE_CLASS_VALUES 'census': each tract in one class, non-favela dwellings without a bathroom in class 0
# (auxiliary/dpp_classes_2010.py)
house_qual_areap_v2 = None
# Census 2010 employees by municipality of work and sector (auxiliary/sector_employees_municipality.py)
SECTOR_EMPLOYEES = 'input/sector_employees_municipality.csv'


class Generator:
    def __init__(self, sim):
        self.sim = sim
        self.seed = sim.seed
        self.seed_np = sim.seed_np
        self.urban, self.shapes = prepare_shapes(sim.geo)
        self.firm_data = FirmData(self.sim.geo.year)
        self.central = Central("central", balance=0, params=sim.PARAMS)
        single_ap_muns = pd.read_csv(f"input/single_aps_{self.sim.geo.year}.csv")
        self.single_ap_muns = single_ap_muns["mun_code"].tolist()
        self.spouses = None
        # MARRIAGE 'census': share of the ACP's Census households with a couple
        self.couple_share = None
        if self.sim.geo.year != 2010:
            raise ValueError("Agents' education needs the 2010 geography")
        self.education = Education(self.sim.geo.mun_codes, self.seed_np)
        self._next_id = 0


    def gen_id(self):
        """Unique id, reproducible under a fixed seed.

        Ids order collections the model iterates and samples from, so they must depend
        only on creation order. The 'i' prefix keeps them disjoint from the uuid-style
        ids carried by pickled populations.
        """
        self._next_id += 1
        return 'i%011d' % self._next_id

    def resume_ids(self, *collections):
        """Continue the id sequence past every id already present in `collections`.

        The population a run works on is minted by one Generator and, when it comes
        from `StoragedAgents`, consumed by another whose counter starts at zero. Every
        id this Generator hands out afterwards must be one no agent, house, family or
        firm in that population already holds, or lookups by id resolve to the wrong
        object.
        """
        highest = self._next_id
        for collection in collections:
            for _id in collection:
                if isinstance(_id, str) and _id[:1] == 'i' and _id[1:].isdigit():
                    highest = max(highest, int(_id[1:]))
        self._next_id = highest

    def create_regions(self):
        """Create regions"""
        idhm = pd.read_csv("input/idhm_2000_2010.csv", sep=";")
        idhm = idhm.loc[idhm["year"] == self.sim.geo.year]
        regions = {}
        for index, item in self.shapes.iterrows():
            r = Region(gpd.GeoDataFrame([item]))
            # mun code is always first 7 digits of id whether it's a municipality shape or an AP shape
            mun_code = r.id[:7]
            r.index = idhm[idhm["cod_mun"] == int(mun_code)]["idhm"].iloc[0]
            regions[r.id] = r
        return regions

    def create_all(self, regions):
        """Based on regions and population data, create agents, families, houses, and firms"""
        my_agents = {}
        my_families = {}
        my_houses = {}
        my_firms = {}

        income = None
        if self.sim.geo.year == 2010:
            avg_num_fam = pd.read_csv("input/average_num_members_families_2010.csv")
            income = pd.read_csv("input/income_per_person_AP_2010.csv", dtype={"AREAP": str})
            income = income.set_index("AREAP")["income_per_person"]
            # Fallbacks: a region's municipality, then the ACP as a whole
            muns = {rid[:7] for rid in regions}
            income = {"area": income, "mun": income.groupby(income.index.str[:7]).mean(),
                      "acp": income[income.index.str[:7].isin(muns)].mean()}

        # Initial firms' sectors are apportioned once for the whole ACP, then dealt to regions (see sector_deck).
        firm_quotas = {rid: self.region_num_firms(rid) for rid in regions}
        self.firm_deck = self.sector_deck(sum(firm_quotas.values()))
        self.mun_decks = None
        if self.sim.PARAMS.get('SECTOR_DECK', 'acp') == 'municipality':
            self.mun_decks = self.municipal_decks(firm_quotas)
        # STARTUP_FIRMS 'census': firms added to municipalities below their Census share, sectors other than Government
        added = dict()
        if self.sim.PARAMS.get('STARTUP_FIRMS', 'rais') == 'census':
            population = {rid: sum(region_counts(self.sim.pops, rid, self.sim.PARAMS['PERCENTAGE_ACTUAL_POP'],
                                                 self.rounding_rng(rid)).values())
                          for rid in regions}
            added = census_firm_quotas(firm_quotas, population, self.sim.geo.processing_acps)
        self.added_deck = self.sector_deck(sum(added.values()), drop=('Government',), every_sector=False)

        for region_id, region in regions.items():
            logger.info("Generating region {}".format(region_id))

            regional_agents = self.create_agents(region)
            for agent in regional_agents.keys():
                my_agents[agent] = regional_agents[agent]

            num_agents = len(regional_agents)
            if num_agents == 0:
                continue
            if self.sim.geo.year == 2010:
                try:
                    num_families = max(1, int(
                        num_agents
                        / avg_num_fam[avg_num_fam["AREAP"] == int(region_id)].iloc[0][
                            "avg_num_people"
                        ]
                    ))
                except (KeyError, IndexError):
                    num_families = max(1, int(
                        num_agents / self.sim.geo.avg_num_people[int(region_id[:7])][str(self.sim.geo.year)]
                    ))
            else:
                num_families = max(1, int(num_agents / self.sim.PARAMS["MEMBERS_PER_FAMILY"]))
            num_houses = int(num_families * (1 + self.sim.PARAMS["HOUSE_VACANCY"]))
            num_firms = firm_quotas[region_id]
            num_added = added.get(region_id, 0)

            regional_families = self.create_families(num_families)
            regional_houses = self.create_houses(num_houses, region)
            regional_firms = self.create_firms(num_firms + num_added, region,
                                               self.deal_sectors(num_firms, region_id) + self.deal_added(num_added))

            regional_agents, regional_families = self.allocate_to_family(
                regional_agents, regional_families
            )
            if income is not None:
                self.set_initial_income(regional_families.values(), region_id, income)

            # Allocating only percentage of houses to ownership.
            owners_size = int(
                (1 - self.sim.PARAMS["INITIAL_RENTAL_SHARE"]) * len(regional_houses)
            )

            # Do not allocate all houses to families. Some families (parameter) will have to rent
            regional_families.update(
                self.allocate_to_households(
                    dict(list(regional_families.items())[:owners_size]),
                    dict(list(regional_houses.items())[:owners_size]),
                )
            )

            # Set ownership of remaining houses for random families
            self.randomly_assign_houses(
                regional_houses.values(), regional_families.values()
            )

            # Check families that still do not rent house.
            # Run the first Rental Market
            renting = [f for f in regional_families.values() if f.house is None]
            to_rent = [h for h in regional_houses.values() if h.family_id is None]
            self.sim.housing.rental.rental_market(renting, self.sim, to_rent)

            # Saving on almighty dictionary of families
            for family in regional_families.keys():
                my_families[family] = regional_families[family]

            for house in regional_houses.keys():
                my_houses[house] = regional_houses[house]

            for firm in regional_firms.keys():
                my_firms[firm] = regional_firms[firm]

            try:
                assert (
                        len([h for h in regional_houses.values() if h.owner_id is None])
                        == 0
                )
            except AssertionError:
                print("Houses without ownership")

        # Regions skipped for having no agents leave their share of the deck undealt. Give any sector that
        # lost all of its firms that way one firm, in a random region that has firms.
        present = {f.sector for f in my_firms.values()}
        missing = [s for s in self.sector_shares().index if s not in present and s in self.firm_deck]
        if missing and my_firms:
            host_ids = sorted({f.region_id for f in my_firms.values()})
            for s in missing:
                region = regions[host_ids[self.seed_np.randint(len(host_ids))]]
                my_firms.update(self.create_firms(1, region, [s]))
        self.firm_deck = []

        return my_agents, my_houses, my_families, my_firms

    def rounding_rng(self, region_id):
        """STARTUP_ROUNDING 'random': the region's own generator for the rounding of its Census cells, seeded by the run's
        seed and the region, so the firm quotas and the agents see the same counts. None for 'remainder'"""
        if self.sim.PARAMS.get('STARTUP_ROUNDING', 'remainder') != 'random':
            return None
        rid = int(region_id)
        return np.random.RandomState([self.sim._seed % 2 ** 32, rid % 2 ** 32, rid // 2 ** 32])

    def create_agents(self, region):
        agents = {}
        pops = self.sim.pops
        cols = list(range(101))
        counts = region_counts(pops, region.id, self.sim.PARAMS["PERCENTAGE_ACTUAL_POP"], self.rounding_rng(region.id))
        for age in cols:
            for gender in ["male", "female"]:
                code = region.id
                pop = counts[(gender, age)]
                moneys = self.seed_np.lognormal(3, 0.5, size=pop)
                months = self.seed_np.randint(1, 13, size=pop)
                ages = [age] * pop
                for i in range(pop):
                    agent_id = self.gen_id()
                    target, qualification = self.education.draw(str(code), age)
                    a = Agent(
                        agent_id, gender, ages[i], qualification, moneys[i], months[i]
                    )
                    a.target = target
                    agents[agent_id] = a
        return agents

    def create_random_agents(self, n_agents, people_demand=None):
        """Create random agents by sampling the existing
        agent population and creating clones of the sampled agents"""
        new_agents = {}
        sample = []
        if people_demand:
            age_limites = int(people_demand[0][:2]), int(people_demand[0][-2:])
            n_households = people_demand[1]
            filtered_agents = [
                agent for agent in self.sim.agents.values()
                if age_limites[0] <= agent.age <= age_limites[1]
            ]
            sample = self.seed.sample(filtered_agents, n_households)
            n_agents -= len(sample)
        sample += self.seed.sample(list(self.sim.agents.values()), max(1, n_agents))
        moneys = self.seed_np.lognormal(3, 0.5, size=len(sample))
        for i, a in enumerate(sample):
            agent_id = self.gen_id()
            new_agent = Agent(
                agent_id, a.gender, a.age, a.qualification, moneys[i], a.month
            )
            if a.target is not None:
                new_agent.target = a.target
            new_agents[agent_id] = new_agent
        self.money_from_income(new_agents.values(), self.sim.income_per_person)
        return new_agents

    def money_from_income(self, agents, per_person):
        """Agents aged 10+ hold WEALTH_TARGET_MONTHS of `per_person` income times their
        lognormal(3, 0.5) draw over its mean; younger ones hold none"""
        scale = self.sim.PARAMS['WEALTH_TARGET_MONTHS'] * per_person / np.exp(3 + 0.5 ** 2 / 2)
        for a in agents:
            a.money = a.money * scale if a.age >= 10 else 0.0

    def create_families(self, num_families):
        community = {}
        for _ in range(num_families):
            family_id = self.gen_id()
            community[family_id] = Family(family_id)
        return community

    def set_initial_income(self, families, region_id, income):
        """Initial permanent income from the 2010 Census (#30): the area's mean income per resident aged 10+ (V009,
        zero incomes included) times the family's members aged 10+, in model money. It used to be 1 for every family,
        so the first rental market ignored income. From the first monthly update it is wages plus returns on wealth."""
        per_person = income["area"].get(region_id)
        if per_person is None or np.isnan(per_person):
            per_person = income["mun"].get(region_id[:7], income["acp"])
        per_person /= self.sim.PARAMS["REAIS_PER_MONEY_UNIT"]
        for family in families:
            family.permanent_income = per_person * sum(1 for m in family.members.values() if m.age >= 10)

    def allocate_to_family(self, agents, families):
        """Allocate agents to families"""
        agents = list(agents.values())
        self.seed_np.shuffle(agents)
        fams = list(families.values())
        if not fams:
            return agents, families
        # Separate adults to make sure all families have at least one adult
        adults = [a for a in agents if a.age > 21]
        chd = [a for a in agents if a not in adults]
        # Assume there are more adults than families
        # First, distribute adults as equal as possible
        adults = self.match_partners(adults, fams)
        for i in range(len(adults)):
            # A head left without a partner of the other sex has None in its place
            if adults[i] is not None and not adults[i].belongs_to_family:
                fams[i % len(fams)].add_agent(adults[i])

        # Allocate children into random families
        for agent in chd:
            family = self.seed.choice(fams)
            if not agent.belongs_to_family:
                family.add_agent(agent)
        return agents, families

    def match_partners(self, adults, fams):
        """The adults in dealing order, the second adult of each family chosen by
        SpouseEducation from the adults left after one per family"""
        n = len(fams)
        if len(adults) <= n:
            return adults
        if self.spouses is None:
            self.spouses = SpouseEducation(self.sim.geo.processing_acps, self.seed_np)
        couples = self.sim.PARAMS['MARRIAGE'] == 'census'
        if couples and self.couple_share is None:
            share = pd.read_csv('input/couple_households_2010.csv', sep=';').set_index('acp').share
            acps = [acp for acp in self.sim.geo.processing_acps if acp in share.index]
            self.couple_share = float(share[acps].mean()) if acps else float(share.mean())
            rates = pd.read_csv('input/union_rates_2010.csv', sep=';')
            self.in_union = {sex: (g.age.values, g.in_union.values) for sex, g in rates.groupby('sex')}
        heads = adults[:min(n, len(adults) - n)]
        if couples:
            # Heads are partnered in proportion to the Census share in a union of their sex and age, the households
            # with a couple at the Census share
            union = np.array([self.in_union_share(h) for h in heads])
            p_partner = np.minimum(1, self.couple_share * union / union.mean()) if len(heads) else union
        pool = defaultdict(list)
        for a in reversed(adults[n:]):
            pool[(a.gender.lower() if couples else None, level(a))].append(a)
        second = []
        for i, head in enumerate(heads):
            sex, partner = None, False
            if couples:
                # The second adult is the head's partner, of the other sex and the nearest in age; else an adult of
                # either sex who is not
                partner = self.seed_np.rand() < p_partner[i]
                if partner:
                    sex = 'male' if head.gender.lower() == 'female' else 'female'
                else:
                    sex = self.seed_np.choice(['male', 'female'])
            by_level = {lv: agents for (s, lv), agents in pool.items() if s == sex}
            other = self.spouses.pick_nearest(head, by_level) if partner else self.spouses.pick(head, by_level)
            if partner and other is not None:
                head.partner, other.partner = other, head
            second.append(other)
        chosen = {id(a) for a in second if a is not None}
        rest = [a for a in adults[n:] if id(a) not in chosen]
        return adults[:n] + second + rest

    def in_union_share(self, agent):
        """Census 2010 share living with a partner of the agent's sex and age group"""
        ages, share = self.in_union[agent.gender.lower()]
        return float(share[max(np.searchsorted(ages, agent.age, side='right') - 1, 0)])

    def get_random_points_in_polygon(
            self, region, number_addresses=1, addresses=None, multiplier=3
    ):
        """Addresses within the region. Additional details so that address fall in urban areas, given percentage"""
        if addresses is None:
            addresses = list()
        geom = region.addresses if hasattr(region, "addresses") else region
        minx, miny, maxx, maxy = geom.bounds
        right_df = gpd.GeoDataFrame(index=[0], crs="epsg:4326", geometry=[geom])
        current_multiplier = multiplier
        while len(addresses) < number_addresses:
            needed = number_addresses - len(addresses)
            x = self.seed_np.uniform(minx, maxx, needed * current_multiplier)
            y = self.seed_np.uniform(miny, maxy, needed * current_multiplier)
            pts = gpd.GeoDataFrame(
                {"points": [Point(c) for c in zip(x, y)]},
                geometry="points",
                crs="epsg:4326",
            )
            inside = gpd.tools.sjoin(pts, right_df, predicate="within", how="left")
            addresses += inside.loc[inside.index_right >= 0, "points"].tolist()
            current_multiplier *= current_multiplier
        return addresses

    def get_empirical_qualities(self, region, num_houses):
        global house_qual_areap_v2
        quality_typologies = [.5, 1, 2, 3, 4, 5]
        table = house_qual_areap
        if self.sim.PARAMS.get('HOUSE_CLASS_VALUES', 'label') == 'census':
            if house_qual_areap_v2 is None:
                house_qual_areap_v2 = pd.read_csv('input/dpp_2010_quali_v2.csv', dtype={'areap': str})
            table = house_qual_areap_v2
        proportion = table.loc[table['areap'] == region.id, ['DPP0', 'DPP1', 'DPP2', 'DPP3', 'DPP4', 'DPP5']].values.ravel()
        self._class_shares = dict(zip(quality_typologies, proportion))
        qualities = self.seed_np.choice(quality_typologies, num_houses, p=proportion)
        return qualities

    def class_sizes(self, region, qualities, avg_size):
        """HOUSE_CLASS_VALUES 'census': sizes in proportion to rooms drawn from the Census distribution of each house's
        class, scaled so the region's expected size is avg_size; None without the tables"""
        rooms = House.rooms.get(region.id[:7]) if House.steps else None
        if not rooms or not all(q in rooms for q in set(qualities)):
            return None
        mean_rooms = {q: np.average(r, weights=w) for q, (r, w) in rooms.items()}
        expected = sum(s * mean_rooms.get(q, 0.0) for q, s in self._class_shares.items())
        drawn = np.array([self.seed_np.choice(rooms[q][0], p=rooms[q][1] / rooms[q][1].sum()) for q in qualities])
        return avg_size * drawn / expected

    def get_empirical_data(self, region, num_houses, qualities):
        avg_size = self.shapes.loc[self.shapes.id == region.id, "area_util"].to_list()[
            0
        ]
        # # Divide by 1000 so that fits the rest of the model. Prices of estates are roughly x 1000 of real value
        # avg_price_m2 = (
        #         self.shapes.loc[self.shapes.id == region.id, "precom2"].to_list()[0] / 1000
        # )
        sizes = self.class_sizes(region, qualities, avg_size)
        if sizes is None:
            sizes = self.seed_np.lognormal(np.log(avg_size), 0.5, size=num_houses)
        sizes[sizes < 10] = 10
        # Replacing qualities for empirical AREAP data
        # qualities = self.seed_np.lognormal(np.log(avg_price_m2), 0.5, size=num_houses)
        steps = np.array([House.step(region.id, q) for q in qualities])
        prices = np.multiply(np.multiply(sizes, steps), region.index)
        return sizes, qualities, prices

    def create_houses(self, num_houses, region, addresses=None):
        # Use self.shapes and region.id
        """Create houses for a region"""
        if addresses is None:
            addresses = list()
        neighborhood = {}
        probability_urban = self.prob_urban(region)
        urban_addresses = 0
        if probability_urban:
            urban_addresses = int(num_houses * probability_urban)
            urban_region = self.urban[region.id[:7]]
            addresses = self.get_random_points_in_polygon(
                urban_region, number_addresses=urban_addresses
            )
        rural = num_houses - urban_addresses
        if rural:
            addresses += self.get_random_points_in_polygon(
                region, number_addresses=rural
            )
        # Use self.shapes and region.id to try to get empirical data on sizes, quality and prices
        qualities = self.get_empirical_qualities(region, num_houses)
        try:
            sizes, qualities, prices = self.get_empirical_data(region, num_houses, qualities)
        except KeyError:
            # The shapes carry no floor area: sizes around 70 m²
            sizes = self.class_sizes(region, qualities, 70)
            if sizes is None:
                sizes = self.seed_np.lognormal(np.log(70), 0.5, size=num_houses)
            else:
                sizes[sizes < 10] = 10
            prices = np.multiply(np.multiply(sizes, [House.step(region.id, q) for q in qualities]), region.index)
        for i in range(num_houses):
            size = sizes[i]
            # Price is given by 4 quality levels
            quality = qualities[i]
            price = prices[i]
            house_id = self.gen_id()
            rural_flag = i >= (num_houses - rural)
            h = House(house_id, addresses[i], size, price, region.id, quality, rural=rural_flag)
            neighborhood[house_id] = h
        return neighborhood

    def prob_urban(self, region):
        # Only using urban/rural distinction for municipalities with one AP
        mun_code = int(region.id[:7])
        if mun_code in self.single_ap_muns:
            probability_urban = prop_urban[prop_urban["cod_mun"] == int(mun_code)][
                str(self.sim.geo.year)
            ].iloc[0]
        else:
            probability_urban = 0
        return probability_urban

    def allocate_to_households(self, families, households):
        """Allocate houses to families"""
        unclaimed = list(households)
        self.seed_np.shuffle(unclaimed)
        house_id = None
        while unclaimed:
            for family in families.values():
                if house_id is None:
                    try:
                        house_id = unclaimed.pop(0)
                    except IndexError:
                        break
                house = households[house_id]
                if not house.is_occupied:
                    family.move_in(house)
                    house.owner_id = family.id
                    family.owned_houses.append(house)
                    house_id = None
        assert len(unclaimed) == 0
        return families

    def randomly_assign_houses(self, houses, families):
        families = list(families)
        houses = [h for h in houses if h.owner_id is None]
        for house in houses:
            family = self.seed.choice(families)
            house.owner_id = family.id
            family.owned_houses.append(house)

    def sector_shares(self):
        # Employment share by sector for the ACP, normalised to sum to 1. SECTOR_SHARES 'ibge12': RAIS 2010 in the
        # classification of the input-output matrix (input/sector_shares_ibge12.csv); 'census': Census 2010 employee
        # shares in that classification (input/sector_shares_census.csv)
        acp = self.sim.geo.processing_acps[0]
        table = {'ibge12': perc_firms_sector_ibge12, 'census': perc_firms_sector_census}[
            self.sim.PARAMS['SECTOR_SHARES']]
        p = table[table['concurb_name'] == acp].set_index('sector')['participation']
        return p / p.sum()

    def region_num_firms(self, region_id):
        return int(self.firm_data.num_emp_t0.get(int(region_id), 0) * self.sim.PARAMS["PERCENTAGE_ACTUAL_POP"])

    def sector_deck(self, n, drop=(), every_sector=True):
        """Sectors of n initial firms, shuffled. Counts follow the ACP shares (sector_shares) without the sectors in
        drop, by largest remainder. every_sector: at least one firm in every sector present, so that no sector
        of the input-output matrix is left without firms."""
        p = self.sector_shares().drop(list(drop), errors='ignore')
        p = p[p > 0]
        if drop:
            p = p / p.sum()
        if n <= 0:
            return []
        total = max(n, len(p)) if every_sector else n
        quota = p * total
        counts = np.floor(quota).astype(int)
        remainder = int(total - counts.sum())
        counts[(quota - counts).sort_values(ascending=False).index[:remainder]] += 1
        for s in (counts.index[counts == 0] if every_sector else []):
            counts[s] = 1
            counts[counts.idxmax()] -= 1
        deck = [s for s in counts.index for _ in range(counts[s])]
        return list(self.seed_np.permutation(deck))

    def municipal_decks(self, firm_quotas):
        """{municipality: shuffled sectors of its initial firms} for SECTOR_DECK 'municipality'. The municipality x
        sector firm counts keep two margins, the ACP deck's count by sector (sector_deck) and each municipality's
        firm count (firm_quotas), and are fitted by iterative proportional fitting to Census 2010 employees by
        municipality of work and sector (input/sector_employees_municipality.csv). A municipality without Census
        employees in the deck's sectors starts from the ACP shares. Integer counts: floors, then the cells with the
        largest remainders while both their municipality and their sector still lack firms."""
        rows = defaultdict(int)
        for rid, n in firm_quotas.items():
            rows[rid[:7]] += n
        rows = pd.Series(rows).sort_index()
        rows = rows[rows > 0]
        cols = pd.Series(self.firm_deck).value_counts().sort_index()
        if rows.empty or cols.empty:
            return {m: [] for m in rows.index}
        table = pd.read_csv(SECTOR_EMPLOYEES, sep=';', dtype={'cod_mun': str})
        seed = (table[table.cod_mun.isin(rows.index)]
                .pivot_table(index='cod_mun', columns='sector', values='employees', aggfunc='sum')
                .reindex(index=rows.index, columns=cols.index).fillna(0.0))
        empty = seed.sum(axis=1) == 0
        seed.loc[empty] = (cols / cols.sum()).values
        fit = seed.values.astype(float)
        r, c = rows.values.astype(float), cols.values.astype(float)
        for _ in range(500):
            fit *= (r / np.maximum(fit.sum(axis=1), 1e-300))[:, None]
            fit *= c / np.maximum(fit.sum(axis=0), 1e-300)
            if np.abs(fit.sum(axis=1) - r).max() < 1e-6:
                break
        counts = np.floor(fit).astype(int)
        need_r = rows.values - counts.sum(axis=1)
        need_c = cols.values - counts.sum(axis=0)
        order = np.dstack(np.unravel_index(np.argsort(-(fit - counts), axis=None), fit.shape))[0]
        for i, j in order:
            if need_r[i] > 0 and need_c[j] > 0:
                counts[i, j] += 1
                need_r[i] -= 1
                need_c[j] -= 1
        for i in np.flatnonzero(need_r > 0):
            for j in np.flatnonzero(need_c > 0):
                k = min(need_r[i], need_c[j])
                counts[i, j] += k
                need_r[i] -= k
                need_c[j] -= k
        decks = dict()
        for i, mun in enumerate(rows.index):
            deck = [s for j, s in enumerate(cols.index) for _ in range(counts[i, j])]
            decks[mun] = list(self.seed_np.permutation(deck))
        return decks

    def deal_sectors(self, num_firms, region_id=None):
        if self.mun_decks is not None and region_id is not None:
            mun = region_id[:7]
            deck = self.mun_decks.get(mun, [])
            dealt, self.mun_decks[mun] = deck[:num_firms], deck[num_firms:]
            return dealt
        dealt, self.firm_deck = self.firm_deck[:num_firms], self.firm_deck[num_firms:]
        return dealt

    def deal_added(self, num_firms):
        dealt, self.added_deck = self.added_deck[:num_firms], self.added_deck[num_firms:]
        return dealt

    def create_firms(self, num_firms, region, firm_sectors=None):
        """Creates num_firms firms in region. Sectors are firm_sectors when given (initial population, dealt from
        sector_deck); otherwise each firm's sector is drawn from the ACP's RAIS shares (firms entering later)."""
        sector = dict()
        if firm_sectors is None:
            p = self.sector_shares()
            if self.sim.PARAMS.get('GOV_REVISED', False):
                # Public headcount is exogenous (RAIS) and its budget is shared by the existing Government firms
                p = p.drop('Government', errors='ignore')
                p = p / p.sum()
            firm_sectors = list(self.sim.seed_np.choice(list(p.index), size=num_firms, p=list(p.values)))
        num_firms_by_sector = defaultdict(int)
        for key in firm_sectors:
            num_firms_by_sector[key] += 1
        num_firms = sum(num_firms_by_sector.values())
        addresses = self.get_random_points_in_polygon(region, number_addresses=num_firms)
        # Scale initial capital by regional IDHM so firms in lower-income regions start
        # with proportionally less capital, matching local income levels.
        balances = self.seed_np.beta(1.5, 10, size=num_firms) * 10e5 * region.index

        j = 0
        for key in num_firms_by_sector:
            for i in range(num_firms_by_sector[key]):
                firm_id = self.gen_id()
                # Firm sectors are listed on the top of the module
                f = sectors[key](firm_id, addresses[j], balances[j], region.id, sector=key)
                sector[f.id] = f
                j += 1

        set_sector_productivity(self.sim, sector.values())
        # Returns a dictionary of firms
        return sector


