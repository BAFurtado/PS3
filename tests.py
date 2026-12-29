import os

for _threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_threads, "1")

import conf
import inspect
import tempfile
import numpy as np
import pandas as pd
from collections import defaultdict
import main
from simulation import Simulation

PASS = 0
FAIL = 0


def check(label, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {label}")
    else:
        FAIL += 1
        msg = f"  ({detail})" if detail else ""
        print(f"FAIL  {label}{msg}")


# ── shared short run ─────────────────────────────────────────────────────────
print("Initializing simulation (1 000-day run on ARACAJU @ 1%)...")
# TOTAL_DAYS is a model parameter; setting it in conf.RUN had no effect and the tests ran 30 years
conf.PARAMS["TOTAL_DAYS"] = 1_000
conf.PARAMS["PROCESSING_ACPS"] = ["ARACAJU"]
conf.PARAMS["PERCENTAGE_ACTUAL_POP"] = 0.01
# The tests check each mechanism on these settings, the code defaults before runner_enmu's settings became the defaults
conf.PARAMS.update(CAR_OWNERSHIP='census', LOCATION_CHOICE='off', VACANCY_SCOPE='acp', BUILD_VACANCY_SCOPE='acp',
                   CONSTRUCTION_PAY='month', TRANSPORT_MONEY='distance', RENT_LEVEL='census', HOUSING_BIDDING='off',
                   LABOUR_FLOWS='data', MCMV_ALLOCATION='municipal', MCMV_COMMISSION=False, SECTOR_DECK='acp',
                   HOUSEHOLD_MARKET='acp', HOUSEHOLD_RETRY=False, DEMAND_SIGNAL_UNMET=False, FIRM_ENTRY='rais',
                   PRICE_REFUSAL_CAP=False, UNSTAFFED_BUFFER=False, STARTUP_JOBS='off', STARTUP_FIRMS='rais',
                   TRANSPORT_BASE='partner', HIRING_SAMPLE='metro', COMMUTE_ACCEPTANCE='off', TRANSPORT_WEIGHTS=None)

# Own directory: parallel test runs (e.g. two worktrees) must not append to the same stats.csv
path = tempfile.mkdtemp(prefix="ps3_tests_")
sim = Simulation(conf.PARAMS, path)
sim.initialize()

N_HOUSES_INIT = len(sim.houses)
sim.run()


# ── helpers ──────────────────────────────────────────────────────────────────
def gini_of_sim(s):
    incomes = np.array([f.get_permanent_income() for f in s.families.values()])
    incomes = incomes - incomes.min() + 1e-6
    n = len(incomes)
    if n == 0:
        return 0
    s_ = np.sort(incomes)
    idx = np.arange(1, n + 1)
    return float(np.sum((2 * idx - n - 1) * s_) / (n * s_.sum()))


def vacancy_rate(s):
    houses = list(s.houses.values())
    if not houses:
        return 0
    return sum(1 for h in houses if h.family_id is None) / len(houses)


def unemployment_rate(s):
    return s.stats.global_unemployment_rate


# ── 1. STRUCTURAL INTEGRITY (original checks) ────────────────────────────────
print("\n── Structural integrity ─────────────────────────────────────────────")

check(
    "Construction increases housing supply",
    len(sim.houses) > N_HOUSES_INIT,
    f"init={N_HOUSES_INIT}, final={len(sim.houses)}",
)

check(
    "Bank is loaning money",
    sim.central.n_loans() > 0,
    f"loans={sim.central.n_loans()}",
)

check(
    "No families without a house",
    all(f.house is not None for f in sim.families.values()),
    f"homeless={sum(1 for f in sim.families.values() if f.house is None)}",
)

check(
    "No more than one family per house",
    len({f.house for f in sim.families.values()}) == len(sim.families),
)

# ── 2. ECONOMIC SANITY BOUNDS ────────────────────────────────────────────────
print("\n── Economic sanity bounds ───────────────────────────────────────────")

g = gini_of_sim(sim)
check(
    "Gini index in plausible range [0.30, 0.65]",
    0.30 <= g <= 0.65,
    f"gini={g:.4f}",
)

u = unemployment_rate(sim)
check(
    "Unemployment rate in plausible range [0.01, 0.35]",
    0.01 <= u <= 0.35,
    f"unemployment={u:.4f}",
)

v = vacancy_rate(sim)
check(
    "Housing vacancy rate in plausible range [0.02, 0.30]",
    0.02 <= v <= 0.30,
    f"vacancy={v:.4f}",
)

bank_balance = sim.central.balance
check(
    "Bank remains solvent (balance > 0)",
    bank_balance > 0,
    f"balance={bank_balance:.2f}",
)

zero_consumption = sum(
    1 for f in sim.families.values() if f.average_utility == 0
) / max(len(sim.families), 1)
check(
    "Zero-consumption families below 20%",
    zero_consumption < 0.20,
    f"zero_consumption_ratio={zero_consumption:.3f}",
)

# ── 3. MECHANISM-SPECIFIC REGRESSION TESTS ───────────────────────────────────
print("\n── Mechanism regression tests ───────────────────────────────────────")

# Government transfer fix: gov firms must have received revenue during the run.
gov_firms = [f for f in sim.firms.values() if f.sector == "Government"]
gov_with_revenue = sum(1 for f in gov_firms if f.revenue > 0)
check(
    "Government firms received revenue (transfer gate fixed)",
    gov_with_revenue > 0,
    f"gov_firms={len(gov_firms)}, with_revenue={gov_with_revenue}",
)

# Brasília cold-start fix: construction firms must have positive total_quantity balance.
construction_firms = [f for f in sim.firms.values() if f.sector == "Construction"]
construction_solvent = sum(1 for f in construction_firms if f.total_balance > 0)
check(
    "Construction firms financially active (cold-start fix)",
    construction_solvent > 0,
    f"construction_firms={len(construction_firms)}, solvent={construction_solvent}",
)

# Down-payment gate: buying families must have had savings ≥ 20% of house price.
# Proxy: any family that owns (not renting) should have a mortgage or prior savings;
# check that not every owner is a renter (i.e. some families bought houses).
owners = [f for f in sim.families.values() if not f.is_renting]
check(
    "Some families own their home (buy market is active)",
    len(owners) > 0,
    f"owners={len(owners)}",
)

# Rental market active: at least some families are renting.
renters = [f for f in sim.families.values() if f.is_renting]
check(
    "Rental market active (some families are renting)",
    len(renters) > 0,
    f"renters={len(renters)}",
)

# Wages being paid: agents should have non-zero last_wage on average.
employed = [a for a in sim.agents.values() if a.last_wage > 0]
check(
    "Labor market active (employed agents have positive wages)",
    len(employed) > 0,
    f"employed={len(employed)}/{len(sim.agents)}",
)

# One job per worker. Unemployment is read from agent.firm_id, employment and wages from
# firm.employees; an agent listed by two firms is paid by both and produces for both.
_listings = [(aid, a, f) for f in sim.firms.values() for aid, a in f.employees.items()]
_listed_ids = [aid for aid, _, _ in _listings]
_mismatched = [aid for aid, a, f in _listings if a.firm_id != f.id]
check(
    "Every employee is on exactly one payroll, the firm its firm_id names",
    len(_listed_ids) == len(set(_listed_ids)) and not _mismatched
    and len(_listed_ids) == sum(1 for a in sim.agents.values() if a.firm_id is not None),
    f"listings={len(_listed_ids)}, distinct={len(set(_listed_ids))}, mismatched={len(_mismatched)}",
)

# The distance pass receives the candidates the qualification pass left. When that list
# is empty, it must hire no one rather than fall back to the full, just-hired pool.
_lm = sim.labor_market
_hired_before = [a for a in sim.agents.values() if a.firm_id is not None][:5]
_firm = next(f for f in sim.firms.values() if f.sector != "Government")
_saved_cands, _saved_emp = _lm.candidates, dict(_firm.employees)
_lm.candidates = list(_hired_before)
_lm.matching_firm_offers([(_firm, 1.0)], sim.PARAMS, cand_looking=[])
_rehired = [a.id for a in _hired_before if a.id in _firm.employees and a.id not in _saved_emp]
_lm.candidates = _saved_cands
check(
    "An empty still-looking list after the first matching pass hires no one",
    not _rehired,
    f"re-hired={_rehired}",
)

# A month with fewer than two posts returns before matching; it must still clear both lists, or next
# month's look_for_jobs appends to a stale pool (duplicates, agents who died in between).
_lm.available_postings = [_firm]
_lm.candidates = list(_hired_before[:1])
_lm.assign_post(0.05, None, sim.PARAMS)
check(
    "A month with fewer than two posts leaves no candidates or posts for the next month",
    _lm.candidates == [] and _lm.available_postings == [],
    f"candidates={len(_lm.candidates)}, posts={len(_lm.available_postings)}",
)

# A matching pass with no postings (PCT_DISTANCE_HIRING 0 or 1) hires no one and leaves every candidate looking
_lm.candidates = list(_hired_before[:3])
_still = _lm.matching_firm_offers([], sim.PARAMS, flag='qualification')
_none = _lm.matching_firm_offers([], sim.PARAMS, cand_looking=list(_hired_before[:3]))
_lm.candidates = []
check(
    "A matching pass with no postings leaves every candidate looking",
    _still == list(_hired_before[:3]) and _none is None,
    f"still={len(_still or [])}, second pass={_none}",
)

# Start-up cap: the first `keep` postings stay, at most max(1, needed - keep) of the others are drawn
_privates = [f for f in sim.firms.values() if f.sector != "Government"][:10]
_gov_post = next(f for f in sim.firms.values() if f.sector == "Government")
_lm.available_postings = [_gov_post] + _privates
_lm.cap_postings(1, 4)
_capped = list(_lm.available_postings)
_lm.available_postings = list(_privates)
_lm.cap_postings(0, 0)
_floor = len(_lm.available_postings)
_lm.available_postings = []
check(
    "Start-up posting cap keeps Government's posts, samples needed - keep private posts, at least one",
    _capped[0] is _gov_post and len(_capped) == 4 and set(_capped[1:]) <= set(_privates) and _floor == 1,
    f"capped={len(_capped)}, floor={_floor}",
)

# Government headcount is exogenous (RAIS target, gov_hire_fire). Its profit is always negative, so the profit and
# insolvency rules of hire_fire used to fire its staff every month and empty it within a few years.
_gov = next(f for f in sim.firms.values() if f.sector == "Government" and f.employees)
_saved = (_gov.profit, _gov.increase_production, _gov.total_balance, dict(_gov.employees))
_gov.profit, _gov.increase_production, _gov.total_balance = -1.0, False, -1.0
_lm.hire_fire({_gov.id: _gov}, 1.0, gov_headcount_only=True)
_kept = len(_gov.employees) == len(_saved[3])
_gov.profit, _gov.increase_production, _gov.total_balance = _saved[:3]
for _a in _saved[3].values():
    _gov.add_employee(_a)
check(
    "hire_fire leaves a loss-making, insolvent Government firm's staff alone",
    _kept,
    f"employees {len(_saved[3])} -> {len(_gov.employees)}",
)

_gov_target = np.ceil(_lm.gov_employees[_lm.gov_employees.ano == sim.clock.year].qtde_vinc_ativos.sum()
                      * sim.PARAMS["PERCENTAGE_ACTUAL_POP"])
_gov_emp = sum(f.num_employees for f in sim.firms.values() if f.sector == "Government")
if sim.PARAMS.get("GOV_REVISED", False):
    # Balanced budget: every unit of public revenue ends as payroll transfer, purchase fund, investment fund, policy
    # money or input fund; the investment is also recorded as the regions' applied public money (bookkeeping, not a
    # second payment).
    _funds = sim.funds
    _gov_all = [f for f in sim.firms.values() if f.sector == "Government"]
    # These checks call settle_government_budget on made-up revenue; the state is restored at the end of the block
    _gov_attrs = ("total_balance", "revenue", "_transfer_current", "purchase_fund", "input_fund", "investment_fund",
                  "public_wage", "public_offer")
    _gov_state = {_f.id: {_a: getattr(_f, _a) for _a in _gov_attrs} for _f in _gov_all}
    _state_before = (_funds.external_public_funding, dict(_funds.gov_budget_diag))
    # Public investment in its base window (real_public_spending leaves it as the budget left it)
    _spend_saved = (_funds.gov_spending_months, _funds.gov_spending_base)
    _funds.gov_spending_months, _funds.gov_spending_base = defaultdict(list), {}
    _snap = lambda: (sum(f._transfer_current for f in _gov_all), sum(f.purchase_fund for f in _gov_all),
                     sum(f.investment_fund for f in _gov_all), sum(_funds.policy_money.values()),
                     sum(r.applied_flow for r in sim.regions.values()), sum(f.input_fund for f in _gov_all))
    _before = _snap()
    _ext_before = _funds.external_public_funding
    for _i, _rid in enumerate(sim.regions):
        _funds.pending_public_money[_rid]["equally"] += 10.0 + _i
    # money in = revenue put in + what GOV_EXTERNAL_FUNDING paid from outside the ACP
    _put = sum(10.0 + _i for _i in range(len(sim.regions)))
    _funds.settle_government_budget(sim.regions)
    _put += _funds.external_public_funding - _ext_before
    _d = [a - b for a, b in zip(_snap(), _before)]
    check(
        "Balanced government budget neither creates nor loses money",
        abs(sum(_d[:4]) + _d[5] - _put) < 1e-6 * _put and _d[0] > 0 and _d[5] > 0
        and abs(_d[4] - _d[2]) < 1e-6 * _put,
        f"in={_put:.4f}, out={sum(_d[:4]) + _d[5]:.4f} (payroll {_d[0]:.2f}, purchases {_d[1]:.2f}, "
        f"inputs {_d[5]:.2f}, investment {_d[2]:.2f}, policy {_d[3]:.2f}, recorded for regions {_d[4]:.2f})",
    )
    # GOV_SPENDING 'observed': with a budget far below the public spending, the payroll is its target and investment
    # its national ratio to the target, outside money paying the difference; with a budget far above it, nothing comes
    # from outside and the rest is invested. Money is conserved either way.
    _saved_spending = (sim.PARAMS.get("GOV_SPENDING", "budget"), _funds.investment_per_payroll)
    sim.PARAMS["GOV_SPENDING"] = "observed"
    _funds.investment_per_payroll = float(
        pd.read_csv("input/public_spending_2010.csv", sep=";").set_index("ratio").value["investment_per_payroll"])
    _obs, _ratio = [], _funds.investment_per_payroll
    _saved_public = (dict(getattr(_funds, "policy_money", {})),
                     {_rid: (dict(_r.applied_treasure), _r.applied_flow) for _rid, _r in sim.regions.items()})
    for _rev in (1e-6, 1e6):
        _before, _e0 = _snap(), _funds.external_public_funding
        for _rid in sim.regions:
            _funds.pending_public_money[_rid]["equally"] += _rev
        _funds.settle_government_budget(sim.regions)
        _in = _rev * len(sim.regions) + _funds.external_public_funding - _e0
        _d = [a - b for a, b in zip(_snap(), _before)]
        _v = [v for v in _funds.gov_budget_diag.values() if v["staff"] > 0]
        _obs.append(dict(
            conserved=abs(sum(_d[:4]) + _d[5] - _in) < 1e-6 * _in,
            payroll=max(abs(v["payroll"] / v["target"] - 1) for v in _v),
            invest=max(abs(v["investment"] - _funds.investment_per_payroll * v["target"]) / v["target"] for v in _v),
            invest_min=min(v["investment"] / v["target"] for v in _v), external=_funds.external_public_funding - _e0))
    sim.PARAMS["GOV_SPENDING"], _funds.investment_per_payroll = _saved_spending
    if hasattr(_funds, "policy_money"):
        _funds.policy_money.clear()
        _funds.policy_money.update(_saved_public[0])
    for _rid, (_t, _fl) in _saved_public[1].items():
        sim.regions[_rid].applied_treasure.clear()
        sim.regions[_rid].applied_treasure.update(_t)
        sim.regions[_rid].applied_flow = _fl
    check(
        "GOV_SPENDING 'observed': payroll at target, investment at its ratio to payroll, outside pays the rest; "
        "a large budget takes nothing from outside and invests the rest",
        all(_o["conserved"] for _o in _obs) and _obs[0]["payroll"] < 1e-9 and _obs[0]["invest"] < 1e-6
        and _obs[0]["external"] > 0 and _obs[1]["payroll"] < 1e-9 and _obs[1]["external"] == 0
        and _obs[1]["invest_min"] > _ratio,
        f"{_obs}",
    )
    # Public production inputs come from the input fund, never the start-up capital; unspent input money joins
    # the purchases, and what is spent counts as revenue (output at cost)
    _g = next(f for f in _gov_all if f.employees and f.inventory)
    _saved = (_g.total_balance, _g.input_fund, _g.purchase_fund, _g.revenue, dict(_g.input_inventory))
    _g.input_fund = 50.0
    _sector_map = defaultdict(list)
    for _f in sim.firms.values():
        _sector_map[_f.sector].append(_f)
    _g.buy_inputs(1e6, sim.regional_market, sim.firms, sim.seed, None, None, _sector_map)
    _res = (_g.total_balance - _saved[0], _g.input_fund, _g.input_cost, _g.purchase_fund - _saved[2],
            _g.revenue - _saved[3])
    _g.total_balance, _g.input_fund, _g.purchase_fund, _g.revenue = _saved[:4]
    _g.input_inventory.update(_saved[4])
    check(
        "Government buys its production inputs from the budget's input fund, not its capital",
        _res[0] == 0 and _res[1] == 0 and 0 < _res[2] and abs(_res[2] + _res[3] - 50.0) < 1e-6
        and abs(_res[4] - _res[2]) < 1e-9,
        f"capital change={_res[0]}, input cost={_res[2]:.3f}, to purchases={_res[3]:.3f}, revenue +{_res[4]:.3f}",
    )
    _gov_wage = [f.public_wage for f in _gov_all if f.employees]
    _priv = [f.wages_paid / f.num_employees for f in sim.firms.values()
             if f.sector != "Government" and f.num_employees > 0 and f.wages_paid > 0]
    check(
        "Public wage is set and positive for staffed Government firms",
        _gov_wage and min(_gov_wage) > 0,
        f"public wage range={min(_gov_wage, default=0):.3f}-{max(_gov_wage, default=0):.3f}, "
        f"private median={np.median(_priv) if _priv else 0:.3f}",
    )
    # GOV_WAGE_RULE 'premium': each municipality's target payroll is its municipal staff's share at private pay per
    # unit of wage weight times one plus the municipal premium, for the wage weight its Government firms employ, plus
    # the cost of its federal and state staff; the offer seen by job seekers is not the pay per worker
    _alpha = sim.PARAMS["PRODUCTIVITY_EXPONENT"]
    _bill, _heads, _quals = defaultdict(float), defaultdict(int), defaultdict(float)
    for _f in sim.firms.values():
        if _f.sector != "Government" and not _f.own_account and _f.num_employees > 0 and _f.wages_paid > 0:
            _bill[_f.region_id[:7]] += _f.wages_paid
            _heads[_f.region_id[:7]] += _f.num_employees
            _quals[_f.region_id[:7]] += _f.total_wage_weight(_alpha)
    _dev = []
    for _m, _v in _funds.gov_budget_diag.items():
        _gq = sum(_f.total_wage_weight(_alpha) for _f in _funds.mun_gov_firms[int(_m)])
        if not (_quals[_m] and _gq):
            continue
        _w_mun = _funds.gov_levels[_m]["municipal"] * (1 + sim.PARAMS["GOV_PREMIUM_MUNICIPAL"])
        _expect = _w_mun * _bill[_m] / _quals[_m] * _gq + _v["outside"]
        _dev.append(abs(_v["target"] / _expect - 1))
    _offers = [(_f.offer_wage(0.05, 1.0), _f.wage_base(0.05, 1.0)) for _f in _gov_all if _f.employees]
    if sim.PARAMS.get("GOV_WAGE_RULE") == "premium":
        check(
            "Public payroll: municipal staff at private pay per unit of wage weight, plus federal and state staff",
            _dev and max(_dev) < 1e-9,
            f"municipalities={len(_dev)}, max relative deviation={max(_dev, default=0):.2e}",
        )
        check(
            "Government ranks job posts on its offer, set apart from its pay per worker",
            _offers and all(_o > 0 for _o, _w in _offers) and any(abs(_o - _w) > 1e-9 for _o, _w in _offers),
            f"offer/pay pairs (first 3)={[(round(_o, 3), round(_w, 3)) for _o, _w in _offers[:3]]}",
        )
    # GOV_EXTERNAL_FUNDING: a municipality whose budget cannot pay its public payroll gets the shortfall from outside
    # the ACP only up to the non-municipal share of the cost; a purely municipal public sector gets nothing
    _mun = next(_m for _m, _v in _funds.gov_budget_diag.items() if _v["staff"] > 0)
    _saved_levels = _funds.gov_levels[_mun]
    _ext = []
    # GOV_EXTERNAL_FUNDING applies to GOV_SPENDING 'budget'
    _gs_saved = sim.PARAMS.get("GOV_SPENDING", "budget")
    sim.PARAMS["GOV_SPENDING"] = "budget"
    for _lv in ({"federal": 0.5, "estadual": 0.5, "municipal": 0.0}, {"federal": 0.0, "estadual": 0.0, "municipal": 1.0}):
        _funds.gov_levels[_mun] = _lv
        _e0 = _funds.external_public_funding
        _funds.pending_public_money[next(_r for _r in sim.regions if _r[:7] == _mun)]["equally"] += 1e-6
        _funds.settle_government_budget(sim.regions)
        _ext.append(_funds.external_public_funding - _e0)
    sim.PARAMS["GOV_SPENDING"] = _gs_saved
    _funds.gov_levels[_mun] = _saved_levels
    _saved_price = sim.avg_prices
    _saved_pay = {_f.id: _f.wages_paid for _f in sim.firms.values() if _f.sector != "Government"}
    # Once the reference private pay is fixed, the cost of federal and state staff is that reference times each
    # level's observed multiple times their share of the staff, whatever private pay and prices do afterwards
    _saved_gov_pay = (_funds.gov_pay, _funds.gov_pay_months, _funds.gov_pay_reference)
    _funds.gov_pay = {str(_r.cod_mun): {"federal": _r.federal, "estadual": _r.estadual}
                      for _r in pd.read_csv("input/gov_pay.csv", sep=";").itertuples()}
    _funds.gov_pay_months, _funds.gov_pay_reference = [], None
    _burn, _base = sim.PARAMS["GOV_PAY_BURN_IN"], sim.PARAMS["GOV_PAY_BASE_MONTHS"]
    _refs = [_funds.national_pay_reference(float(_i)) for _i in range(_burn + _base + 3)]
    _frozen = np.mean(range(_burn, _burn + _base))
    _nat = []
    for _scale in (1.0, 2.0):
        for _f in sim.firms.values():
            if _f.sector != "Government":
                _f.wages_paid = _saved_pay[_f.id] * _scale
        sim.avg_prices = _saved_price * _scale
        for _rid in sim.regions:
            _funds.pending_public_money[_rid]["equally"] += 1e-6
        _funds.settle_government_budget(sim.regions)
        _nat.append((sum(_v["outside"] or 0 for _v in _funds.gov_budget_diag.values()),
                     sum(_v["target"] for _v in _funds.gov_budget_diag.values())))
    _expected = _frozen * sum(_v["staff"] * sum(_funds.gov_levels[_m][_k] * _funds.gov_pay[_m][_k]
                                                for _k in ("federal", "estadual"))
                              for _m, _v in _funds.gov_budget_diag.items())
    _funds.gov_pay, _funds.gov_pay_months, _funds.gov_pay_reference = _saved_gov_pay
    for _f in sim.firms.values():
        if _f.sector != "Government":
            _f.wages_paid = _saved_pay[_f.id]
    sim.avg_prices = _saved_price
    check(
        "Federal and state staff at the observed multiple of a private pay reference fixed after the base months",
        _refs[:_burn + _base - 1] == [float(_i) for _i in range(_burn + _base - 1)]
        and all(_r == _frozen for _r in _refs[_burn + _base - 1:])
        and _nat[0][0] > 0 and abs(_nat[0][0] - _expected) < 1e-9 * _expected
        and abs(_nat[1][0] - _nat[0][0]) < 1e-9 * _nat[0][0] and _nat[1][1] > _nat[0][1],
        f"reference {_frozen:.1f}, outside cost {_nat[0][0]:.3f} -> {_nat[1][0]:.3f} (expected {_expected:.3f}), "
        f"payroll target "
        f"{_nat[0][1]:.3f} -> {_nat[1][1]:.3f}",
    )
    for _f in _gov_all:
        for _a, _val in _gov_state[_f.id].items():
            setattr(_f, _a, _val)
    _funds.external_public_funding, _funds.gov_budget_diag = _state_before[0], _state_before[1]
    _funds.gov_spending_months, _funds.gov_spending_base = _spend_saved
    if sim.PARAMS.get("GOV_EXTERNAL_FUNDING", False):
        check(
            "An underfunded public payroll is paid from outside the ACP only for federal and state staff",
            _ext[0] > 0 and _ext[1] == 0,
            f"external funding: non-municipal {_ext[0]:.4f}, municipal-only {_ext[1]:.4f}",
        )

# The price index averages the prices of the firms with staff, stocked out or not, own-account pools left out
_pi_saved = sim.stats.previous_month_price
_pi = sim.stats.update_price(sim.firms, mid_simulation_calculus=True)[0]
sim.stats.previous_month_price = _pi_saved
_pi_stf = [i.price for f in sim.firms.values() for i in f.inventory.values() if f.num_employees > 0 and not f.pool]
_gp = sim.stats.group_prices(sim.firms, {"Agriculture", "Mining", "Manufacturing"})
_gp_t = [i.price for f in sim.firms.values() for i in f.inventory.values()
         if f.num_employees > 0 and not f.pool and f.sector in ("Agriculture", "Mining", "Manufacturing")]
_gp_n = [i.price for f in sim.firms.values() for i in f.inventory.values()
         if f.num_employees > 0 and not f.pool and f.sector not in ("Agriculture", "Mining", "Manufacturing")]
check("Tradable and non-tradable average prices split the firms of the price index",
      abs(_gp[0] - (np.mean(_gp_t) if _gp_t else 0)) < 1e-12 and abs(_gp[1] - np.mean(_gp_n)) < 1e-12,
      f"tradable {_gp[0]:.4f} ({len(_gp_t)}), non-tradable {_gp[1]:.4f} ({len(_gp_n)})")
check(
    "Price index averages the staffed firms",
    abs(_pi - np.mean(_pi_stf)) < 1e-12,
    f"index {_pi:.4f} over {len(_pi_stf)} firms",
)


# Firm demography in stats.csv reconciles with the firm stock: entries - exits = change in the number of firms
from analysis.output import columns_for  # noqa: E402
import pandas as pd  # noqa: E402
_st = pd.read_csv(sim.output.stats_path, sep=";", header=None)
_st.columns = columns_for("stats", _st.shape[1])
_net = _st.firms_entered.iloc[1:].sum() - _st.firms_exited.iloc[1:].sum()
check(
    "Firm entries minus exits in stats.csv equal the change in the firm count",
    _net == _st.firms_count.iloc[-1] - _st.firms_count.iloc[0] and _st.firms_entered.sum() > 0
    and _st.firms_count.iloc[-1] == len(sim.firms),
    f"entered={_st.firms_entered.sum()}, exited={_st.firms_exited.sum()}, "
    f"count {_st.firms_count.iloc[0]} -> {_st.firms_count.iloc[-1]}, live={len(sim.firms)}",
)

# Money is created or destroyed only through the ledger channels (analysis/money.py). Every leak found by the
# 2026-09-29 money audit (#35-#42) showed up here as a drift of money_unexplained.
_unexplained = _st.money_unexplained.abs().max()
check(
    "The money stock changes only through the ledger channels (#35-#42)",
    _unexplained < 1e-6 * _st.money_total.max(),
    f"max |unexplained| = {_unexplained:.3g}, stock up to {_st.money_total.max():.3g}",
)

# Refused demand by buyer type (diagnostic) adds up to each firm's refused quantity; the stats columns cover
# households, government, inputs and exports (investment purchases are in firms_unmet_share only)
_by_ok = all(abs(sum(r[1] for r in f.demand_by_buyer.values()) - f.unmet_quantity) < 1e-9 * max(1, f.unmet_quantity)
             for f in sim.firms.values() if f.demand_by_buyer)
_b = ['household', 'government', 'input', 'external']
_d = _st[[f"demand_{b}" for b in _b]].sum(axis=1)
_u = _st[[f"unmet_{b}" for b in _b]].sum(axis=1)
check("Refused demand by buyer adds up to the firms' refused quantity, unmet within demand by buyer",
      _by_ok and all((_st[f"unmet_{b}"] <= _st[f"demand_{b}"] + 1e-9).all() for b in _b)
      and _st.demand_household.iloc[-1] > 0 and _st.demand_input.iloc[-1] > 0,
      f"per firm {_by_ok}; last month shares by buyer "
      f"{[round(_st[f'unmet_{b}'].iloc[-1] / max(_st[f'demand_{b}'].iloc[-1], 1e-12), 3) for b in _b]}")

# Matching diagnostic: the household refusals the same sector's leftover stock could cover are between 0 and the
# refusals themselves, after the household round and at month end
_cov = _st[['unmet_household_coverable', 'unmet_household_coverable_end']]
check("Coverable household refusals are between 0 and unmet_household",
      bool((_cov.values >= 0).all() and (_cov.values <= _st[['unmet_household']].values * (1 + 1e-9) + 1e-9).all()),
      f"last month coverable / refused {round(_st.unmet_household_coverable.iloc[-1] / max(_st.unmet_household.iloc[-1], 1e-12), 3)}")

# FPM hands out exactly what was collected. It divided by the sum of the *distinct* municipal FPM values, so
# municipalities in the same FPM band counted once: ARACAJU at 1 % (6 municipalities) got 4-5 % more than was
# collected from 2011 (#41)
if sim.PARAMS.get("GOV_REVISED", False) and sim.PARAMS["FPM_DISTRIBUTION"]:
    _saved_pending = sim.funds.pending_public_money
    sim.funds.pending_public_money = defaultdict(lambda: defaultdict(float))
    _pop_mun = defaultdict(int)
    for _rid, _p in sim.reg_pops.items():
        _pop_mun[_rid[:7]] += _p
    sim.funds.distribute_fpm(100.0, sim.regions, sim.reg_pops, _pop_mun, 2012)
    _paid = sum(d['fpm'] for d in sim.funds.pending_public_money.values())
    sim.funds.pending_public_money = _saved_pending
    check("FPM distributes exactly the amount collected (#41)", abs(_paid - 100.0) < 1e-9, f"paid {_paid:.6f} of 100")

# Rent comes out of savings once, and a family short of money with no bank deposits still consumes what is left after
# rent (#35, #36)
_fam = next((f for f in sim.families.values() if f.is_renting and not f.rent_voucher and not f.have_loan
             and not sim.central.wallet.get(f) and f.members), None)
if _fam is not None:
    _saved = (_fam.savings, _fam.permanent_income, {k: m.money for k, m in _fam.members.items()})
    _rent = _fam.house.rent_data[0]
    _fam.savings, _fam.permanent_income = 0.0, 4 * _rent
    for _i, _m in enumerate(_fam.members.values()):
        _m.money = 2 * _rent if _i == 0 else 0.0
    _p = dict(sim.PARAMS, PUBLIC_TRANSIT_COST=0, PRIVATE_TRANSIT_COST=0, CONSUMPTION_PROPENSITY=1.0)
    _c = _fam.decision_on_consumption(sim.central, sim.clock.year, sim.clock.months, _p, sim.regions)
    _kept = _fam.savings
    _fam.savings, _fam.permanent_income = _saved[0], _saved[1]
    for _k, _m in _fam.members.items():
        _m.money = _saved[2][_k]
    check("Consumption leaves the rent in savings and spends the rest (#35, #36)",
          abs(_c - _rent) < 1e-9 and abs(_kept - _rent) < 1e-9, f"rent {_rent:.4f}, consumed {_c:.4f}, kept {_kept:.4f}")

# A firm that loses its last worker has no wage bill. The last month's value used to stay in wages_paid and keep
# lowering its profit and firm tax.
_emptied = next(f for f in sim.firms.values() if f.sector != "Government" and f.employees)
_saved_staff, _saved_wp = dict(_emptied.employees), _emptied.wages_paid
_emptied.wages_paid = 123.0
_emptied.employees.clear()
_emptied.make_payment(sim.regions, 0.05, sim.PARAMS["PRODUCTIVITY_EXPONENT"], sim.PARAMS["TAX_LABOR"],
                      sim.PARAMS["RELEVANCE_UNEMPLOYMENT_SALARIES"])
_stale = _emptied.wages_paid
_emptied.employees.update(_saved_staff)
_emptied.wages_paid = _saved_wp
check(
    "A firm with no employees records no wage bill",
    _stale == 0,
    f"wages_paid={_stale}",
)

# Not exact: in a tight labour market Government refills a little slower than it loses staff. Without the fix
# it tends to zero.
check(
    "Government headcount does not collapse below its RAIS target",
    _gov_emp >= 0.75 * _gov_target,
    f"government employees={_gov_emp}, target={_gov_target:.0f}",
)

# ── sweep-safety guard ───────────────────────────────────────────────────────
# Sensitivity sweeps (main.py multiple_runs) override a per-run params dict that
# becomes sim.PARAMS; conf.PARAMS keeps its defaults. So any model code reading
# conf.PARAMS[...] silently ignores the swept value. This once voided an entire
# FUNDS_AVAILABILITY batch, which ran as N identical replications of the default.
# Read sim.PARAMS / self.params instead.
import pathlib
import re

_MODEL_DIRS = ["agents", "world", "markets", "analysis"]
_ALLOWED = {
    # Plotting reads it only as a fallback default, never as a swept value.
    "analysis/plotting/__init__.py",
}
_offenders = []
for _d in _MODEL_DIRS:
    for _f in pathlib.Path(_d).rglob("*.py"):
        _rel = _f.as_posix()
        if _rel in _ALLOWED:
            continue
        for _i, _line in enumerate(_f.read_text().splitlines(), 1):
            if re.search(r"\bconf\.PARAMS\s*\[", _line):
                _offenders.append(f"{_rel}:{_i}")

check(
    "No model code reads swept params from the conf.PARAMS module global",
    not _offenders,
    f"offenders={_offenders}",
)

# ── matched-seed guard ───────────────────────────────────────────────────────
# The exact-counterfactual design requires a treated run and its baseline to draw
# the same random numbers, so that the only difference between them is the policy.
# main.py hands one seed per replication to every configuration via PARAMS['SEED'];
# if the simulation stops honouring it, every difference silently picks up
# simulation noise and per-city effects lose power.
from simulation import resolve_seed  # noqa: E402

_p = dict(conf.PARAMS)
_p["SEED"] = 987654321
_resolved = [resolve_seed(dict(_p)) for _ in range(3)]
check(
    "PARAMS['SEED'] is honoured, so matched-seed differencing is exact",
    _resolved == [987654321] * 3,
    f"resolved={_resolved}",
)

_p.pop("SEED", None)
_free = [resolve_seed(dict(_p)) for _ in range(3)]
check(
    "Without an explicit seed, runs still vary under KEEP_RANDOM_SEED",
    len(set(_free)) == 3 if conf.RUN["KEEP_RANDOM_SEED"] else len(set(_free)) == 1,
    f"free={_free}",
)

# ── reproducibility guards ───────────────────────────────────────────────────
# A run must be reproducible from its seed. Three things break that: drawing from an
# unseeded global RNG, generating ids outside the seeded stream, and multithreaded
# BLAS reductions, whose summation order varies between processes.
_RNG_PAT = re.compile(r"\bnp\.random\.(?!RandomState|default_rng\((?!\)))"
                      r"|\bnumpy\.random\.(?!RandomState|default_rng\((?!\)))"
                      r"|(?<![.\w])random\.(random|randint|choice|sample|shuffle|uniform|gauss|normalvariate)"
                      r"|\buuid\.uuid[0-9]")
_rng_offenders = []
for _d in _MODEL_DIRS + ["."]:
    for _f in pathlib.Path(_d).glob("*.py") if _d == "." else pathlib.Path(_d).rglob("*.py"):
        _rel = _f.as_posix()
        if _rel.startswith("analysis/") and "planhab" not in _rel and "validation" not in _rel:
            pass
        if _rel.startswith("analysis/plotting") or "/emission_plots/" in _rel:
            continue
        if _rel.startswith("analysis/") and _rel not in ("analysis/stats.py", "analysis/output.py"):
            continue
        for _i, _line in enumerate(_f.read_text().splitlines(), 1):
            if _line.lstrip().startswith("#"):
                continue
            if _RNG_PAT.search(_line):
                _rng_offenders.append(f"{_rel}:{_i}")

check(
    "Model code draws only from the seeded RNG (no global np.random/random/uuid)",
    not _rng_offenders,
    f"offenders={_rng_offenders}",
)

check(
    "BLAS thread count pinned to 1 so float reductions are order-stable",
    all(os.environ.get(v) == "1" for v in
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")),
    "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1, "
    "or run through main.py which sets them",
)

# ── id generation vs. cached populations ─────────────────────────────────────
print("\n── Id generation ────────────────────────────────────────────────────")

_gen = sim.generator

check(
    "every id in the live population is unique across agents, houses, families, firms",
    len(set(sim.agents) | set(sim.houses) | set(sim.families) | set(sim.firms))
    == len(sim.agents) + len(sim.houses) + len(sim.families) + len(sim.firms),
    "an id shared by two objects makes lookup by id return the wrong one",
)

check(
    "house.owner_id resolves to a family that lists the house in owned_houses",
    all(h in sim.families[h.owner_id].owned_houses
        for h in sim.houses.values()
        if h.family_owner and h.owner_id in sim.families),
    "owner_id and owned_houses disagree, so owned_houses.remove(house) raises",
)

# A run that loads StoragedAgents gets a Generator whose counter starts at zero
# while the population already holds ids it would mint.
_gen_next = _gen._next_id
_cached = {'i%011d' % i for i in range(1, 51)}
_gen._next_id = 0
_gen.resume_ids(_cached)
_minted = {_gen.gen_id() for _ in range(20)}
check(
    "ids minted after loading a population do not collide with it",
    not (_minted & _cached),
    f"collisions={sorted(_minted & _cached)[:5]}",
)

_gen._next_id = 0
_gen.resume_ids({'0eaf0477-6be', 'f6611467-210'}, {})
check(
    "uuid-style and empty populations leave the counter alone",
    _gen._next_id == 0,
    f"_next_id={_gen._next_id}",
)
_gen._next_id = _gen_next

# ── QLI fiscal leg (defect #5) ───────────────────────────────────────────────
print("\n── QLI fiscal leg ───────────────────────────────────────────────────")

from collections import defaultdict  # noqa: E402
from agents.region import Region  # noqa: E402

_qli_params = dict(sim.PARAMS)
_qli_params.update({'QLI_GROWTH_RATE': 0.002, 'QLI_MAX': 1.0,
                    'QLI_GDP_NORM': 3.5, 'QLI_SPEND_NORM': 0.9})


def _delta(index, gdp_pc, spend_pc, w):
    """QLI increment for one month at weight w, off a bare Region."""
    r = Region.__new__(Region)
    r.index = index
    p = dict(_qli_params, QLI_TAX_WEIGHT=w)
    r.update_qli(gdp_pc, spend_pc, p)
    return r.index - index


# The whole point of QLI_TAX_WEIGHT is that the fiscal leg is a *designed arm*: at
# w = 0 the model must reproduce the GDP-only rule bit for bit whatever the spending
# is, so every pre-existing calibration and every batch baseline stays comparable.
_base = _delta(0.7, 4.0, 0.0, 0.0)
check(
    "at QLI_TAX_WEIGHT = 0 public spending cannot move QLI",
    _delta(0.7, 4.0, 99.0, 0.0) == _base and _delta(0.7, 4.0, 0.5, 0.0) == _base,
    "w=0 must be exactly the pre-defect-#5 GDP-only rule",
)

check(
    "the fiscal leg moves QLI once it is weighted in",
    _delta(0.7, 4.0, 2.0, 1.0) > _delta(0.7, 4.0, 0.2, 1.0),
    "two municipalities with equal GDP per capita must differ when spending differs; "
    "this is the place-based instrument Paper A otherwise lacks",
)

# Calibration identity: at spend_pc/gdp_pc == QLI_SPEND_NORM/QLI_GDP_NORM the two
# drivers coincide, so w does not shift the baseline. That is what makes the w = 1
# arm comparable with w = 0 rather than a different model.
_ratio = _qli_params['QLI_SPEND_NORM'] / _qli_params['QLI_GDP_NORM']
check(
    "at the calibrated spend/GDP ratio the two drivers coincide, so w is neutral",
    abs(_delta(0.7, 4.0, 4.0 * _ratio, 1.0) - _delta(0.7, 4.0, 0.0, 0.0)) < 1e-12,
    "QLI_SPEND_NORM = mean(spend_pc/gdp_pc) × QLI_GDP_NORM is what buys this",
)

# applied_treasure is a cumulative stock that is never reset, which is why it could
# not be used as the driver. The accumulator beside it must be a monthly FLOW.
_r = Region.__new__(Region)
_r.applied_treasure = defaultdict(int)
_r.update_applied_taxes(10.0, 'fpm')
_r.update_applied_taxes(5.0, 'equally')
_first = _r.take_applied_flow()
_r.update_applied_taxes(2.0, 'locally')
check(
    "public money applied is read as a monthly flow and cleared, not as a stock",
    _first == 15.0 and _r.take_applied_flow() == 2.0 and _r.take_applied_flow() == 0.0
    and _r.applied_treasure['fpm'] == 10.0,
    f"first={_first}, applied_treasure kept its cumulative meaning",
)

# Integration: the plumbing in Funds.invest_taxes must actually feed the driver. A
# leg fed by zeros would pass every unit test above and do nothing in a real run.
_spend_seen = [r.qli_spend_pc for r in sim.regions.values()]
_gdp_seen = [r.qli_gdp_pc for r in sim.regions.values()]
check(
    "the live run feeds both QLI drivers with non-zero per-capita flows",
    any(s > 0 for s in _spend_seen) and any(g > 0 for g in _gdp_seen),
    f"max spend_pc={max(_spend_seen, default=0):.4f}, "
    f"max gdp_pc={max(_gdp_seen, default=0):.4f}",
)

# Region instances are pickled into StoragedAgents, which carries no source hash, so
# a cache written before these attributes existed is unpickled without them.
check(
    "a Region unpickled from an older cache still has the new QLI attributes",
    all(hasattr(Region, a) for a in ('applied_flow', 'qli_gdp_pc', 'qli_spend_pc')),
    "class-level defaults are what keep pre-#5 .agents caches loadable",
)

check(
    "a failing job is abandoned rather than resubmitted for ever",
    isinstance(getattr(main, "MAX_JOB_ATTEMPTS", None), int)
    and main.MAX_JOB_ATTEMPTS >= 1
    and "MAX_JOB_ATTEMPTS" in inspect.getsource(main._run_jobs_parallel),
    "_run_jobs_parallel must cap per-job attempts, not just BrokenExecutor restarts",
)

# ── Trade with the rest of Brazil (#26, #27, #28) ────────────────────────────────────────────────────────────────
print("\n── Trade with the rest of Brazil ────────────────────────────────────")
import glob  # noqa: E402
import random  # noqa: E402
import pandas as pd  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from markets.goods import read_technical_matrix, RegionalMarket, External  # noqa: E402

# Local + imported inputs of every buying sector sum to the national coefficient, in every ACP. A transposed file
# (#26, Brasília) has these sums in its rows; NaN coefficients (#28, 8 small ACPs) break them.
_national = pd.read_csv('input/technical_matrix.csv').set_index('sector')
_bad = []
for _p in glob.glob('input/technical_matrices/*_matrix_io.json'):
    _acp = os.path.basename(_p)[:-len('_matrix_io.json')]
    _ll, _el, _le, _ee = read_technical_matrix(_acp)
    _sums = (_ll + _el).sum(axis=0) - _national.loc[_ll.index, _ll.columns].sum(axis=0)
    if _ll.isna().values.any() or _el.isna().values.any() or _sums.abs().max() > 1e-6:
        _bad.append(_acp)
check("every ACP matrix: local + imported inputs = national coefficients, no NaN", not _bad, f"{_bad[:5]}")

# Stub firms with ample stock, so the only limit is the money
class _StubFirm:
    def __init__(self, sector):
        self.sector, self.region_id, self.total_quantity, self.prices, self.sold = sector, 'r', 1e9, 1.0, 0.0

    def sale(self, amount, *args, **kwargs):
        self.sold += amount
        return 0.0


# Exports are split over every stocked firm of the sector by stock value, so nothing is refused while demand fits in
# that value. Stub firms sell at most their stock
class _StockedFirm(_StubFirm):
    def __init__(self, sector, quantity, price):
        super().__init__(sector)
        self.total_quantity, self.prices = quantity, price

    def sale(self, amount, *args, **kwargs):
        sold = min(amount, self.total_quantity * self.prices)
        self.sold += sold
        return amount - sold


_firms = {0: _StockedFirm('Agriculture', 1.0, 1.0), 1: _StockedFirm('Agriculture', 3.0, 2.0),
          2: _StockedFirm('Agriculture', 0.0, 1.0)}
# Own-account pools with no members: nothing is paid to them
_NO_POOLS = SimpleNamespace(payable=lambda sector: (None, 0.0))
_market = SimpleNamespace(technical_matrix=pd.DataFrame(index=['Agriculture']), pools=_NO_POOLS,
                          input_need=np.zeros(1))
_stub = SimpleNamespace(PARAMS=sim.PARAMS, firms=_firms, regional_market=_market, regions={}, ledger=defaultdict(float))
_ext = External(_stub, sim.PARAMS["TAXES_STRUCTURE"]["consumption_equal"])
_ext.export_demand = lambda: {'Agriculture': 6.0}
_ext.final_consumption()
check("Exports split by stock value over every stocked firm, none refused",
      abs(_firms[0].sold - 6 / 7) < 1e-12 and abs(_firms[1].sold - 36 / 7) < 1e-12 and _firms[2].sold == 0
      and abs(_ext.last_month['exports'] - 6.0) < 1e-12,
      f"{[f.sold for f in _firms.values()]}, exports {_ext.last_month['exports']}")

# HOUSEHOLD_RETRY: a household short-served by the firm it picked tries the rest of its sample, in its strategy's order
# (price, or distance); off, the rest goes back to savings
from agents.family import Family  # noqa: E402


class _ShelfFirm:
    def __init__(self, fid, price, quantity):
        self.id, self.address = fid, None
        self.inventory = {0: SimpleNamespace(price=price, quantity=quantity)}

    def sale(self, amount, *args, **kwargs):
        p = self.inventory[0]
        q = min(amount / p.price, p.quantity)
        p.quantity -= q
        return amount - q * p.price


def _retry_case(retry, by_price):
    firms = [_ShelfFirm('a', 1.0, 1.0), _ShelfFirm('b', 2.0, 10.0), _ShelfFirm('c', 3.0, 0.0), _ShelfFirm('d', 4.0, 10.0)]
    # Distance order a, c, d, b: by distance the retry skips c (no stock) and buys from d
    house = SimpleNamespace(address=None, _firm_distances={'a': 1.0, 'c': 2.0, 'd': 3.0, 'b': 4.0})
    fam = SimpleNamespace(savings=0.0, house=house, region_id=None, average_utility=0.0,
                          decision_on_consumption=lambda *a: 5.0)
    rm = SimpleNamespace(final_demand={'HouseholdConsumption': {'Trade': 1.0}}, household_no_stock=0.0,
                         household_unserved=0.0, household_import_share={}, monthly_hh_intended=defaultdict(float),
                         pools=_NO_POOLS)
    seed = SimpleNamespace(randint=lambda a, b: int(by_price), sample=None)
    Family.consume(fam, rm, seed, None, None, {}, dict(sim.PARAMS, SIZE_MARKET=5, HOUSEHOLD_RETRY=retry), 2010, 1,
                   False, {'Trade': firms})
    return [round(10 - f.inventory[0].quantity, 9) if f.id != 'a' else round(1 - f.inventory[0].quantity, 9)
            for f in firms if f.id != 'c'], fam.savings, rm.household_unserved


_cases = {(r, p): _retry_case(r, p) for r in (False, True) for p in (True, False)}
check("HOUSEHOLD_RETRY: short-served households buy the rest from the next stocked firm of their sample; off unchanged",
      _cases[(False, True)] == ([1.0, 0.0, 0.0], 4.0, 4.0) and _cases[(False, False)] == ([1.0, 0.0, 0.0], 4.0, 4.0)
      and _cases[(True, True)] == ([1.0, 2.0, 0.0], 0.0, 0.0) and _cases[(True, False)] == ([1.0, 0.0, 1.0], 0.0, 0.0),
      f"{_cases}")


# HOUSEHOLD_MARKET 'municipality': the Trade sample comes from the family's municipality; a family whose municipality
# has no stocked Trade firm buys from the whole ACP
def _hm_case(region):
    firms = [_ShelfFirm('a', 1.0, 10.0), _ShelfFirm('L', 3.0, 10.0)]
    house = SimpleNamespace(address=None, _firm_distances={'a': 1.0, 'L': 2.0})
    fam = SimpleNamespace(savings=0.0, house=house, region_id=region, average_utility=0.0,
                          decision_on_consumption=lambda *a: 3.0)
    rm = SimpleNamespace(final_demand={'HouseholdConsumption': {'Trade': 1.0}}, household_no_stock=0.0,
                         household_unserved=0.0, household_import_share={}, monthly_hh_intended=defaultdict(float),
                         pools=_NO_POOLS, local_missing=defaultdict(float))
    seed = SimpleNamespace(randint=lambda a, b: 1, sample=None)
    local = LocalFirms(list, {('Trade', '2222222'): [firms[1]]})
    local.sectors = {'Trade'}
    Family.consume(fam, rm, seed, None, None, {}, dict(sim.PARAMS, SIZE_MARKET=5), 2010, 1, False, {'Trade': firms},
                   local)
    return [round(10 - f.inventory[0].quantity, 9) for f in firms], dict(rm.local_missing)


from markets.goods import LocalFirms  # noqa: E402
_hm = (_hm_case('2222222001'), _hm_case('3333333001'))
check("HOUSEHOLD_MARKET 'municipality': local sample from the family's municipality, whole ACP when it has none, "
      "and that money recorded as missing in the family's municipality",
      _hm == (([0.0, 1.0], {}), ([3.0, 0.0], {('3333333', 'Trade'): 3.0})), f"{_hm}")

# HOUSEHOLD_MARKET 'distance': samples drawn without replacement by distance and municipality weight; the family buys
# from its sample
from markets.goods import distance_samples, DistanceSamples  # noqa: E402


def _ds_firm(fid, lon, region, price=1.0):
    f = _ShelfFirm(fid, price, 10.0)
    f.address, f.region_id = SimpleNamespace(x=lon, y=0.0), region
    return f


_ds_firms = [_ds_firm('near', 0.01, '1111111001'), _ds_firm('far', 0.5, '1111111002'),
             _ds_firm('other_mun', 0.01, '2222222001')]
_ds_fams = {i: SimpleNamespace(id=i, region_id='1111111001') for i in range(200)}
_ds_cent = {'1111111001': (0.0, 0.0)}


def _ds(size, beta, mu):
    return distance_samples(_ds_fams, _ds_cent, {'Trade': _ds_firms},
                            dict(SIZE_MARKET=size, HOUSEHOLD_LOCAL_SECTORS=['Trade'],
                                 HOUSEHOLD_DISTANCE_DECAY={'Trade': beta}, HOUSEHOLD_MUNICIPALITY_WEIGHT={'Trade': mu}),
                            np.random.RandomState(0))


_ds_a, _ds_b, _ds_c = _ds(1, 0.0, 50.0), _ds(1, 50.0, 0.0), _ds(3, 0.0, 0.0)
_ds_first = [v[0].id for v in _ds(1, 0.0, 0.0).values()]
_ds_far = _ds_first.count('far') / len(_ds_first)
check("HOUSEHOLD_MARKET 'distance': a large municipality weight samples the same-municipality firms, a large decay the "
      "nearest, no weights about uniform; samples have no repeats",
      {v[0].id for v in _ds_a.values()} == {'near', 'far'} and {v[0].id for v in _ds_b.values()} <= {'near', 'other_mun'}
      and all(sorted(f.id for f in v) == ['far', 'near', 'other_mun'] for v in _ds_c.values())
      and 0.2 < _ds_far < 0.47, f"{_ds_far}")
_ds_fam = SimpleNamespace(id=7, savings=0.0, house=SimpleNamespace(address=None, _firm_distances={}),
                          region_id='1111111001', average_utility=0.0, decision_on_consumption=lambda *a: 2.0)
_ds_rm = SimpleNamespace(final_demand={'HouseholdConsumption': {'Trade': 1.0}}, household_no_stock=0.0,
                         household_unserved=0.0, household_import_share={}, monthly_hh_intended=defaultdict(float),
                         pools=_NO_POOLS)
_ds_s = DistanceSamples({('Trade', 7): [_ds_firms[1]]})
_ds_s.sectors = {'Trade'}
Family.consume(_ds_fam, _ds_rm, SimpleNamespace(randint=lambda a, b: 1, sample=None), None, None, {},
               dict(sim.PARAMS, SIZE_MARKET=5), 2010, 1, False, {'Trade': _ds_firms}, None, _ds_s)
check("HOUSEHOLD_MARKET 'distance': the family buys from its own sample",
      [round(10 - f.inventory[0].quantity, 9) for f in _ds_firms] == [0.0, 2.0, 0.0],
      f"{[f.inventory[0].quantity for f in _ds_firms]}")

# FIRM_ENTRY 'unserved': unserved demand by (municipality, sector) is refused quantity times price plus household
# money sent outside; Government, Construction and pools left out. Entrants keep the ACP total of the RAIS draws and
# go where demand was unserved; with none, where the RAIS draws put them
import world.firms as _wf  # noqa: E402


def _uf(region, sector, unmet, price, pool=False):
    return SimpleNamespace(region_id=region, sector=sector, unmet_quantity=unmet, prices=price, pool=pool,
                           profit=1.0, num_employees=1)


_uf_firms = {1: _uf('1111111001', 'Trade', 2.0, 1.5), 2: _uf('1111111002', 'Trade', 1.0, 1.0),
             3: _uf('2222222001', 'Government', 5.0, 1.0), 4: _uf('2222222001', 'OtherServices', 0.0, 1.0),
             5: _uf('2222222001', 'Trade', 9.0, 1.0, pool=True)}
_uf_sim = SimpleNamespace(firms=_uf_firms, regional_market=SimpleNamespace(
    local_missing={('2222222', 'OtherServices'): 3.0, ('2222222', 'Construction'): 7.0}))
_ud = dict(_wf.unserved_demand(_uf_sim))
check("FIRM_ENTRY 'unserved': unserved demand = refused quantity x price + money sent outside, Government, "
      "Construction and pools out", _ud == {('1111111', 'Trade'): 4.0, ('2222222', 'OtherServices'): 3.0}, f"{_ud}")
_entered = []
_enter_saved = _wf.enter
_wf.enter = lambda s, region, sector=None: _entered.append((region.id[:7], sector))
try:
    _deltas = {1111111: 0.0, 2222222: 2.0 / sim.PARAMS['PERCENTAGE_ACTUAL_POP']}
    _uf_sim.PARAMS = dict(sim.PARAMS, FIRM_ENTRY='unserved')
    _uf_sim.mun_to_regions = {'1111111': ['1111111001', '1111111002'], '2222222': ['2222222001']}
    _uf_sim.regions = {r: SimpleNamespace(id=r) for rs in _uf_sim.mun_to_regions.values() for r in rs}
    _uf_sim.generator = SimpleNamespace(firm_data=SimpleNamespace(avg_monthly_deltas=_deltas))
    _uf_sim.seed_np = np.random.RandomState(0)
    _wf.firm_growth(_uf_sim)
    _with = list(_entered)
    _entered.clear()
    _uf_sim.firms = {k: f for k, f in _uf_firms.items() if k in (3, 4)}
    _uf_sim.regional_market.local_missing = {}
    _wf.firm_growth(_uf_sim)
    _none = list(_entered)
finally:
    _wf.enter = _enter_saved
check("FIRM_ENTRY 'unserved': the ACP total of RAIS entrants goes where demand was unserved; with none, where RAIS "
      "puts it", len(_with) == 2 and set(_with) <= {('1111111', 'Trade'), ('2222222', 'OtherServices')}
      and _none == [('2222222', None)] * 2, f"{_with}, {_none}")

# Tradable spending no local firm served (refused, or no stocked firm) is bought outside at 1 plus freight and counted
# as consumption; non-tradable spending refused goes back to savings
_sh_ext = External(SimpleNamespace(PARAMS=sim.PARAMS, ledger=defaultdict(float)), 0.0)
_sh_fam = SimpleNamespace(savings=0.0, house=SimpleNamespace(address=None, _firm_distances={'a': 1.0, 't': 1.0}),
                          region_id=None, average_utility=0.0, decision_on_consumption=lambda *a: 10.0)
_sh_rm = SimpleNamespace(final_demand={'HouseholdConsumption': {'Agriculture': 0.4, 'Manufacturing': 0.2, 'Trade': 0.4}},
                         household_no_stock=0.0, household_unserved=0.0, household_imports=0.0,
                         household_import_share={}, sim=SimpleNamespace(external=_sh_ext),
                         monthly_hh_intended=defaultdict(float), pools=_NO_POOLS)
_sh_cons = Family.consume(_sh_fam, _sh_rm, SimpleNamespace(randint=lambda a, b: 1), None, None, {},
                          dict(sim.PARAMS, SIZE_MARKET=5), 2010, 1, False,
                          {'Agriculture': [_ShelfFirm('a', 1.0, 2.0)], 'Trade': [_ShelfFirm('t', 1.0, 1.0)]})
# Government: with no stocked Manufacturing firm the whole purchase is imported and nothing stays in the fund
_ext = sim.external
_ext_saved = {k: v for k, v in vars(_ext).items() if isinstance(v, (int, float))}
_led_saved = sim.ledger['imports']
_manu = [f for f in sim.firms.values() if f.sector == 'Manufacturing']
_manu_q = [f.total_quantity for f in _manu]
for _f in _manu:
    _f.total_quantity = 0.0
_gf = next(f for f in sim.firms.values() if f.sector == 'Government')
_sh_tc = defaultdict(float)
_sh_rm_gov = SimpleNamespace(government_import_share={}, monthly_gov_intended=defaultdict(float), pools=_NO_POOLS)
_sh_left = _gf.spend_fund(type("S", (), {"firms": sim.firms, "seed": sim.seed, "regions": sim.regions,
                                         "external": _ext, "regional_market": _sh_rm_gov,
                                         "PARAMS": sim.PARAMS})(),
                          5.0, pd.Series({'Manufacturing': 1.0}), _sh_tc)
_sh_gov_imports = _ext.imports_month - _ext_saved['imports_month']
for _f, _q in zip(_manu, _manu_q):
    _f.total_quantity = _q
for _k, _v in _ext_saved.items():
    setattr(_ext, _k, _v)
sim.ledger['imports'] = _led_saved
check("Unserved tradable spending is imported (households and government); services go to savings",
      abs(_sh_ext.imports_month - 4.0) < 1e-12 and abs(_sh_rm.household_imports - 4.0) < 1e-12
      and abs(_sh_fam.savings - 3.0) < 1e-12 and abs(_sh_rm.household_unserved - 3.0) < 1e-12
      and abs(_sh_cons['Agriculture'] - 4.0) < 1e-12 and abs(_sh_cons['Manufacturing'] - 2.0) < 1e-12
      and abs(_sh_cons['Trade'] - 1.0) < 1e-12
      and _sh_left == 0.0 and abs(_sh_gov_imports - 5.0) < 1e-12 and abs(_sh_tc['Manufacturing'] - 5.0) < 1e-12,
      f"household imports {_sh_ext.imports_month}, savings {_sh_fam.savings}, consumption {dict(_sh_cons)}; "
      f"government left {_sh_left}, imports {_sh_gov_imports}")

# Households: the import share of a product goes to the rest of Brazil at once, the rest to the local firm, and all of
# it counts as consumption
_imp_ext = External(SimpleNamespace(PARAMS=sim.PARAMS, ledger=defaultdict(float)), 0.0)
_imp_firm = _ShelfFirm('a', 1.0, 100.0)
_imp_fam = SimpleNamespace(savings=0.0, house=SimpleNamespace(address=None, _firm_distances={'a': 1.0}), region_id=None,
                           average_utility=0.0, decision_on_consumption=lambda *a: 10.0)
_imp_rm = SimpleNamespace(final_demand={'HouseholdConsumption': {'Agriculture': 0.6, 'Trade': 0.4}},
                          household_no_stock=0.0, household_unserved=0.0, household_imports=0.0,
                          household_import_share={'Agriculture': 0.25}, sim=SimpleNamespace(external=_imp_ext),
                          monthly_hh_intended=defaultdict(float), pools=_NO_POOLS)
_imp_cons = Family.consume(_imp_fam, _imp_rm, SimpleNamespace(randint=lambda a, b: 1), None, None, {},
                           dict(sim.PARAMS, SIZE_MARKET=5), 2010, 1, False,
                           {'Agriculture': [_imp_firm], 'Trade': [_ShelfFirm('t', 1.0, 100.0)]})
check("Households buy the import share outside and count it as consumption; the rest is bought locally",
      abs(_imp_ext.imports_month - 1.5) < 1e-12 and abs(_imp_rm.household_imports - 1.5) < 1e-12
      and abs(100 - _imp_firm.inventory[0].quantity - 4.5) < 1e-12 and abs(_imp_cons['Agriculture'] - 6.0) < 1e-12
      and abs(_imp_ext.sim.ledger['imports'] + 1.5) < 1e-12,
      f"imports {_imp_ext.imports_month}, local sold {100 - _imp_firm.inventory[0].quantity}")

# No household demand for Real Estate (rent is paid in the rental market), the other shares rescaled in proportion
_hh_file = pd.read_csv('input/final_demand.csv').set_index('sector')['HouseholdConsumption']
_hh_off = sim.regional_market.final_demand['HouseholdConsumption']
_rest = _hh_file.drop('RealEstate')
check("Household demand: Real Estate share 0, others rescaled to sum 1",
      _hh_off['RealEstate'] == 0 and abs(_hh_off.sum() - 1) < 1e-12
      and np.allclose(_hh_off[_rest.index], _rest / _rest.sum()),
      f"{_hh_off.round(4).to_dict()}")

# Interregional trade: local + imported coefficients are the national ones split by the local share; households
# and government import 1 - share. The month-1 base: share = potential x min(output / demand, 1), exports = output -
# share x demand (none for Construction, Government); exports then = quantity x national growth x price ** (1 - sigma).
# Output is the firms' capacity (TRADE_BASE_OUTPUT 'firms')
_io_params = dict(sim.PARAMS, TRADE_BASE_OUTPUT='firms')
_io_rm = RegionalMarket(SimpleNamespace(PARAMS=_io_params, geo=sim.geo))
_io_sim = SimpleNamespace(PARAMS=_io_params, regional_market=_io_rm, firms=sim.firms, clock=sim.clock,
                          ledger=defaultdict(float), investment_rate=0.0, families={})
_io_ext = External(_io_sim, 0.0)
_nat = pd.read_csv('input/technical_matrix.csv').set_index('sector').loc[_io_rm._sector_order, _io_rm._sector_order]
_F = pd.Series(_io_params['TRADE_POTENTIAL'])[_io_rm._sector_order]
_io_split_ok = (np.allclose(_io_rm.technical_matrix + _io_rm.ext_local_matrix, _nat)
                and np.allclose(_io_rm.technical_matrix, _nat.mul(_F, axis=0))
                and all(abs(_io_rm.household_import_share[k] - (1 - _F[k])) < 1e-12 for k in _F.index)
                and _io_rm.government_import_share == _io_rm.household_import_share)
_cap_saved = {f.id: getattr(f, 'last_capacity', 0.0) for f in sim.firms.values()}
_io_sectors = defaultdict(list)
for _f in sim.firms.values():
    _f.last_capacity = 2.0
    _io_sectors[_f.sector].append(_f)
_io_rm.input_need[:] = 1.0
for _s in _io_rm._sector_order:
    _io_rm.monthly_hh_intended[_s] = 3.0
_io_rm.monthly_gov_intended['Trade'] = 4.0
_io_rm.monthly_fares = 5.0
_io_tab = _io_ext.trade_base()
_io_exp = {}
for _s in _io_rm._sector_order:
    _fs = _io_sectors.get(_s, [])
    _p = External.sector_price(_fs) if _fs else 1.0
    _q = 2.0 * len(_fs)
    _d = 1.0 + (3.0 + (4.0 if _s == 'Trade' else 0.0) + (5.0 if _s == 'Transport' else 0.0)) / _p
    _sh = _F[_s] if _s in ('Construction', 'Government') else _F[_s] * min(_q / _d, 1.0)
    _io_exp[_s] = (_sh, 0.0 if _s in ('Construction', 'Government') else _q - _sh * _d)
_io_base_ok = all(abs(_io_tab.loc[_s, 'local_share'] - v[0]) < 1e-12 and abs(_io_tab.loc[_s, 'exports'] - v[1]) < 1e-9
                  for _s, v in _io_exp.items())
_io_shares_ok = all(abs(_io_rm.household_import_share.get(_s, 0.0) - (1 - v[0])) < 1e-12 for _s, v in _io_exp.items())
# The rebased trade base: the same base with household spending and fares halved
_io_half = _io_ext.apply_trade_base(0.5, 'trade_base_test.csv')
_io_half_ok = True
for _s in _io_rm._sector_order:
    _fs = _io_sectors.get(_s, [])
    _p = External.sector_price(_fs) if _fs else 1.0
    _q = 2.0 * len(_fs)
    _d = 1.0 + (1.5 + (4.0 if _s == 'Trade' else 0.0) + (2.5 if _s == 'Transport' else 0.0)) / _p
    _sh = _F[_s] if _s in ('Construction', 'Government') else _F[_s] * min(_q / _d, 1.0)
    _ex = 0.0 if _s in ('Construction', 'Government') else _q - _sh * _d
    _io_half_ok &= abs(_io_half.loc[_s, 'local_share'] - _sh) < 1e-12 and abs(_io_half.loc[_s, 'exports'] - _ex) < 1e-9
_io_ext.apply_trade_base(1.0, 'trade_base_test.csv')
_io_ext.months = 5
_io_sigma = 0.5
_io_ext.sim.PARAMS = dict(_io_params, EXPORTS_PRICE_ELASTICITY=_io_sigma)
_io_dem = _io_ext.export_demand()
_io_dem_ok = all(abs(_io_dem.get(_s, 0.0) - (_io_exp[_s][1] * External.sector_price(_io_sectors[_s]) ** (1 - _io_sigma)
                                                if _io_exp[_s][1] > 0 and _io_sectors.get(_s) else 0.0)) < 1e-9
                 for _s in _io_rm._sector_order)
# TRADE_BASE_OUTPUT 'market': output = firms' capacity over 1 - the pool's part of a purchase (not Construction,
# Government), so the firms' part of the base demand equals their capacity
_io_pool_share = {'Manufacturing': 0.2, 'Trade': 0.1, 'Construction': 0.3}
_io_rm.pools = SimpleNamespace(payable=lambda sector: (object(), _io_pool_share.get(sector, 0.0)), producing=False)
_io_ext.sim.PARAMS = dict(_io_params, TRADE_BASE_OUTPUT='market')
_io_mkt = _io_ext.trade_base()
_io_mkt_ok = True
for _s in _io_rm._sector_order:
    _fs = _io_sectors.get(_s, [])
    _p = External.sector_price(_fs) if _fs else 1.0
    _fixed = _s in ('Construction', 'Government')
    _q = 2.0 * len(_fs) / (1.0 if _fixed else 1 - _io_pool_share.get(_s, 0.0))
    _d = 1.0 + (3.0 + (4.0 if _s == 'Trade' else 0.0) + (5.0 if _s == 'Transport' else 0.0)) / _p
    _sh = _F[_s] if _fixed else _F[_s] * min(_q / _d, 1.0)
    _ex = 0.0 if _fixed else _q - _sh * _d
    _io_mkt_ok &= (abs(_io_mkt.loc[_s, 'output'] - _q) < 1e-9 and abs(_io_mkt.loc[_s, 'local_share'] - _sh) < 1e-12
                   and abs(_io_mkt.loc[_s, 'exports'] - _ex) < 1e-9)
# Under OWN_ACCOUNT_POOL 'census' the pool's output is added instead
_io_pool_out = {'Manufacturing': 0.7, 'Trade': 0.4, 'Construction': 0.9}
_io_rm.pools = SimpleNamespace(payable=lambda sector: (object(), _io_pool_share.get(sector, 0.0)), producing=True,
                               output=lambda sector: _io_pool_out.get(sector, 0.0))
_io_cen = _io_ext.trade_base()
_io_cen_ok = all(abs(_io_cen.loc[_s, 'output'] - 2.0 * len(_io_sectors.get(_s, []))
                     - (0.0 if _s in ('Construction', 'Government') else _io_pool_out.get(_s, 0.0))) < 1e-9
                 for _s in _io_rm._sector_order)
_io_rm.pools = None
_io_ext.sim.PARAMS = _io_params
check("TRADE_BASE_OUTPUT 'market': trade-base output is the firms' capacity over 1 - the pool's part of a purchase",
      _io_mkt_ok, f"\n{_io_mkt.round(3).to_string()}")
check("TRADE_BASE_OUTPUT 'market' with OWN_ACCOUNT_POOL 'census': trade-base output is the firms' capacity plus the "
      "pool's output", _io_cen_ok, f"\n{_io_cen.round(3).to_string()}")
# EXPORTS_AFTER_DATA: the national index up to its last year; after it 'hold' keeps the last value and 'population'
# multiplies it by the growth of the area's target population since 1 January of the last year
import datetime  # noqa: E402
_ea = SimpleNamespace(national_gdp=pd.Series({2010: 1.0, 2011: 1.1, 2012: 1.2}),
                      sim=SimpleNamespace(PARAMS={'STARTING_DAY': datetime.date(2010, 1, 1)},
                                          pop_start={'A': 100.0, 'B': 50.0}, pop_growth={'A': 1.02, 'B': 1.0}))
_ea.national_index = lambda year: External.national_index(_ea, year)


def _ea_years(day):
    return (day - datetime.date(2010, 1, 1)).days / 365.25


_ea_pop = {y: 100.0 * 1.02 ** _ea_years(datetime.date(y, 1, 1)) + 50.0 for y in (2012, 2015)}
_ea_hold = [External.export_index(_ea, y) for y in (2011, 2012, 2015)]
_ea.sim.PARAMS['EXPORTS_AFTER_DATA'] = 'population'
_ea_pop_idx = [External.export_index(_ea, y) for y in (2011, 2012, 2015)]
check("EXPORTS_AFTER_DATA: 'hold' keeps the last national index, 'population' grows it with the area's target "
      "population after the last year",
      np.allclose(_ea_hold, [1.1, 1.2, 1.2])
      and np.allclose(_ea_pop_idx, [1.1, 1.2, 1.2 * _ea_pop[2015] / _ea_pop[2012]]) and _ea_pop_idx[2] > 1.2,
      f"hold {_ea_hold}, population {_ea_pop_idx}")
for _f in sim.firms.values():
    _f.last_capacity = _cap_saved[_f.id]
check("Interregional trade: national coefficients split by the local share; month-1 base sets shares and "
      "exports; exports at base quantity x price ** (1 - sigma)",
      _io_split_ok and _io_base_ok and _io_half_ok and _io_shares_ok and _io_dem_ok,
      f"split {_io_split_ok}, base {_io_base_ok}, shares {_io_shares_ok}, exports {_io_dem_ok}\n"
      f"{_io_tab.round(3).to_string()}")
# Government buys the import share outside, the rest locally, and records what it meant to spend
_gov_rm = SimpleNamespace(government_import_share={'Trade': 0.25}, monthly_gov_intended=defaultdict(float),
                          pools=_NO_POOLS)
_gov_ext = External(SimpleNamespace(PARAMS=sim.PARAMS, ledger=defaultdict(float)), 0.0)
_gov_tc = defaultdict(float)
_gov_shop = _ShelfFirm('t', 1.0, 4.0)
_gov_shop.sector, _gov_shop.total_quantity, _gov_shop.prices = 'Trade', 4.0, 1.0
_gov_left = next(f for f in sim.firms.values() if f.sector == 'Government').spend_fund(
    type("S", (), {"firms": {'t': _gov_shop}, "seed": sim.seed, "regions": sim.regions,
                   "external": _gov_ext, "regional_market": _gov_rm, "PARAMS": sim.PARAMS})(),
    8.0, pd.Series({'Trade': 1.0}), _gov_tc)
check("Government imports its share of each purchase",
      abs(_gov_ext.imports_month - 2.0) < 1e-12 and abs(_gov_rm.monthly_gov_intended['Trade'] - 8.0) < 1e-12
      and abs(_gov_tc['Trade'] - 6.0) < 1e-12 and abs(_gov_left - 2.0) < 1e-12,
      f"imports {_gov_ext.imports_month}, consumption {dict(_gov_tc)}, left {_gov_left}")

# ── Firm capital and demography (#21, #24). Last: these remove firms from the shared run ─────────────────────────
print("\n── Firm capital, entry and exit ─────────────────────────────────────")
from world.firms import fund_entrant, firm_exit  # noqa: E402

if sim.PARAMS["FIRM_CAPITAL_MONTHS"] > 0:
    _priv = [f for f in sim.firms.values() if f.sector != "Government"]
    _months = sum(f.total_balance for f in _priv) / max(sum(f.revenue for f in _priv), 1e-9)
    check(
        "Firm capital is months, not millennia, of revenue",
        _months < 120,
        f"private firm balances = {_months:.0f} months of this month's revenue (original sizing ~5,000)",
    )
    _gov_bal = sum(f.total_balance for f in sim.firms.values() if f.sector == "Government")
    _gov_pay = sum(f.wages_paid for f in sim.firms.values() if f.sector == "Government")
    check(
        "Government holds no start-up capital, only its budget in transit",
        _gov_bal <= 2 * _gov_pay + 1e-6,
        f"Government balances {_gov_bal:.2f} vs monthly payroll {_gov_pay:.2f}",
    )
    # An entrant's capital comes from owners outside the ACP, recorded in the ledger
    _bal = lambda: sum(f.total_balance for f in sim.firms.values())
    _before, _n, _unf, _led = _bal(), len(sim.firms), sim.firm_entry_unfunded, sim.ledger['firm_entry']
    _entered = [fund_entrant(sim, _r) for _r in list(sim.regions.values())[:20]]
    check(
        "Firm entry is funded from outside the ACP through the ledger",
        abs(_bal() - _before - (sim.ledger['firm_entry'] - _led)) < 1e-6 * max(_before, 1)
        and len(sim.firms) - _n + sim.firm_entry_unfunded - _unf == 20
        and all(e is None or e.sector != "Government" for e in _entered),
        f"balances {_before:.4f} -> {_bal():.4f}, entered {len(sim.firms) - _n}, "
        f"unfunded {sim.firm_entry_unfunded - _unf}",
    )

    # A builder recovers the land it bought from revenue before wages, so it can buy the next plot
    _b = next(f for f in sim.firms.values() if f.sector == "Construction" and f.employees)
    _saved_sched, _saved_rev = _b.land_schedule, _b.revenue
    _b.revenue = 1e3
    _b.land_schedule = None
    _w0 = _b.wage_base(0.05, sim.PARAMS["RELEVANCE_UNEMPLOYMENT_SALARIES"])
    _b.land_schedule = defaultdict(float, {_b.present: 12.0})
    _w1 = _b.wage_base(0.05, sim.PARAMS["RELEVANCE_UNEMPLOYMENT_SALARIES"])
    _ic = _b.input_cost
    _b.land_schedule, _b.revenue = _saved_sched, _saved_rev
    _share = type(_b).wage_shares['Construction']
    check(
        "A builder deducts this month's land recovery from its wage base, and not from input_cost",
        abs((_w0 - _w1) * _b.num_employees - 12.0 * _share) < 1e-9 and _ic == _b.input_cost,
        f"wage bill {_w0 * _b.num_employees:.3f} -> {_w1 * _b.num_employees:.3f}",
    )

if sim.PARAMS["FIRM_EXIT_MONTHS"] > 0:
    _exit_months = sim.PARAMS["FIRM_EXIT_MONTHS"]
    _cands = [f for f in sim.firms.values() if f.sector not in ("Government", "Construction") and f.employees]
    _broke = _cands[0]
    _idle = next(f for f in _cands[1:] if f.sector != _broke.sector
                 and sum(g.sector == f.sector for g in sim.firms.values()) > 1)
    _staff = list(_broke.employees.values())
    # Make them look like exits, and every structure that keeps firms hold them
    _broke.total_balance, _broke.months_insolvent = -2.0, _exit_months - 1
    _idle_heirs = [f for f in sim.firms.values() if f.sector == _idle.sector and f is not _idle]
    _heirs_before = sum(f.total_balance for f in _idle_heirs)
    for _a in list(_idle.employees.values()):
        _idle.employees.pop(_a.id)
        _a.firm_id = None
    _idle.amount_sold, _idle.months_idle, _idle.total_balance = 0, _exit_months - 1, 7.0
    _house = next(iter(sim.houses.values()))
    _house.distance_to_firm(_broke)
    sim.labor_market.available_postings = [_broke, _idle]
    _writeoff = sim.firm_exit_writeoff
    firm_exit(sim)
    _gone = [_broke, _idle]
    check(
        "An insolvent or idle firm exits into sim.firm_grave, with its date and reason",
        all(f.id not in sim.firms and sim.firm_grave.get(f.id) is f for f in _gone)
        and _broke.exit_reason == "insolvent" and _idle.exit_reason == "idle" and _broke.exit_date == sim.clock.days,
        f"reasons {_broke.exit_reason}/{_idle.exit_reason}",
    )
    check(
        "An exiting firm is removed from every structure that holds firms",
        all(a.firm_id is None for a in _staff) and not _broke.employees
        and not any(f.id in h._firm_distances for h in sim.houses.values() for f in _gone)
        and not any(f in _gone for f in sim.labor_market.available_postings)
        and not any(f in _gone for fs in sim.funds.mun_gov_firms.values() for f in fs),
        f"staff still attached: {sum(a.firm_id is not None for a in _staff)}",
    )
    check(
        "Exit conserves money: capital goes to the sector's firms, a negative balance is written off",
        abs(sum(f.total_balance for f in _idle_heirs) - _heirs_before - 7.0) < 1e-9
        and abs(sim.firm_exit_writeoff - _writeoff - 2.0) < 1e-9 and _idle.total_balance == 0,
        f"heirs +{sum(f.total_balance for f in _idle_heirs) - _heirs_before:.4f}, "
        f"written off {sim.firm_exit_writeoff - _writeoff:.4f}",
    )

# ── Money creation and unit-free statistics (#31-#33) ────────────────────────
print("\n── Money creation and unit-free statistics ──────────────────────────")
from types import SimpleNamespace  # noqa: E402
from markets.rentmarket import collect_rent  # noqa: E402
from world.demographics import birth  # noqa: E402

_baby = birth(sim)
sim.total_pop -= 1
check("A newborn holds no money (#31)", _baby.money == 0, f"money {_baby.money}")


class _RentFamily:
    def __init__(self, savings, deposit):
        self.savings, self.deposit, self.rent_voucher, self.received = savings, deposit, 0, 0.0
        self.members = {'m': None}

    def grab_savings(self, bank, y, m):
        s, self.savings, self.deposit = self.savings + self.deposit, 0, 0
        return s

    def update_balance(self, amount):
        self.received += amount


def _pay_rent(savings, deposit, rent=0.4):
    tenant, landlord, taxes = _RentFamily(savings, deposit), _RentFamily(0, 0), []
    house = SimpleNamespace(rent_data=[np.float64(rent)], family_id='t', owner_id='l', region_id='r')
    stub = SimpleNamespace(families={'t': tenant, 'l': landlord}, PARAMS={'TAX_LABOR': sim.PARAMS['TAX_LABOR']},
                           central=SimpleNamespace(wallet={tenant: True}), clock=sim.clock,
                           regions={'r': SimpleNamespace(collect_taxes=lambda a, k: taxes.append(a))})
    received = collect_rent([house], stub)
    return tenant.savings, landlord.received + sum(taxes), savings + deposit, received


_rent_ok = []
for _cash in (0.1, 0.3):
    _kept, _paid, _before, _received = _pay_rent(_cash, 5.0)
    _rent_ok.append(abs(_paid - 0.4) < 1e-9 and abs(_kept + _paid - _before) < 1e-9 and abs(_received - 0.4) < 1e-9)
check("Rent paid from bank deposits is paid in full, conserves money and is reported as received before tax (#32)",
      all(_rent_ok), f"{_rent_ok}")

_renters = [f for f in sim.families.values() if f.is_renting and f.get_permanent_income() > 0]
if len(_renters) > 20:
    _pi, _renters[0].permanent_income = _renters[0].permanent_income, 0
    _with = sim.stats.calculate_families_metrics(_renters)["rent_burden_decis"]
    _renters[0].permanent_income = _pi
    _without = sim.stats.calculate_families_metrics(_renters[1:])["rent_burden_decis"]
    check("Zero-income renters are left out of the rent-burden deciles (#33)", np.allclose(_with, _without),
          f"{_with} vs {_without}")

_f = next(f for f in sim.firms.values() if f.sector not in ("Government", "Construction") and f.employees)
_prod = _f.inventory[0]
_saved = (_prod.quantity, _prod.price, _f.amount_sold, _f.unmet_quantity, _f.total_balance, _f.revenue, _f.prices,
          _f.increase_production, _f.workers_needed)
_prod.quantity, _prod.price, _f.unmet_quantity = 2.0, 1.0, 0.0
_change = _f.sale(5.0, sim.regions, 0.0, _f.region_id, True) + _f.sale(4.0, sim.regions, 0.0, _f.region_id, True)
check("Firm.sale records the quantity it refuses for lack of stock (DEMAND_SIGNAL_UNMET)",
      abs(_change - 7.0) < 1e-12 and abs(_f.unmet_quantity - 7.0) < 1e-12, f"change {_change}, unmet {_f.unmet_quantity}")
_cap = _f.total_qualification(sim.PARAMS["PRODUCTIVITY_EXPONENT"]) / sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"]
_prod.quantity, _f.amount_sold, _f.unmet_quantity = 0.0, 0.0, 10 * _cap + 1
_signal = []
for _on in (False, True):
    _f.decision_on_prices_production(1, 0.1, np.random.RandomState(0), _prod.price,
                                     sim.PARAMS["PRODUCTIVITY_EXPONENT"], sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"],
                                     inventory_target_ratio=0.2, demand_signal_unmet=_on)
    _signal.append((_f.increase_production, _f.workers_needed))
check("Refused demand asks for more workers only with DEMAND_SIGNAL_UNMET on",
      _signal[0][0] is False and _signal[1][0] is True and _signal[1][1] > 1, f"{_signal}")
# PRICE_DEMAND_RESPONSE θ: refused demand raises the price by θ × refused share, above the markup cap, and blocks the
# month's fall; θ = 0 keeps the old rule (an above-average, well-stocked firm lowers its price)
_theta = []
for _t in (0.0, 0.5):
    _prod.quantity, _prod.price, _f.amount_sold, _f.unmet_quantity = 1e12, 1.2, 1.0, 3.0
    _f.decision_on_prices_production(1, 0.1, np.random.RandomState(1), 1.0,
                                     sim.PARAMS["PRODUCTIVITY_EXPONENT"], sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"],
                                     price_markup_cap=0.0875, price_demand_response=_t)
    _theta.append(_prod.price)
check("PRICE_DEMAND_RESPONSE: refused demand raises the price beyond the cap; off keeps the old fall",
      _theta[0] < 1.2 and abs(_theta[1] - 1.2 * (1 + 0.5 * 0.75)) < 1e-12, f"{_theta}")
# PRICE_REFUSAL_CAP: the refused-demand rise stops at avg x (1 + cap), and a price already above it does not rise
_rcap = []
for _start in (1.05, 1.2):
    _prod.quantity, _prod.price, _f.amount_sold, _f.unmet_quantity = 1e12, _start, 1.0, 3.0
    _f.decision_on_prices_production(1, 0.1, np.random.RandomState(1), 1.0,
                                     sim.PARAMS["PRODUCTIVITY_EXPONENT"], sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"],
                                     price_markup_cap=0.0875, price_demand_response=0.5, price_refusal_cap=True)
    _rcap.append(_prod.price)
check("PRICE_REFUSAL_CAP: refused demand raises the price up to avg x (1 + cap) only",
      abs(_rcap[0] - 1.0875) < 1e-12 and _rcap[1] == 1.2, f"{_rcap}")
# Tradables: an absolute ceiling below avg × (1 + cap) stops a low-inventory firm's rise at the ceiling
_parity = []
for _ceil in (None, 1.3):
    _prod.quantity, _prod.price, _f.amount_sold, _f.unmet_quantity = 0.0, 1.3, 1e6, 0.0
    _f.decision_on_prices_production(1, 0.1, np.random.RandomState(2), 1.25,
                                     sim.PARAMS["PRODUCTIVITY_EXPONENT"], sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"],
                                     price_markup_cap=0.0875, price_ceiling=_ceil)
    _parity.append(_prod.price)
check("Tradables: the import-parity ceiling caps the inventory-driven rise",
      1.3 < _parity[0] <= 1.25 * 1.0875 + 1e-12 and _parity[1] == 1.3, f"{_parity}")
# PRICE_ANCHOR: 'national' prices against P_imp whatever the local averages; 'average' against the firm's group. A
# well-stocked firm priced at 1.2, below a local average of 1.3, cuts only under 'national'
from agents.firm import import_price  # noqa: E402
_anchor_saved = sim.PARAMS.get("PRICE_ANCHOR", "average")
_anchor = {}
for _a in ("average", "national"):
    sim.PARAMS["PRICE_ANCHOR"] = _a
    _ref = sim.price_reference(False, 1.4, 1.3)
    _prod.quantity, _prod.price, _f.amount_sold, _f.unmet_quantity = 1e12, 1.2, 1.0, 0.0
    _f.decision_on_prices_production(1, 0.1, np.random.RandomState(3), _ref,
                                     sim.PARAMS["PRODUCTIVITY_EXPONENT"], sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"],
                                     price_markup_cap=0.0875)
    _anchor[_a] = (_ref, sim.price_reference(True, 1.4, 1.3), _prod.price)
sim.PARAMS["PRICE_ANCHOR"] = _anchor_saved
check("PRICE_ANCHOR: 'national' references P_imp and cuts a price above it; 'average' the group average, no cut below it",
      _anchor["average"] == (1.3, 1.4, 1.2) and _anchor["national"][:2] == (import_price(sim.PARAMS),) * 2
      and _anchor["national"][2] < 1.2, f"{_anchor}")
(_prod.quantity, _prod.price, _f.amount_sold, _f.unmet_quantity, _f.total_balance, _f.revenue, _f.prices,
 _f.increase_production, _f.workers_needed) = _saved

# IMPORT_PRICE 'exogenous': imported inputs cost 1 whatever local prices are, and buying them conserves money. One
# firm's column is set to import 0.1 per sector and buy nothing locally.
from analysis.money import money_stock_total  # noqa: E402
from agents.firm import import_price, import_parity  # noqa: E402
_rm = sim.regional_market
_ext_col = _rm._ext_local_np[_f.sector].copy()
_loc_col = _rm._tech_np[_f.sector].copy()
_rm._ext_local_np[_f.sector][:] = 0.1
_rm._tech_np[_f.sector][:] = 0.0
_old_ip = sim.PARAMS.get('IMPORT_PRICE', 'local')
sim.PARAMS['IMPORT_PRICE'] = 'exogenous'
_sector_map = defaultdict(list)
for _g in sim.firms.values():
    _sector_map[_g.sector].append(_g)
_desired = 3.0
_n = len(_rm._sector_order)
_buy = {}
for _mode, _unit in (('margins', 1.0),):
    for _s in _f.input_inventory:
        _f.input_inventory[_s] = 0.0
    _f.total_balance = 1e7
    _inv0, _stock0, _ledger0 = dict(_f.input_inventory), money_stock_total(sim), sum(sim.ledger.values())
    _imports0 = sim.external.imports_month
    _f.buy_inputs(_desired, _rm, sim.firms, sim.seed, None, None, _sector_map)
    _d_stock = money_stock_total(sim) - _stock0
    _d_ledger = sum(sim.ledger.values()) - _ledger0
    _imp = sim.external.imports_month - _imports0
    _buy[_mode] = (abs(_d_stock - _d_ledger) < 1e-6 and abs(_imp - _n * _desired * 0.1 * _unit) < 1e-9
                   and all(abs(_f.input_inventory[_s] - _inv0[_s] - _desired * 0.1) < 1e-9 for _s in _rm._sector_order),
                   round(_imp, 6), round(_d_stock - _d_ledger, 9))
check("IMPORT_PRICE 'exogenous': inputs bought outside cost 1, and buying them conserves money", _buy['margins'][0],
      f"{_buy}")
_rm._ext_local_np[_f.sector][:] = _ext_col
_rm._tech_np[_f.sector][:] = _loc_col
sim.PARAMS['IMPORT_PRICE'] = _old_ip
# Import price and the import-parity ceiling per tradable sector
_margins = pd.read_csv('input/transport_margins.csv', sep=';').set_index('sector')['margin']
check("Imports at 1, import parity at 1 + the product's transport margin",
      import_price(sim.PARAMS) == 1.0
      and import_parity(sim.PARAMS) == {s: 1 + float(_margins[s]) for s in sim.PARAMS['TRADABLE_SECTORS']}
      and 0 < _margins['Manufacturing'] < 0.05,
      f"{import_parity(sim.PARAMS)}")
# Participation: agents 17-69 active with the Census share for their sex, age group and municipality, from a draw they
# keep; unemployment counts the active and those in a job; start-up hiring reads the Census share of the active
# without a job
from world.participation import Participation
_pt = Participation(sim.mun_to_regions, 7)
_pf = pd.read_csv('input/participation_2010.csv', sep=';')
_pf = _pf[_pf.cod_mun.isin([int(m) for m in sim.mun_to_regions]) & (_pf['pop'] > 0)]
_pa = [a for a in sim.agents.values() if 16 < a.age < 70]
_pact = [_pt.is_active(a) for a in _pa]
_pexp = np.mean([_pt.rates[(a.region_id[:7], a.gender, _pt.groups[np.searchsorted(_pt.groups, a.age, 'right') - 1])]
                 for a in _pa])
_pold = next(a for a in sim.agents.values() if a.age >= 70)
_pstable = [_pt.is_active(a) for a in _pa] == _pact and Participation(sim.mun_to_regions, 7).draw(_pa[0]) == _pt.draw(_pa[0])
_pt_saved = sim.participation
sim.stats.participation = _pt
_pu = sim.stats.update_unemployment(sim.agents.values())
_pinit = _pt.unemployment
sim.stats.participation = sim.participation = _pt_saved
_pforce = [a for a, act in zip(_pa, _pact) if act or a.firm_id is not None]
_pu_exp = sum(1 for a in _pforce if a.firm_id is None) / len(_pforce)
check("Participation: active share matches the Census rates, draws stable, 70+ inactive, unemployment over the labour "
      "force, start-up at the Census rate of the active",
      abs(np.mean(_pact) - _pexp) < 0.03 and _pstable and not _pt.is_active(_pold) and np.isclose(_pu, _pu_exp)
      and np.isclose(_pinit, 1 - _pf.employed.sum() / _pf.active.sum()) and 0.02 < _pinit < 0.2,
      f"active {np.mean(_pact):.3f} vs {_pexp:.3f}, u {_pu:.3f} vs {_pu_exp:.3f}, start {_pinit:.3f}")
# PARTICIPATION_EDUCATION: same draws, shares by level that keep each municipality's sex x age group share under the
# Census level mix, more active at level 4 than at level 1, the plain rule where it is off
from world.own_account import level as _plevel
_pe = Participation(sim.mun_to_regions, 7, education=True)
_pemix = pd.read_csv('input/participation_education_2010.csv', sep=';')
_pemix = _pemix[_pemix.cod_mun.isin([int(m) for m in sim.mun_to_regions])]
_pekeep = []
for (_m, _g, _a), _r in _pe.rates.items():
    _c = _pemix[(_pemix.cod_mun == int(_m)) & (_pemix.gender == _g) & (_pemix.age_group == _a)]
    _rl = [_pe.by_level[(_m, _g, _a, _l)] for _l in _c.level]
    if _c['pop'].sum() > 0 and max(_rl) < 1:
        _pekeep.append(np.isclose(sum(_c['pop'].to_numpy() * _rl) / _c['pop'].sum(), _r))
_peact = [_pe.is_active(a) for a in _pa]
_pel = np.array([_plevel(a) for a in _pa])
_pe1, _pe4 = np.mean(np.array(_peact)[_pel == 1]), np.mean(np.array(_peact)[_pel == 4])
check("Participation by education: municipality shares kept under the Census level mix, level 4 more active than "
      "level 1, same draws, off as before",
      len(_pekeep) > 0 and all(_pekeep) and _pe4 > _pe1 + 0.05 and _pe.draw(_pa[0]) == _pt.draw(_pa[0])
      and _pt.by_level is None and abs(np.mean(_peact) - np.mean(_pact)) < 0.03,
      f"cells {sum(_pekeep)}/{len(_pekeep)}, level 1 {_pe1:.3f}, level 4 {_pe4:.3f}, all {np.mean(_peact):.3f} vs "
      f"{np.mean(_pact):.3f}")

# Programme funds: after the base months they follow the municipality's base real GDP times the national index, not
# its current GDP; FGTS and SBPE instalments leave the ACP, market ones stay in the bank, money conserved
_st = sim.stats
_st_saved = (_st.funds_months, _st.funds_base_sum, _st.funds_base, _st.national_gdp,
             _st.funds_burn_in, _st.funds_base_months, _st.last_gdp)
_st.funds_months, _st.funds_base_sum, _st.funds_base = 0, defaultdict(float), None
_st.national_gdp = pd.read_csv("input/national_real_gdp.csv", sep=";").set_index("year")["index"]
_st.funds_burn_in, _st.funds_base_months = 1, 2
_mun = next(iter(_st_saved[6]))
_st.last_gdp = defaultdict(float, {_mun: 10.0})
_before = []
for _ in range(3):
    _before.append(_st.funds_gdp(_mun, 2014))
    _st.update_funds_base(2011)
_st.last_gdp[_mun] = 99.0
_after = _st.funds_gdp(_mun, 2014)
_expect = 10.0 / _st.national_index(2011) * _st.national_index(2014)
(_st.funds_months, _st.funds_base_sum, _st.funds_base, _st.national_gdp, _st.funds_burn_in,
 _st.funds_base_months, _st.last_gdp) = _st_saved
check("Programme funds follow current GDP until the base is fixed, then base real GDP times the national index",
      all(v == 10.0 for v in _before) and abs(_after - _expect) < 1e-9, f"before {_before}, after {_after:.4f}")

from agents.bank import Loan  # noqa: E402
_bank = sim.central
_fam = next(f for f in sim.families.values() if f.house is not None)
_saved_loans, _saved_savings, _saved_have = _bank.loans, _fam.savings, _fam.have_loan
_paid = {}
for _flag in (True,):
    _bank.loans = defaultdict(list, {_fam.id: [Loan(12.0, 0.0, 12, _fam.house, loan_type="fgts", table_type="price"),
                                              Loan(12.0, 0.0, 12, _fam.house, loan_type="market", table_type="price")]})
    _fam.savings = 100.0
    _bal0, _stock0, _ledger0 = _bank.balance, money_stock_total(sim), sum(sim.ledger.values())
    _bank.collect_loan_payments(sim)
    _paid[_flag] = (_bank.balance - _bal0, money_stock_total(sim) - _stock0 - (sum(sim.ledger.values()) - _ledger0))
    _bank.balance = _bal0
    sim.ledger["fgts_sbpe_repaid"] = 0.0
_bank.loans, _fam.savings, _fam.have_loan = _saved_loans, _saved_savings, _saved_have
_bank.recompute_outstanding_market_loans()
check("FGTS instalments leave the ACP, market instalments stay in the bank, money conserved",
      abs(_paid[True][0] - 1.0) < 1e-9 and abs(_paid[True][1]) < 1e-9,
      f"bank balance change {_paid[True][0]:.4f}, unexplained {_paid[True][1]:.2e}")

# The bank: a deposit earns each month's rate net of tax, and settlement returns equity to its target with money
# conserved
import datetime as _dt  # noqa: E402
_bank = sim.central
_saved_bank = (_bank.wallet, _bank.balance, _bank.taxes, _bank.interest, _bank.equity_target, dict(sim.ledger))
_fam = next(iter(sim.families.values()))
_bank.wallet = defaultdict(list)
_stock0, _ledger0 = money_stock_total(sim), sum(sim.ledger.values())
_bank.deposit(_fam, 100.0, _dt.date(2011, 1, 1))
_fam.savings -= 100.0
_bank.equity_target = _bank.equity() - 5.0
_other = next(f for f in sim.families.values() if f is not _fam)
_bank.wallet[_other]
_rates = (0.01, -0.02)
for _r in _rates:
    _bank.interest = _r
    _bank.accrue_deposit_interest(_dt.date(2011, 2, 1))
_owed = _bank.sum_deposits(_fam)
_empty_kept = not _bank.wallet[_other]
_expect = 100.0 * (1 + 0.01 * (1 - _bank.tax_firm)) * (1 - 0.02)
_bank.settle_with_national_bank()
_eq_gap = _bank.equity() - _bank.equity_target
_paid = _bank.withdraw(_fam, 2011, 3)
_fam.savings += _paid
_cons = money_stock_total(sim) - _stock0 - (sum(sim.ledger.values()) - _ledger0)
_fam.savings -= _paid - 100.0
(_bank.wallet, _bank.balance, _bank.taxes, _bank.interest, _bank.equity_target), _ld = _saved_bank[:5], _saved_bank[5]
sim.ledger.clear()
sim.ledger.update(_ld)
check("Bank: deposits accrue monthly, withdrawal pays them, settlement restores equity, money conserved",
      _empty_kept and abs(_owed - _expect) < 1e-9 and abs(_paid - _expect) < 1e-9 and abs(_eq_gap) < 1e-9 and abs(_cons) < 1e-12 * max(1.0, _stock0),
      f"owed {_owed:.6f} vs {_expect:.6f}, paid {_paid:.6f}, equity gap {_eq_gap:.2e}, unexplained {_cons:.2e}")

# Wealth norm: a family above its liquid-wealth target also spends WEALTH_ADJUSTMENT of the excess, from its deposits
# if needed; below it, it cuts spending by the same share of the gap
_fam = next((f for f in sim.families.values() if (not f.is_renting or f.rent_voucher) and not f.have_loan
             and f.members), None)
if _fam is not None:
    _bank = sim.central
    _saved = (_fam.savings, _fam.permanent_income, {k: m.money for k, m in _fam.members.items()},
              list(_bank.wallet.get(_fam, [])), _bank.balance, _bank.taxes)
    _today = _dt.date(sim.clock.year, sim.clock.months, 1)

    def _norm_case(cash, deposits, burn_in=0):
        _fam.savings, _fam.permanent_income = 0.0, 10.0
        for _i, _m in enumerate(_fam.members.values()):
            _m.money = cash if _i == 0 else 0.0
        _bank.wallet.pop(_fam, None)
        if deposits:
            _bank.deposit(_fam, deposits, _today)
        _p = dict(sim.PARAMS, PUBLIC_TRANSIT_COST=0, PRIVATE_TRANSIT_COST=0, CONSUMPTION_PROPENSITY=1.0,
                  WEALTH_TARGET_MONTHS=6, WEALTH_ADJUSTMENT=1 / 24,
                  WEALTH_NORM_BURN_IN=burn_in)
        _c = _fam.decision_on_consumption(_bank, sim.clock.year, sim.clock.months, _p, sim.regions)
        _left = _fam.savings + _bank.sum_deposits(_fam)
        _bank.wallet.pop(_fam, None)
        return _c, _left

    _above = _norm_case(5.0, 200.0)
    _below_sym = _norm_case(30.0, 0.0)
    _burning = _norm_case(5.0, 200.0, burn_in=10 ** 6)
    _fam.savings, _fam.permanent_income = _saved[0], _saved[1]
    for _k, _m in _fam.members.items():
        _m.money = _saved[2][_k]
    if _saved[3]:
        _bank.wallet[_fam] = _saved[3]
    _bank.balance, _bank.taxes = _saved[4], _saved[5]
    _exp_above = 10.0 + (205.0 - 60.0) / 24
    check("Wealth norm: excess liquid wealth is spent at WEALTH_ADJUSTMENT, from deposits; below target spending is "
          "cut; no norm during the burn-in",
          abs(_above[0] - _exp_above) < 1e-9 and abs(_above[0] + _above[1] - 205.0) < 1e-9
          and abs(_below_sym[0] - (10.0 - 30.0 / 24)) < 1e-9 and abs(_burning[0] - 10.0) < 1e-9,
          f"above {_above}, below {_below_sym}, burn-in {_burning}")

# Initial money: agents aged 10+ hold WEALTH_TARGET_MONTHS of income per person times their draw over its
# mean, younger ones none
from types import SimpleNamespace as _NS  # noqa: E402
_mean_draw = np.exp(3 + 0.5 ** 2 / 2)
_ags = [_NS(age=30, money=_mean_draw), _NS(age=10, money=2 * _mean_draw), _NS(age=9, money=_mean_draw)]
_saved_months = sim.PARAMS["WEALTH_TARGET_MONTHS"]
sim.PARAMS["WEALTH_TARGET_MONTHS"] = 6
sim.generator.money_from_income(_ags, 1.5)
sim.PARAMS["WEALTH_TARGET_MONTHS"] = _saved_months
check("Initial money = months × income per person × draw / mean draw, none under 10",
      abs(_ags[0].money - 9.0) < 1e-9 and abs(_ags[1].money - 18.0) < 1e-9 and _ags[2].money == 0.0,
      f"{[a.money for a in _ags]}")

_alpha = sim.PARAMS["PRODUCTIVITY_EXPONENT"]

# The permanent-income window starts full of the initial permanent income
from agents.family import Family  # noqa: E402
_nf = Family("pi_start_test")
_nf.permanent_income = 5.0
_nf.start_permanent_income()
check("Permanent-income window full of the initial value",
      list(_nf.last_permanent_income) == [5.0] * _nf.last_permanent_window, f"{list(_nf.last_permanent_income)}")

# Sales plan: output tops the stock up to demand x (1 + ratio) within capacity and buys nothing when the
# stock covers it; workers above need are excess, and the labour market sheds them, at most half the staff
_plf = next(f for f in sim.firms.values() if f.sector not in ("Construction", "Government") and not f.pool
            and len(f.employees) > 8)
_div = sim.PARAMS["PRODUCTIVITY_MAGNITUDE_DIVISOR"]
_cap = _plf.capacity(_alpha, _div)
_saved_pl = (_plf.total_quantity, _plf.last_demand, _plf.total_balance, dict(_plf.input_inventory),
             _plf.amount_produced, _plf.amount_sold, _plf.unmet_quantity, dict(_plf.employees))
_stock0 = money_stock_total(sim)
_plf.total_quantity, _plf.last_demand = 2 * _cap, 0.5 * _cap
_q_full_stock = _plf.update_product_quantity(_alpha, _div, sim.regional_market, sim.firms, sim.seed, None, 0.2)
_spent = money_stock_total(sim) - _stock0
_plf.amount_sold, _plf.unmet_quantity = 0.3 * _cap, 0.1 * _cap
_plf.decision_on_prices_production(0.0, 0.1, sim.seed_np, sim.avg_prices, _alpha, _div, plan=0.2)
_need = 0.4 * _cap * 1.2
_exp_excess = int((_cap - _need) / (_cap / len(_plf.employees)))
_got_excess = _plf.workers_excess
_n0 = len(_plf.employees)
_lm_firms = {_plf.id: _plf}
_plf.increase_production, _plf.profit, _plf.months_unpaid, _plf.total_balance = False, 1.0, 0, 100.0
sim.labor_market.hire_fire(_lm_firms, 1.0, shed_excess=True)
_shed = _n0 - len(_plf.employees)
for _k, _e in _saved_pl[7].items():
    if _k not in _plf.employees:
        _plf.add_employee(_e)
(_plf.total_quantity, _plf.last_demand, _plf.total_balance, _inv, _plf.amount_produced, _plf.amount_sold,
 _plf.unmet_quantity) = _saved_pl[:7]
_plf.input_inventory.update(_inv)
check("Sales plan: no output and no purchase when the stock covers demand x (1 + ratio); excess workers "
      "above need; excess shed, at most half the staff",
      _q_full_stock == 0 and _plf.last_produced == 0 and abs(_spent) < 1e-9 and _got_excess == _exp_excess > 0
      and _shed == min(_exp_excess, max(1, _n0 // 2)),
      f"q {_q_full_stock}, spent {_spent}, excess {_got_excess} vs {_exp_excess}, shed {_shed}")

# SECTOR_SHARES 'ibge12': sectors that are the same CNAE sections in both classifications keep their RAIS share, the
# four regrouped ones keep their total; capacity is scaled by the sector factor, builders keep 1
from world.firms import set_sector_productivity, SECTOR_PRODUCTIVITY as _SP
_old = pd.read_csv('input/CONCURBs_SECTOR.csv', sep=';', decimal=',')
_old = _old.pivot(index='concurb_name', columns='sector', values='participation').fillna(0.0)
_old = _old.div(_old.sum(axis=1), axis=0)
_new = pd.read_csv('input/sector_shares_ibge12.csv', sep=';').pivot(index='concurb_name', columns='sector',
                                                                     values='participation').loc[_old.index]
_same = ['Agriculture', 'Mining', 'Manufacturing', 'Utilities', 'Construction', 'Transport', 'Financial', 'RealEstate']
_regrouped = ['Trade', 'Business', 'OtherServices', 'Government']
_saved_ss = sim.PARAMS['SECTOR_SHARES']
sim.PARAMS['SECTOR_SHARES'] = 'ibge12'
_gen_shares = sim.generator.sector_shares()
sim.PARAMS['SECTOR_SHARES'] = _saved_ss
_acp = sim.geo.processing_acps[0]
check("SECTOR_SHARES 'ibge12': shares sum to 1, unchanged sections keep their RAIS share, regrouped total kept, "
      "generator reads them",
      np.allclose(_new.sum(axis=1), 1, atol=1e-5) and np.allclose(_new[_same], _old[_same], atol=1e-5)
      and np.allclose(_new[_regrouped].sum(axis=1), _old[_regrouped].sum(axis=1), atol=1e-5)
      and np.isclose(_gen_shares['Business'], _new.loc[_acp, 'Business'] / _new.loc[_acp].sum()),
      f"max diff same {(_new[_same] - _old[_same]).abs().max().max():.2e}")
_fin = next(f for f in sim.firms.values() if f.employees and f.sector not in ('Construction', 'Government'))
_bld = next(f for f in sim.firms.values() if f.sector == 'Construction')
_sp_saved = (_fin.sector_productivity, _bld.sector_productivity)
_fin.sector_productivity = _bld.sector_productivity = 1.0
_cap0 = _fin.capacity(_alpha, _div)
_spe_saved = sim.PARAMS['SECTOR_PRODUCTIVITY_EDUCATION']
sim.PARAMS['SECTOR_PRODUCTIVITY_EDUCATION'] = 'off'
set_sector_productivity(sim, [_fin, _bld])
sim.PARAMS['SECTOR_PRODUCTIVITY_EDUCATION'] = _spe_saved
_ratio = _fin.capacity(_alpha, _div) / _cap0
_bld_factor = _bld.sector_productivity
_fin.sector_productivity, _bld.sector_productivity = _sp_saved
check("Sector productivity: capacity x sector factor, builders 1",
      np.isclose(_ratio, _SP[_fin.sector]) and _bld_factor == 1.0,
      f"{_fin.sector} ratio {_ratio} vs {_SP[_fin.sector]}, builder {_bld_factor}")
# SECTOR_PRODUCTIVITY_EDUCATION 'census': the factor m / m_s scales the file's productivity (builders' 1), pools keep
# theirs, and the employee-weighted mean of m_s x factor is m
from world.firms import education_factors
from world.education import YEARS as _YEARS
_ef = education_factors(sim.PARAMS)
_oa = pd.read_csv('input/own_account_2010.csv', sep=';')
_oa = _oa[(_oa.position == 'employee') & (_oa.sector != 'Unknown')]
_val = {l: np.mean([y ** sim.PARAMS['PRODUCTIVITY_EXPONENT'] for y in ys]) for l, ys in _YEARS.items()}
_oa = _oa.assign(q=_oa.level.map(_val) * _oa.persons)
_ms = _oa.groupby('sector').q.sum() / _oa.groupby('sector').persons.sum()
_m = _oa.q.sum() / _oa.persons.sum()
_pool = next((f for f in sim.firms.values() if getattr(f, 'pool', False)), None)
_saved_spe = sim.PARAMS.get('SECTOR_PRODUCTIVITY_EDUCATION', 'off')
_sp_saved = (_fin.sector_productivity, _bld.sector_productivity, _pool.sector_productivity if _pool else None)
sim.PARAMS['SECTOR_PRODUCTIVITY_EDUCATION'] = 'census'
sim._education_factors = None
set_sector_productivity(sim, [f for f in (_fin, _bld, _pool) if f is not None])
_spe_fin, _spe_bld = _fin.sector_productivity, _bld.sector_productivity
_spe_pool = _pool.sector_productivity if _pool else None
sim.PARAMS['SECTOR_PRODUCTIVITY_EDUCATION'] = _saved_spe
sim._education_factors = None
_fin.sector_productivity, _bld.sector_productivity = _sp_saved[:2]
if _pool:
    _pool.sector_productivity = _sp_saved[2]
check("SECTOR_PRODUCTIVITY_EDUCATION 'census': productivity x m / m_s, builders m / m_s, pools unchanged",
      np.isclose(_spe_fin, _SP[_fin.sector] * _m / _ms[_fin.sector])
      and np.isclose(_spe_bld, _m / _ms['Construction'])
      and (_pool is None or np.isclose(_spe_pool, 1.0 if _pool.sector == 'Construction' else _SP[_pool.sector]))
      and all(np.isclose(_ef[s], _m / _ms[s]) for s in _ms.index),
      f"{_fin.sector} {_spe_fin:.3f}, builder {_spe_bld:.3f}, pool {_spe_pool}")

# SECTOR_SHARES 'census': Census employee shares sum to 1 in every ACP, in the sectors of 'ibge12', the generator reads
# them
_cen = pd.read_csv('input/sector_shares_census.csv', sep=';').pivot(index='concurb_name', columns='sector',
                                                                     values='participation')
_saved_ss = sim.PARAMS['SECTOR_SHARES']
sim.PARAMS['SECTOR_SHARES'] = 'census'
_gen_cen = sim.generator.sector_shares()
sim.PARAMS['SECTOR_SHARES'] = _saved_ss
check("SECTOR_SHARES 'census': shares sum to 1, the sectors of 'ibge12', generator reads them",
      np.allclose(_cen.sum(axis=1), 1, atol=1e-5) and set(_cen.columns) == set(_new.columns)
      and np.isclose(_gen_cen['Construction'], _cen.loc[_acp, 'Construction'] / _cen.loc[_acp].sum()),
      f"sum range {_cen.sum(axis=1).min():.6f}-{_cen.sum(axis=1).max():.6f}, columns {sorted(_cen.columns)}")

# CONSTRUCTION_PLAN 'sales': a builder's planned demand is its goods sold plus the stock last month's houses used,
# without the money of house sales; its stock target adds its cheapest pending house; 'pipeline' reads amount_sold
from agents.firm import ConstructionFirm, plans_sales  # noqa: E402
_saved_cp = (ConstructionFirm.planned, _bld.amount_sold, _bld.house_sales, _bld.house_materials,
             _bld.last_house_materials, _bld.building, _bld.total_balance, _bld.revenue, _bld.input_cost,
             _bld.last_demand, _bld.unmet_quantity, _bld.demand_by_buyer)
_bld.amount_sold, _bld.house_sales, _bld.house_materials = 30.0, 0.0, 0.0
_bld.update_balance(500.0)
_bld.last_house_materials = 7.0
_bld.building = {0: {'cost': 40.0}, 1: {'cost': 25.0}}
ConstructionFirm.planned = False
_pipe = (_bld.goods_sold(), _bld.plan_reserve(), plans_sales(_bld))
ConstructionFirm.planned = True
_plan = (_bld.goods_sold(), _bld.plan_reserve(), plans_sales(_bld))
_bld.house_materials = 12.0
_bld.reset_amount_sold()
_rolled = (_bld.last_house_materials, _bld.house_materials, _bld.house_sales)
(ConstructionFirm.planned, _bld.amount_sold, _bld.house_sales, _bld.house_materials, _bld.last_house_materials,
 _bld.building, _bld.total_balance, _bld.revenue, _bld.input_cost, _bld.last_demand, _bld.unmet_quantity,
 _bld.demand_by_buyer) = _saved_cp
check("CONSTRUCTION_PLAN 'sales': builder demand = goods sold + last month's house stock, house money out, reserve = "
      "cheapest pending house; 'pipeline' unchanged",
      _pipe == (530.0, 0.0, False) and _plan == (37.0, 25.0, True) and _rolled == (12.0, 0.0, 0.0),
      f"pipeline {_pipe}, sales {_plan}, rolled {_rolled}")

# CONSTRUCTION_OFFER: 'month' offers this month's pay per worker; 'trailing' the mean pay per worker over the last
# offer_months months with staff, a month without pay counted as zero, this month's pay while there is no history
from agents.firm import Firm as _co_Firm  # noqa: E402
_co_saved = (ConstructionFirm.offer_months, _bld.pay_history, _bld.revenue, _bld.input_cost, _bld.employees,
             _co_Firm.make_payment)
_co_default = ConstructionFirm.offer_months == 0
_co_month = _bld.offer_wage(0.05, 0.0) == _bld.wage_base(0.05, 0.0)
ConstructionFirm.offer_months = 3
_bld.pay_history = None
_co_empty = _bld.offer_wage(0.05, 0.0) == _bld.wage_base(0.05, 0.0)
_co_Firm.make_payment = lambda self, *a, **k: None
_bld.employees = dict(_bld.employees) or {'placeholder': None}
_co_pays = []
for _co_rev, _co_inp in ((1000.0, 0.0), (1000.0, 1e12), (2000.0, 0.0), (3000.0, 0.0)):
    _bld.revenue, _bld.input_cost = _co_rev, _co_inp
    _bld.make_payment(sim.regions, 0.05, sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['TAX_LABOR'], 0.0)
    _co_pays.append(max(_bld.wage_base(0.05, 0.0), 0.0))
_co_hist = list(_bld.pay_history)
_co_offer = _bld.offer_wage(0.05, 0.0)
(ConstructionFirm.offer_months, _bld.pay_history, _bld.revenue, _bld.input_cost, _bld.employees,
 _co_Firm.make_payment) = _co_saved
check("CONSTRUCTION_OFFER: 'month' (default) offers this month's pay; 'trailing' the mean of the last 3 months' pay, "
      "an unpaid month as zero, this month's pay with no history",
      _co_default and _co_month and _co_empty and _co_pays[1] == 0.0 and _co_hist == _co_pays[-3:]
      and np.isclose(_co_offer, np.mean(_co_pays[-3:])) and _co_offer > 0,
      f"pays {_co_pays}, history {_co_hist}, offer {_co_offer}")

# CONSTRUCTION_PAY: 'month' (default) pays the labour share of this month's value added after land; 'trailing' the
# labour share of the mean value added of the last pay_months months, negative months included, at least zero
from collections import defaultdict as _cp_dd  # noqa: E402
_cp_saved = (ConstructionFirm.pay_months, _bld.value_added_history, _bld.revenue, _bld.input_cost, _bld.employees,
             _co_Firm.make_payment, _bld.cash_flow, _bld.monthly_planned_revenue, _bld.land_schedule,
             ConstructionFirm.offer_months)
_cp_default = ConstructionFirm.pay_months == 0
ConstructionFirm.offer_months = 0
_co_Firm.make_payment = lambda self, *a, **k: None
_bld.cash_flow, _bld.monthly_planned_revenue, _bld.land_schedule = _cp_dd(float), [], None
_bld.employees = dict(_bld.employees) or {'placeholder': None}
_bld.value_added_history = None
_bld.make_payment(sim.regions, 0.05, sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['TAX_LABOR'], 0.0)
_cp_off = _bld.value_added_history is None
ConstructionFirm.pay_months = 3
_cp_share = _co_Firm.wage_shares[_bld.sector] / max(_bld.num_employees, 1)
_cp_pays = []
for _cp_rev, _cp_inp in ((1000.0, 0.0), (1000.0, 4000.0), (2000.0, 0.0), (3000.0, 0.0)):
    _bld.revenue, _bld.input_cost = _cp_rev, _cp_inp
    _bld.make_payment(sim.regions, 0.05, sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['TAX_LABOR'], 0.0)
    _cp_pays.append(_bld.wage_base(0.05, 0.0))
_cp_hist = list(_bld.value_added_history)
(ConstructionFirm.pay_months, _bld.value_added_history, _bld.revenue, _bld.input_cost, _bld.employees,
 _co_Firm.make_payment, _bld.cash_flow, _bld.monthly_planned_revenue, _bld.land_schedule,
 ConstructionFirm.offer_months) = _cp_saved
check("CONSTRUCTION_PAY: 'month' (default) keeps no history; 'trailing' pays the labour share of the mean of the last "
      "3 months' value added, a negative month included, never below zero",
      _cp_default and _cp_off and _cp_hist == [-3000.0, 2000.0, 3000.0]
      and np.allclose(_cp_pays, [1000.0 * _cp_share, 0.0, 0.0, 2000.0 / 3 * _cp_share]),
      f"pays {_cp_pays}, history {_cp_hist}")

# Social transfers: per municipality round(b x A) RGPS to the oldest, BPC to those without RGPS (65+ first), Bolsa
# Família to the poorest families; what members receive equals the ledger inflow, and it enters permanent income
from world.social_transfers import SocialTransfers
_tr = SocialTransfers(sim.mun_to_regions, sim.PARAMS['REAIS_PER_MONEY_UNIT'])
_tr_money = {a.id: a.money for a in sim.agents.values()}
_tr_led = sim.ledger['social_transfers']
_tr_paid = _tr.pay(sim)
_tr_recv = sum(a.money - _tr_money[a.id] for a in sim.agents.values())
_tr_ok, _tr_detail = True, ''
for _mun in {a.family.region_id[:7] for a in sim.agents.values() if a.family is not None and a.family.region_id}:
    _ag = [a for a in sim.agents.values() if a.family is not None and a.family.region_id
           and a.family.region_id[:7] == _mun]
    _rate, _amt = _tr.rates[_mun]['rgps']
    _rn = round(_rate * len(_ag))
    if _rn:
        _age_n = sorted((a.age for a in _ag), reverse=True)[_rn - 1]
        if any(a.last_transfer < _amt - 1e-12 for a in _ag if a.age > _age_n):
            _tr_ok, _tr_detail = False, f'{_mun} RGPS not the oldest'
    _fams = {a.family.id: a.family for a in _ag}
    _prate, _pamt = _tr.rates[_mun]['pbf']
    _pn = round(_prate * len(_ag))
    _inc = sorted(SocialTransfers.family_income(f) for f in _fams.values())
    _got = [f for f in _fams.values() if sum(m.last_transfer for m in f.members.values()) >= _pamt - 1e-9]
    if _pn and _got and max(SocialTransfers.family_income(f) for f in sorted(
            _got, key=SocialTransfers.family_income)[:_pn]) > _inc[min(_pn, len(_inc)) - 1] + 1e-12:
        _tr_ok, _tr_detail = False, f'{_mun} Bolsa Família not the poorest'
_tr_fam = next(f for f in sim.families.values() if f.members)
_tr_member = next(iter(_tr_fam.members.values()))
_tr_deque, _tr_pi = list(_tr_fam.last_permanent_income), _tr_fam.permanent_income
_tr_member_t = _tr_member.last_transfer
_tr_member.last_transfer = 0.0
_tr_fam.update_permanent_income(sim.central, sim.central.interest)
_tr_pi0 = _tr_fam.last_permanent_income[-1]
_tr_fam.last_permanent_income.clear(); _tr_fam.last_permanent_income.extend(_tr_deque)
_tr_member.last_transfer = 2.5
_tr_fam.update_permanent_income(sim.central, sim.central.interest)
_tr_pi1 = _tr_fam.last_permanent_income[-1]
_tr_fam.last_permanent_income.clear(); _tr_fam.last_permanent_income.extend(_tr_deque)
_tr_fam.permanent_income = _tr_pi
for _a in sim.agents.values():
    _a.money = _tr_money[_a.id]
    _a.last_transfer = 0.0
_tr_ledger_ok = np.isclose(sim.ledger['social_transfers'] - _tr_led, _tr_paid) and np.isclose(_tr_recv, _tr_paid)
sim.ledger['social_transfers'] = _tr_led
check("Social transfers: RGPS to the oldest, Bolsa Família to the poorest families, paid = received = ledger, "
      "part of permanent income",
      _tr_ok and _tr_ledger_ok and _tr_paid > 0 and np.isclose(_tr_pi1 - _tr_pi0, 2.5),
      f"{_tr_detail} paid {_tr_paid:.3f} received {_tr_recv:.3f}, PI step {_tr_pi1 - _tr_pi0:.3f}")

# PENSIONS 'census': the pension programme takes each municipality's Census pensioners per resident and mean pension;
# BPC and Bolsa Família are unchanged
_pen = SocialTransfers(sim.mun_to_regions, sim.PARAMS['REAIS_PER_MONEY_UNIT'], 'census')
_pen_c = pd.read_csv('input/census_pensions_2010.csv', sep=';').set_index('cod_mun')
_pen_dev = [max(abs(_pen.rates[_m]['rgps'][0] - _pen_c.loc[int(_m), 'pensioners'] / _pen_c.loc[int(_m), 'pop']),
                abs(_pen.rates[_m]['rgps'][1] * sim.PARAMS['REAIS_PER_MONEY_UNIT']
                    - _pen_c.loc[int(_m), 'pension_val'] / _pen_c.loc[int(_m), 'pensioners']))
            for _m in _pen.rates if int(_m) in _pen_c.index and _pen_c.loc[int(_m), 'pensioners'] > 0]
check("PENSIONS 'census': Census pensioners per resident and mean pension; BPC and Bolsa Família unchanged",
      _pen_dev and max(_pen_dev) < 1e-9
      and all(_pen.rates[_m][k] == _tr.rates[_m][k] for _m in _pen.rates for k in ('bpc', 'pbf')),
      f"municipalities {len(_pen_dev)}, max deviation {max(_pen_dev, default=0):.2e}")

# Productivity level: the divisor makes the private staff's capacity value added (national input coefficients) equal
# the IBGE market value added per resident times the residents, net of own-account income, a month, in model money
from world.firms import set_productivity_level
_pl_saved = sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']
_pl_mode = sim.PARAMS.get('PRODUCTIVITY_VA', 'gross')
sim.PARAMS['PRODUCTIVITY_VA'] = 'gross'
_pl_div = set_productivity_level(sim)
_pl_va = pd.read_csv('input/municipal_va_2010.csv', sep=';').set_index('cod_mun')
_pl_res = [a for a in sim.agents.values() if a.family is not None and a.family.region_id
           and int(a.family.region_id[:7]) in _pl_va.index]
_pl_m = sorted({int(a.family.region_id[:7]) for a in _pl_res} | {int(m) for m in sim.mun_to_regions if int(m) in _pl_va.index})
_pl_target = (_pl_va.loc[_pl_m].va_market.sum() / _pl_va.loc[_pl_m, 'pop'].sum() * len(_pl_res) / 12
              / sim.PARAMS['REAIS_PER_MONEY_UNIT']) * (1 - sim.regional_market.pools.mixed_share)
_pl_vs = 1 - pd.read_csv('input/technical_matrix.csv').set_index('sector').sum(axis=0)
_pl_cap = sum(f.total_qualification(sim.PARAMS['PRODUCTIVITY_EXPONENT']) / _pl_div * f.sector_productivity
              * _pl_vs[f.sector] for f in sim.firms.values() if f.sector != 'Government' and not f.pool)
sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR'] = _pl_saved
check("Productivity level 'gross': capacity value added matches IBGE municipal VA net of own-account income",
      np.isclose(_pl_cap, _pl_target) and _pl_div > 0,
      f"divisor {_pl_div:.4f}, capacity VA {_pl_cap:.1f} vs {_pl_target:.1f}")

# PRODUCTIVITY_VA 'net': the value added of a unit of capacity is net of the consumption tax firms do not keep (with
# TAX_RATES 'data', the sector's tax on all its sales)
sim.PARAMS['PRODUCTIVITY_VA'] = 'net'
_pl_div_net = set_productivity_level(sim)
sim.PARAMS['PRODUCTIVITY_VA'] = _pl_mode
sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR'] = _pl_saved
from agents.firm import Firm as _pl_Firm
_pl_tax = (pd.Series(_pl_Firm.product_tax_sales) if _pl_Firm.product_tax_sales is not None
           else pd.Series(sim.PARAMS['TAX_CONSUMPTION'], index=_pl_vs.index))
_pl_cap_net = sum(f.total_qualification(sim.PARAMS['PRODUCTIVITY_EXPONENT']) / _pl_div_net * f.sector_productivity
                  * (_pl_vs[f.sector] - _pl_tax.get(f.sector, 0.0))
                  for f in sim.firms.values() if f.sector != 'Government' and not f.pool)
check("Productivity level 'net': capacity value added net of the consumption tax matches IBGE municipal VA",
      np.isclose(_pl_cap_net, _pl_target) and 0 < _pl_div_net < _pl_div,
      f"divisor {_pl_div_net:.4f} vs gross {_pl_div:.4f}, capacity VA {_pl_cap_net:.1f} vs {_pl_target:.1f}")

# Family wage: wage_paid is zeroed before the payroll, so a member without a job adds nothing while the paid staff add
# this month's wage
_fw_jobless = next((a for a in sim.agents.values() if a.firm_id is None and a.last_wage and a.family is not None), None)
_fw_firm = next(f for f in sim.firms.values() if f.sector != 'Government' and f.employees and f.revenue > f.input_cost)
_fw_saved = {a.id: a.wage_paid for a in sim.agents.values()}
for _a in sim.agents.values():
    _a.wage_paid = 0.0
_fw_firm.make_payment(sim.regions, sim.stats.global_unemployment_rate, sim.PARAMS['PRODUCTIVITY_EXPONENT'],
                      sim.PARAMS['TAX_LABOR'], sim.PARAMS['RELEVANCE_UNEMPLOYMENT_SALARIES'])
_fw_paid = all(e.wage_paid == e.last_wage > 0 for e in _fw_firm.employees.values())
_fw_zero = _fw_jobless is None or sum(m.wage_paid for m in _fw_jobless.family.members.values()
                                      if m.firm_id is None) == 0 and _fw_jobless.last_wage > 0
for _a in sim.agents.values():
    _a.wage_paid = _fw_saved[_a.id]
check("Family wage counts only this month's payroll",
      _fw_paid and _fw_zero, f"paid {_fw_paid}, jobless zero {_fw_zero}")

# Wage share: private firms pay the sector's national accounts share of value added, net of the own-account pool's
# share, whatever unemployment is; Government keeps its own rule
from agents.firm import Firm
_ws_firm = next(f for f in sim.firms.values() if f.sector not in ('Government', 'Construction') and not f.pool
                and f.employees and f.revenue > f.input_cost)
_ws_gov = next(f for f in sim.firms.values() if f.sector == 'Government' and f.employees)
_ws_r = sim.PARAMS['RELEVANCE_UNEMPLOYMENT_SALARIES']
_ws_tru = pd.read_csv('input/firm_income_2015.csv', sep=';').set_index('sector').wage_share.to_dict()
_ws_exp = sim.own_account.firm_wage_shares(_ws_tru)[_ws_firm.sector]
_ws_new = all(np.isclose(_ws_firm.wage_base(u, _ws_r) * _ws_firm.num_employees,
                         (_ws_firm.revenue - _ws_firm.input_cost) * _ws_exp) for u in (0.02, 0.3))
_ws_gov_same = np.isclose(_ws_gov.wage_base(0.02, _ws_r), _ws_gov.wage_base(0.3, _ws_r))
check("Wage share: the sector's share of value added net of own-account income at any unemployment; Government "
      "pays its budget's wage",
      _ws_new and _ws_exp < _ws_tru[_ws_firm.sector] + 1e-12 and _ws_gov_same,
      f"share {_ws_exp:.3f} (TRU {_ws_tru[_ws_firm.sector]:.3f}), gov same {_ws_gov_same}")

# Payout: every private firm ends at its buffer, the investment rate of what left goes to the
# investment fund and the rest out through money_profits_out; the fund is spent on FBCF products (imports through
# money_imports) and what finds no stock stays; an entrant's capital comes from outside (money_firm_entry), the
# incumbents untouched. The money stock moves exactly with the ledger throughout.
from analysis.money import money_stock_total
from world.firms import pay_out_national, fund_entrant, capital_need
_po_saved = (sim.investment_rate, sim.investment_fund, dict(sim.ledger))
_po_pe, _po_pd = sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']
sim.investment_rate, sim.investment_fund = 0.403, 0.0
_po_m0, _po_l0 = money_stock_total(sim), sum(sim.ledger.values())
_po_out0 = sim.ledger['profits_out']
pay_out_national(sim)
_po_paid = sim.profit_share_paid
_po_at_buffer = all((f.free_cash() if f.sector == 'Construction' else f.total_balance)
                    <= capital_need(sim, f.sector, f.capacity_value(_po_pe, _po_pd)) + 1e-9
                    for f in sim.firms.values() if f.sector != 'Government' and not f.pool)
_po_split = (np.isclose(sim.investment_fund, 0.403 * _po_paid)
             and np.isclose(_po_out0 - sim.ledger['profits_out'], 0.597 * _po_paid))
_po_cons1 = np.isclose(money_stock_total(sim) - _po_m0, sum(sim.ledger.values()) - _po_l0)
_po_fund = sim.investment_fund
_po_imp0 = sim.ledger['imports']
sim.regional_market.firm_investment()
_po_spent = sim.regional_market.monthly_investment
_po_cons2 = (np.isclose(_po_spent + sim.investment_fund, _po_fund)
             and np.isclose(money_stock_total(sim) - _po_m0, sum(sim.ledger.values()) - _po_l0))
_po_bal = {f.id: f.total_balance for f in sim.firms.values()}
_po_entry0 = sim.ledger['firm_entry']
_po_new = fund_entrant(sim, next(iter(sim.regions.values())))
_po_entry = (_po_new is not None and np.isclose(sim.ledger['firm_entry'] - _po_entry0, _po_new.total_balance)
             and all(sim.firms[i].total_balance == b for i, b in _po_bal.items())
             and np.isclose(money_stock_total(sim) - _po_m0, sum(sim.ledger.values()) - _po_l0))
if _po_new is not None:
    del sim.firms[_po_new.id]
sim.investment_rate, sim.investment_fund = _po_saved[:2]
check("Payout: firms end at their buffer, investment rate to the fund and the rest out, the fund spent "
      "on FBCF with stock and ledger in step, entrants funded from outside",
      _po_paid > 0 and _po_at_buffer and _po_split and _po_cons1 and _po_cons2 and _po_spent > 0 and _po_entry,
      f"paid {_po_paid:.2f}, buffer {_po_at_buffer}, split {_po_split}, ledger {_po_cons1}/{_po_cons2}, "
      f"spent {_po_spent:.2f} of {_po_fund:.2f}, imports {_po_imp0 - sim.ledger['imports']:.2f}, entry {_po_entry}")

# UNSTAFFED_BUFFER: an unstaffed entrant keeps its capital through the payout; off, the payout takes all of it
_ub_saved = (sim.PARAMS.get('UNSTAFFED_BUFFER', False), sim.investment_fund, dict(sim.ledger),
             {f.id: f.total_balance for f in sim.firms.values()})
_ub_kept = {}
for _ub_on in (True, False):
    sim.PARAMS['UNSTAFFED_BUFFER'] = _ub_on
    _ub_new = fund_entrant(sim, next(iter(sim.regions.values())), 'Trade')
    _ub_cap = _ub_new.total_balance if _ub_new is not None else 0.0
    pay_out_national(sim)
    _ub_kept[_ub_on] = (_ub_cap, _ub_new.total_balance if _ub_new is not None else None)
    if _ub_new is not None:
        del sim.firms[_ub_new.id]
sim.PARAMS['UNSTAFFED_BUFFER'], sim.investment_fund = _ub_saved[:2]
sim.ledger.clear()
sim.ledger.update(_ub_saved[2])
for _ub_id, _ub_b in _ub_saved[3].items():
    sim.firms[_ub_id].total_balance = _ub_b
check("UNSTAFFED_BUFFER: an unstaffed entrant keeps its capital through the payout; off, it is paid out",
      _ub_kept[True][0] > 0 and np.isclose(_ub_kept[True][1], _ub_kept[True][0]) and _ub_kept[False][1] == 0.0,
      f"{_ub_kept}")

# Public headcount: the residence-based Census file, restricted to the run's municipalities
_gh_saved = sim.PARAMS.get('GOV_HEADCOUNT', 'pnad')
sim.PARAMS['GOV_HEADCOUNT'] = 'census'
_gh_census = sim.labor_market.process_gov_employees_year()
sim.PARAMS['GOV_HEADCOUNT'] = _gh_saved
_gh_file = pd.read_csv('input/gov_headcount_census.csv')
_gh_muns = {int(str(c)[:6]) for c in sim.geo.mun_codes}
_gh_ok = (set(_gh_census.codemun) <= _gh_muns
          and np.isclose(_gh_census[_gh_census.ano == 2010].qtde_vinc_ativos.sum(),
                         _gh_file[_gh_file.codemun.isin(_gh_muns) & (_gh_file.ano == 2010)].qtde_vinc_ativos.sum())
          and _gh_census[_gh_census.ano == 2010].qtde_vinc_ativos.sum() > 0)
check("Public headcount reads the Census file for the run's municipalities", _gh_ok,
      f"2010 census {_gh_census[_gh_census.ano == 2010].qtde_vinc_ativos.sum():.0f}")

# GOV_HEADCOUNT 'pnad': the state-ratio file, same municipalities and RAIS path, a different 2010 level
sim.PARAMS['GOV_HEADCOUNT'] = 'pnad'
_gh_pnad = sim.labor_market.process_gov_employees_year()
sim.PARAMS['GOV_HEADCOUNT'] = _gh_saved
_gh_p10 = _gh_pnad[_gh_pnad.ano == 2010].set_index('codemun').qtde_vinc_ativos
_gh_c10 = _gh_census[_gh_census.ano == 2010].set_index('codemun').qtde_vinc_ativos
_gh_growth = lambda d: d.groupby('ano').qtde_vinc_ativos.sum()
check("GOV_HEADCOUNT 'pnad' reads its file for the same municipalities with the same growth path",
      set(_gh_pnad.codemun) == set(_gh_census.codemun) and _gh_p10.sum() > 0 and not np.isclose(_gh_p10.sum(), _gh_c10.sum())
      and np.allclose(_gh_growth(_gh_pnad) / _gh_p10.sum(), _gh_growth(_gh_census) / _gh_c10.sum(), rtol=1e-3),
      f"2010 pnad {_gh_p10.sum():.0f} vs census {_gh_c10.sum():.0f}")


# Education: levels drawn per agent for its age group match the Census mix of the run's municipalities at
# 18-69; under 25 the final level is held from the school completion ages; immigrants keep it, newborns draw it
from world.education import Education, attained, YEARS
_ed = Education(sim.geo.mun_codes, np.random.RandomState(3))
_ed_ad = [a for a in sim.agents.values() if 18 <= a.age < 70]
_ed_lv = pd.Series([_ed.draw_level(str(a.region_id), a.age) for a in _ed_ad for _ in range(5)]).value_counts(normalize=True)
_ed_c = pd.read_csv('input/education_age_2010.csv', sep=';')
_ed_c = _ed_c[_ed_c.cod_mun.isin([int(m) for m in sim.geo.mun_codes]) & _ed_c.age_group.between(18, 60)]
_ed_c = _ed_c.groupby('level')['pop'].sum() / _ed_c['pop'].sum()
_ed_mix = all(abs(_ed_lv.get(l, 0) - _ed_c[l]) < 0.04 for l in YEARS)
_ed_ramp = (attained(15, 10) == 2 and attained(15, 16) == 8 and attained(15, 19) == 11 and attained(15, 22) == 15
            and attained(6, 30) == 6 and attained(2, 18) == 2)
_ed_gen = sim.generator.education
sim.generator.education = _ed
_ed_mother = next(a for a in sim.agents.values() if a.gender.lower() == 'female' and 18 <= a.age < 45)
_ed_baby = birth(sim, _ed_mother)
_ed_targets = {_a.id: _a.target for _a in sim.agents.values()}
for _a in sim.agents.values():
    _a.target = 13
_ed_clone = sim.generator.create_random_agents(1)
sim.generator.education = _ed_gen
for _a in sim.agents.values():
    _a.target = _ed_targets[_a.id]
check("Education: 18-69 level mix within 0.04 of the Census, school-age ramp, newborn and immigrant targets",
      _ed_mix and _ed_ramp and _ed_baby.target in sum(YEARS.values(), []) and _ed_baby.qualification <= 2
      and all(a.target == 13 for a in _ed_clone.values()),
      f"model {_ed_lv.sort_index().round(3).tolist()}, census {_ed_c.round(3).tolist()}, ramp {_ed_ramp}")

# Gender labels: a generated man takes male mortality and no fertility and newborns are labelled as generated
import world.demographics as _dm
_gl_man = next(a for a in sim.agents.values() if a.gender == 'male' and 20 <= a.age < 40)
_gl_woman = next(a for a in sim.agents.values() if a.gender == 'female' and 20 <= a.age < 40)
_gl_die, _gl_preg = _dm.die, _dm.pregnant
_gl_out = {}
for _gl in ['lower']:
    _gl_dead, _gl_mothers = [], []
    _dm.die = lambda s, a: _gl_dead.append(a.id)
    _dm.pregnant = lambda s, a, p: _gl_mothers.append(a.id)
    _gl_keep = [(a, a.age, a.qualification, a.p_marriage) for a in (_gl_man, _gl_woman)]
    _dm.check_demographics(sim, {30: [_gl_man, _gl_woman]}, 2010, {31: {'2010': 1.0}}, {31: {'2010': 0.0}},
                           {31: {'2010': 1.0}})
    for _a, _age, _q, _pm in _gl_keep:
        _a.age, _a.qualification, _a.p_marriage = _age, _q, _pm
    _gl_out[_gl] = (_gl_dead, _gl_mothers, _dm.birth(sim, _gl_woman).gender.islower())
_dm.die, _dm.pregnant = _gl_die, _gl_preg
check("Gender labels: generated men take male mortality, no fertility, lowercase newborns",
      _gl_out['lower'] == ([_gl_man.id], [_gl_woman.id], True), f"{_gl_out}")

# Immigration: a municipality's immigrants are offered only its vacant houses and its excess is removed from its
# residents
import world.population as _pp
_im_pops = sim.mun_pops
_im_target = (sim.pop_start, sim.pop_growth)
_im_m = min(_im_pops, key=_im_pops.get)
_im_rm = sim.housing.rental.rental_market
_im_offered = []
sim.housing.rental.rental_market = lambda fams, s, to_rent=None: _im_offered.append(
    None if to_rent is None else {h.region_id[:7] for h in to_rent})
_im_out = {}
for _im_mode, _im_delta in (('municipal', 120), ('municipal', -5)):
    sim.pop_start, sim.pop_growth = {_im_m: _im_pops[_im_m] + _im_delta}, {_im_m: 1.0}
    sim.mun_pops = defaultdict(int, {_im_m: _im_pops[_im_m]})
    _im_before = {i: a.family.region_id[:7] for i, a in sim.agents.items()}
    _pp.immigration(sim)
    _im_gone = [m for i, m in _im_before.items() if i not in sim.agents]
    _im_out[(_im_mode, _im_delta)] = (_im_offered.pop() if _im_offered else 'none', len(_im_gone),
                                      set(_im_gone) <= {_im_m})
    _im_pops[_im_m] = sim.mun_pops[_im_m]
sim.housing.rental.rental_market = _im_rm
sim.mun_pops = _im_pops
sim.pop_start, sim.pop_growth = _im_target
check("Immigration offers immigrants the municipality's vacant houses only and removes its excess from its residents",
      _im_out[('municipal', 120)][0] in (set(), {_im_m})
      and _im_out[('municipal', -5)][1] >= 5 and _im_out[('municipal', -5)][2], f"{_im_m}: {_im_out}")

# Population target: the start population grown at the 2010-2022 Census rate
_pt_days, _pt_target = sim.clock.days, (sim.pop_start, sim.pop_growth)
_pt_m = max(sim.mun_pops, key=sim.mun_pops.get)
_pt_c = pd.read_csv(_pp.CENSUS_POPULATION, sep=';', index_col='cod_mun').loc[int(_pt_m)]
sim.pop_start, sim.pop_growth = {_pt_m: 1000}, _pp.census_growth([_pt_m])
sim.clock.days = sim.PARAMS['STARTING_DAY']
_pt_0 = _pp.target_population(sim, _pt_m)
sim.clock.days = sim.PARAMS['STARTING_DAY'] + _dt.timedelta(days=round(12 * 365.25))
_pt_12 = _pp.target_population(sim, _pt_m)
sim.clock.days = _pt_days
sim.pop_start, sim.pop_growth = _pt_target
check("Population target starts at the start population and reaches it x Census 2022 / 2010 after 12 years",
      abs(_pt_0 - 1000) < 1e-9 and abs(_pt_12 / 1000 - _pt_c.pop_2022 / _pt_c.pop_2010) < 1e-6,
      f"{_pt_m}: {_pt_0}, {_pt_12}")

# Rounding of the Census cells: a region's agents add up to its Census total at the run's scale, each cell its exact value
# rounded down or up
_pr_r = next(iter(sim.regions))
_pr_pct = sim.PARAMS['PERCENTAGE_ACTUAL_POP']
_pr_c = _pp.region_counts(sim.pops, _pr_r, _pr_pct)
_pr_exact = {}
for _pr_g in ('male', 'female'):
    _pr_m = sim.pops[_pr_g][sim.pops[_pr_g]['code'] == str(_pr_r)]
    if _pr_m.empty:
        _pr_m = sim.pops[_pr_g][sim.pops[_pr_g]['code'] == str(_pr_r)[:7]]
    for _pr_a in range(101):
        _pr_col = _pr_a if _pr_a in _pr_m.columns else str(_pr_a)
        _pr_exact[(_pr_g, _pr_a)] = float(_pr_m[_pr_col].iloc[0]) * _pr_pct
_pr_near = sum(_pp.pop_age_data(sim.pops[g], _pr_r, a, _pr_pct) for g, a in _pr_exact)
check("Rounding of the Census cells keeps a region's total and rounds each cell down or up",
      sum(_pr_c.values()) == round(sum(_pr_exact.values()))
      and all(int(v) <= _pr_c[k] <= int(v) + 1 for k, v in _pr_exact.items()),
      f"{_pr_r}: remainder {sum(_pr_c.values())}, exact {sum(_pr_exact.values()):.1f}, nearest {_pr_near}")

# Car-ownership wage deciles leave out agents without a job or a wage
from types import SimpleNamespace as _cd_ns
from markets.labor import car_wage_deciles as _cd
_cd_s = [_cd_ns(last_wage=0, firm_id=None)] * 50 + [_cd_ns(last_wage=w, firm_id=1) for w in range(1, 51)]
_cd_emp = _cd(_cd_s)
check("Car-ownership deciles are taken over paid workers only",
      _cd_emp[0] > 5 and _cd_emp[-1] == 50, f"employed {_cd_emp[:3]}")

# CAR_OWNERSHIP 'census': group 0 without a wage, 1-10 by wage decile; the draw is fixed per agent
from world.cars import CarOwnership as _CO
_co = _CO(sim.geo.processing_acps, 7)
_co_acp = sim.geo.processing_acps[0]
_co_dec = np.arange(10, 101, 10)
_co_a = next(a for a in sim.agents.values() if 16 <= a.age <= 70 and a.family is not None and a.family.house is not None)
_co_keep = (_co_a.firm_id, _co_a.last_wage, _co_a.has_car)
_co_a.firm_id, _co_a.last_wage = None, 0
_co_g0 = _co.group(_co_a, _co_dec)
_co_a.firm_id, _co_a.last_wage = 1, 95
_co_g10 = _co.group(_co_a, _co_dec)
_co_a.last_wage = 10
_co_g2 = _co.group(_co_a, _co_dec)
_co.update([_co_a], _co_dec)
_co_car = _co_a.has_car
_co.update([_co_a], _co_dec)
check("CAR_OWNERSHIP 'census': groups 0 / 2 / 10, the agent's draw is fixed and sets has_car from its ACP row",
      (_co_g0, _co_g2, _co_g10) == (0, 2, 10) and _co_a.has_car == _co_car
      and _co_car == (_co_a.car_draw < _co.p[_co_acp][2]) and len(_co.p[_co_acp]) == 11,
      f"groups {(_co_g0, _co_g2, _co_g10)}, draw {_co_a.car_draw:.3f}, p {_co.p[_co_acp][2]:.3f}")
_co_a.firm_id, _co_a.last_wage, _co_a.has_car = _co_keep
del _co_a.car_draw

# VACANCY_SCOPE 'region': empirical-Bayes shrinkage toward the municipality
from world.location import regional_vacancy as _rv, LocationChoice as _LC
_rv_h = ([_cd_ns(region_id='1100015001001', is_occupied=i >= 10) for i in range(100)]
         + [_cd_ns(region_id='1100015001002', is_occupied=i >= 30) for i in range(100)]
         + [_cd_ns(region_id='1100023001001', is_occupied=i >= 5) for i in range(50)])
_rv_v = _rv(_rv_h)
_rv_k = .16 / (.01 - 2 * .16 / 200)
check("VACANCY_SCOPE 'region': regions shrink toward their municipality by the estimated k, a lone region keeps its own",
      abs(_rv_v['1100015001001'] - (10 + _rv_k * .2) / (100 + _rv_k)) < 1e-12 and .1 < _rv_v['1100015001001'] < .2
      and abs(_rv_v['1100015001002'] - (30 + _rv_k * .2) / (100 + _rv_k)) < 1e-12
      and _rv_v['1100023001001'] == .1, f"{_rv_v}")

# LOCATION_CHOICE 'logit': the time cost grows with minutes; with a tiny scale the family takes the highest utility
_lc_t = {('A', 'J'): 10.0, ('B', 'J'): 90.0}
_lc_sim = _cd_ns(PARAMS={'VOT_WAGE_SHARE': .5, 'LOCATION_CHOICE_SCALE': 1e-9}, rent_ratio=.005, salary_factor=1.0,
                 firms={'f': _cd_ns(region_id='J', pool=False)}, regions={'A': 0, 'B': 0, 'J': 0},
                 participation=_cd_ns(is_active=lambda a: True), seed_np=np.random.RandomState(0),
                 transport=_cd_ns(minutes_between=lambda o, d, car=False: _lc_t.get((o, d), 0.0)))
_lc = _LC(_lc_sim)
_lc_worker = _cd_ns(firm_id='f', last_wage=2200.0, has_car=False, is_minor=False, is_retired=False)
_lc_fam = _cd_ns(members={'w': _lc_worker})
_lc_near, _lc_far = _cd_ns(price=10000.0, region_id='A'), _cd_ns(price=11000.0, region_id='B')
_lc_cost = _lc.family_cost(_lc_fam, 'B') - _lc.family_cost(_lc_fam, 'A')
check("LOCATION_CHOICE 'logit': 80 more minutes cost 0.5 x salary/220/60 x 50 trips each, and outweigh 5 of service",
      abs(_lc_cost - 80 * .5 * 2200 / 220 / 60 * 50) < 1e-9 and _lc.choose(_lc_fam, [_lc_far, _lc_near]) is _lc_near,
      f"cost difference {_lc_cost:.2f}")

# LOCATION_CHOICE_SCALE 0: the highest utility, no random draw
_lc_sim.PARAMS['LOCATION_CHOICE_SCALE'] = 0.0
_lc_state = _lc_sim.seed_np.get_state()[1].copy()
_lc0 = _LC(_lc_sim)
check("LOCATION_CHOICE_SCALE 0: the family takes the highest utility and the random stream is untouched",
      _lc0.choose(_lc_fam, [_lc_far, _lc_near]) is _lc_near and (_lc_sim.seed_np.get_state()[1] == _lc_state).all(),
      "choice or random stream changed")

# LOCATION_VALUE 'intrinsic': the difference between the price and the value before market terms counts as a cost
_lc_sim.PARAMS['LOCATION_VALUE'] = 'intrinsic'
_lci = _LC(_lc_sim)
_lci_par = _cd_ns(price=10000.0, intrinsic=10000.0, region_id='A')
_lci_premium = _cd_ns(price=11000.0, intrinsic=10000.0, region_id='A')
_lci_discount = _cd_ns(price=9000.0, intrinsic=10000.0, region_id='A')
_lci_bigger = _cd_ns(price=11000.0, intrinsic=11000.0, region_id='A')
check("LOCATION_VALUE 'intrinsic': a discount beats par, par beats a premium, a larger value beats par",
      _lci.choose(_lc_fam, [_lci_premium, _lci_par]) is _lci_par
      and _lci.choose(_lc_fam, [_lci_par, _lci_discount]) is _lci_discount
      and _lci.choose(_lc_fam, [_lci_par, _lci_bigger]) is _lci_bigger
      and abs(_lci.service(_lci_premium) - 9000.0 * .005) < 1e-12
      and _lc0.choose(_lc_fam, [_lci_par, _lci_premium]) is _lci_premium,
      f"service par {_lci.service(_lci_par):.2f}, premium {_lci.service(_lci_premium):.2f}")
del _lc_sim.PARAMS['LOCATION_VALUE']

# CAR_OWNERSHIP 'census2022': the ten deciles average the Census 2022 private-vehicle share of commuters
_pu = pd.read_csv('input/private_use_2022.csv', sep=';')
_pu_gap = (_pu[_pu.group > 0].groupby('acp').p_private.mean() - _pu.groupby('acp').share_2022.first()).abs().max()
_co22 = _CO(['TERESINA'], 7, 'census2022')
check("CAR_OWNERSHIP 'census2022': decile mean equals the 2022 share, probabilities rise with the 2010 ones",
      _pu_gap < 1e-3 and len(_co22.p['TERESINA']) == 11
      and all((g.sort_values('p_2010').p_private.diff().dropna() >= 0).all() for _, g in _pu.groupby('acp')),
      f"largest gap {_pu_gap:.5f}")

# COMMUTE_ACCEPTANCE 'census': P(0) = 1, falling in minutes, 1 outside the table's ACPs
from world.transport import CommuteAcceptance as _CA
_ca = _CA(['TERESINA'], 'trips')
_ca_p = [_ca.probability(t, '2211001000000') for t in (0, 30, 60, 120)]
check("COMMUTE_ACCEPTANCE 'census': P(0) = 1 and P falls with commute minutes",
      _ca_p[0] == 1.0 and all(a > b for a, b in zip(_ca_p, _ca_p[1:])) and _ca.probability(500, '9999999') == 1.0,
      f"P at 0/30/60/120 min {[round(p, 3) for p in _ca_p]}")
_ca22 = _CA(['TERESINA'], 'trips', 'census2022')
_ca22_p = {car: [_ca22.probability(t, '2211001000000', car) for t in (0, 30, 60)] for car in (False, True)}
check("COMMUTE_ACCEPTANCE 'census2022': P(0) = 1, falling in minutes, one curve per mode",
      all(p[0] == 1.0 and p[0] > p[1] > p[2] for p in _ca22_p.values()) and _ca22_p[False] != _ca22_p[True]
      and _ca.probability(30, '2211001000000', True) == _ca_p[1],
      f"transit {[round(p, 3) for p in _ca22_p[False]]}, private {[round(p, 3) for p in _ca22_p[True]]}")

# Vale-transporte: the employer pays a transit commuter the fare above 6 % of the gross wage, a car owner nothing
from agents.firm import Firm as _VTFirm, VT_WAGE_SHARE as _vt_share
_vt_firm = next(f for f in sim.firms.values() if f.sector not in ('Government', 'Construction') and not f.own_account
                and f.num_employees >= 2)
_vt_a, _vt_b = list(_vt_firm.employees.values())[:2]
_vt_keep = [(a, a.has_car, a.commute_cost_units, a.money) for a in (_vt_a, _vt_b)]
_vt_a.has_car, _vt_b.has_car = False, True
_vt_a.commute_cost_units = _vt_b.commute_cost_units = 1e6
_vt_old = _VTFirm.vale_transporte
_vt_fare = sim.PARAMS['PUBLIC_TRANSIT_COST']
_vt_bal = _vt_firm.total_balance = 1e9
_vt_firm.revenue = max(_vt_firm.revenue, 100.0)
_vt_money = {a: a.money for a in (_vt_a, _vt_b)}
_VTFirm.vale_transporte = _vt_fare
_vt_firm.make_payment(sim.regions, 0.1, sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['TAX_LABOR'], 0.0)
_vt_tax = sim.PARAMS['TAX_LABOR']
_vt_gross_a = _vt_a.wage_paid / (1 - _vt_tax)
_vt_sub_a = max(0.0, 1e6 * _vt_fare - _vt_share * _vt_gross_a)
_vt_ok_pay = (abs(_vt_a.money - _vt_money[_vt_a] - _vt_a.wage_paid - _vt_sub_a) < 1e-6
              and abs(_vt_b.money - _vt_money[_vt_b] - _vt_b.wage_paid) < 1e-6
              and abs(_vt_bal - _vt_firm.total_balance - _vt_firm.wages_paid - _vt_sub_a) < 1e-3)
_VTFirm.vale_transporte = _vt_old
for _a, _car, _units, _m in _vt_keep:
    _a.has_car, _a.commute_cost_units, _a.money = _car, _units, _m
check("Vale-transporte: transit commuter paid the fare above 6 % of the gross wage, car owner nothing, firm pays it",
      _vt_ok_pay and _vt_sub_a > 0, f"pay {_vt_ok_pay} sub {_vt_sub_a:.3g}")

# TRANSPORT_MONEY 'fare': the firm pays the fare bill above 6 % of the salary into its region's transport treasure,
# the transit employee owes the rest, a car owner owes nothing
_fm_cars = {e: e.has_car for e in _vt_firm.employees.values()}
for _e in _vt_firm.employees.values():
    _e.has_car = _e is not _vt_a
_fm_fare = 1e6
_fm_old = _VTFirm.fare_bill
_VTFirm.fare_bill = _fm_fare
_fm_bal = _vt_firm.total_balance = 1e9
_fm_money = {a: a.money for a in (_vt_a, _vt_b)}
_fm_treasure = sim.regions[_vt_firm.region_id].treasure['transport']
_vt_firm.make_payment(sim.regions, 0.1, sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['TAX_LABOR'], 0.0)
_fm_salary_a = _vt_a.wage_paid / (1 - _vt_tax) * _VTFirm.salary_share
_fm_sub = _fm_fare - _vt_share * _fm_salary_a
_fm_ok = (abs(_vt_a.fare_due - _vt_share * _fm_salary_a) < 1e-6 and _vt_b.fare_due == 0.0
          and abs(_vt_a.money - _fm_money[_vt_a] - _vt_a.wage_paid) < 1e-6
          and abs(sim.regions[_vt_firm.region_id].treasure['transport'] - _fm_treasure - _fm_sub) < 1e-3
          and abs(_fm_bal - _vt_firm.total_balance - _vt_firm.wages_paid - _fm_sub) < 1e-3)
sim.regions[_vt_firm.region_id].treasure['transport'] = _fm_treasure
_VTFirm.fare_bill = _fm_old
for _e, _car in _fm_cars.items():
    _e.has_car = _car
for _a, _car, _units, _m in _vt_keep:
    _a.has_car, _a.commute_cost_units, _a.money = _car, _units, _m
check("TRANSPORT_MONEY 'fare': firm pays the bill above 6 % of the salary, transit employee owes the rest, car owner 0",
      _fm_ok and _VTFirm.salary_share < 1, f"due {_vt_a.fare_due:.4g} vs {_vt_share * _fm_salary_a:.4g}, car {_vt_b.fare_due}")

# TRANSPORT_MONEY 'fare': the fare owed is paid into the home region's transport treasure out of the agent's money
_fg_a = _vt_a
_fg_region = sim.regions[_fg_a.family.house.region_id]
_fg_keep = (_fg_a.money, _fg_a.fare_due, _fg_a.fare_paid, _fg_region.treasure['transport'])
_fg_a.money, _fg_a.fare_due = 10.0, 7.0
_fg_got = _fg_a.grab_money(dict(sim.PARAMS, TRANSPORT_MONEY='fare'), sim.regions)
_fg_ok = (abs(_fg_got - 3.0) < 1e-12 and _fg_a.fare_paid == 7.0 and _fg_a.fare_due == 0.0
          and abs(_fg_region.treasure['transport'] - _fg_keep[3] - 7.0) < 1e-9)
_fg_a.money, _fg_a.fare_due, _fg_a.fare_paid, _fg_region.treasure['transport'] = _fg_keep
check("TRANSPORT_MONEY 'fare': the fare owed goes from the agent's money to its home region's transport treasure",
      _fg_ok, f"got {_fg_got}")

# TRANSPORT_MONEY 'fare': an own-account worker without a private vehicle owes the whole fare bill, with one nothing
from world.own_account import OwnAccountPool as _OAPool


class _OpMember:
    def __init__(self, has_car, weight):
        self.has_car, self.weight, self.money = has_car, weight, 0.0

    def wage_weight(self, alpha):
        return self.weight


_op_m = [_OpMember(_c, _w) for _c, _w in ((False, 1.0), (False, 30.0), (True, 9.0))]
_op = SimpleNamespace(sim=SimpleNamespace(regional_market=None), sector_price=lambda: 1.0, revenue=0.0,
                      employees=dict(enumerate(_op_m)), total_balance=400.0, region_id='r', wages_paid=0.0)
_op_old = _VTFirm.fare_bill
_VTFirm.fare_bill = 3.0
_OAPool.make_payment(_op, {}, 0.1, 0.5, 0.0, 0.0)
_VTFirm.fare_bill = _op_old
check("TRANSPORT_MONEY 'fare': own-account worker without a private vehicle owes the whole bill, with one nothing",
      [m.fare_due for m in _op_m] == [3.0, 3.0, 0.0] and abs(sum(m.wage_paid for m in _op_m) - 400.0) < 1e-9
      and abs(_op_m[0].wage_paid - 10.0) < 1e-9 and _op.total_balance == 0.0,
      f"dues {[m.fare_due for m in _op_m]}, pay {[round(m.wage_paid, 2) for m in _op_m]}")

# FARE_SUBSIDY 'gap': each transit commuter paid this month brings fare_gap into its home region's transport treasure,
# owed by its home municipality; car owners and the unpaid bring nothing
from collections import defaultdict as _fs_dd
_fs_regions = {r: SimpleNamespace(treasure=_fs_dd(float)) for r in ('1111111001', '2222222001')}


def _fs_collector(reg):
    def collect(amount, key):
        reg.treasure[key] += amount
    return collect


for _fs_r in _fs_regions.values():
    _fs_r.collect_taxes = _fs_collector(_fs_r)


def _fs_agent(home, paid, car):
    return SimpleNamespace(wage_paid=paid, has_car=car, firm_id=1,
                           family=SimpleNamespace(house=SimpleNamespace(region_id=home)))


_fs_sim = SimpleNamespace(fare_gap=2.0, regions=_fs_regions,
                          funds=SimpleNamespace(fare_subsidy_due=_fs_dd(float), fare_subsidy_month=9.0,
                                                fare_subsidy_external_month=9.0),
                          agents=dict(enumerate([_fs_agent('1111111001', 5.0, False),
                                                 _fs_agent('1111111001', 5.0, True),
                                                 _fs_agent('1111111001', 0.0, False),
                                                 _fs_agent('2222222001', 5.0, False)])))
Simulation.pay_fare_subsidy(_fs_sim)
check("FARE_SUBSIDY 'gap': fare_gap per transit commuter paid, into the home region's treasure, owed by its mun.",
      _fs_regions['1111111001'].treasure['transport'] == 2.0 and _fs_regions['2222222001'].treasure['transport'] == 2.0
      and dict(_fs_sim.funds.fare_subsidy_due) == {'1111111': 2.0, '2222222': 2.0}
      and _fs_sim.funds.fare_subsidy_month == 4.0 and _fs_sim.funds.fare_subsidy_external_month == 0.0,
      f"due {dict(_fs_sim.funds.fare_subsidy_due)}, month {_fs_sim.funds.fare_subsidy_month}")

# FARE_SUBSIDY 'gap': the subsidy owed comes out of the settlement's public investment, recorded as negative applied
# money; what the investment cannot pay comes from outside the ACP
from world.funds import Funds as _FSFunds
_fsf = SimpleNamespace(fare_subsidy_due=_fs_dd(float), external_public_funding=0.0, fare_subsidy_external_month=0.0,
                       sim=SimpleNamespace(ledger=_fs_dd(float), PARAMS={'FARE_SUBSIDY': 'gap'}))
_fsf.external_fare_subsidy = lambda amount: _FSFunds.external_fare_subsidy(_fsf, amount)
_fsf_reg = {r: SimpleNamespace(applied=0.0) for r in ('1111111001', '1111111002', '2222222001')}
for _fs_r in _fsf_reg.values():
    _fs_r.update_applied_taxes = (lambda reg: lambda amount, key: setattr(reg, 'applied', reg.applied + amount))(_fs_r)
_fsf.fare_subsidy_due.update({'1111111': 4.0, '2222222': 5.0})
_fsf_i1 = _FSFunds.charge_fare_subsidy(_fsf, '1111111', ['1111111001', '1111111002'], 10.0, _fsf_reg)
_fsf_i2 = _FSFunds.charge_fare_subsidy(_fsf, '2222222', ['2222222001'], 3.0, _fsf_reg)
_fsf_i3 = _FSFunds.charge_fare_subsidy(_fsf, '3333333', ['3333333001'], 7.0, _fsf_reg)
check("FARE_SUBSIDY 'gap': public investment falls by the subsidy owed; the shortfall comes from outside",
      _fsf_i1 == 6.0 and _fsf_i2 == 0.0 and _fsf_i3 == 7.0 and _fsf_reg['1111111001'].applied == -2.0
      and _fsf_reg['2222222001'].applied == -3.0 and _fsf.external_public_funding == 2.0
      and _fsf.sim.ledger['public_transfers'] == 2.0 and _fsf.fare_subsidy_external_month == 2.0
      and not _fsf.fare_subsidy_due,
      f"investment {_fsf_i1}, {_fsf_i2}, {_fsf_i3}, external {_fsf.external_public_funding}")

# FARE_SUBSIDY 'external': the whole subsidy comes from outside the ACP and the public investment stays whole
_fsf.sim.PARAMS['FARE_SUBSIDY'] = 'external'
_fsf.fare_subsidy_due['1111111'] = 4.0
_fsf_i4 = _FSFunds.charge_fare_subsidy(_fsf, '1111111', ['1111111001', '1111111002'], 10.0, _fsf_reg)
check("FARE_SUBSIDY 'external': public investment unchanged, the subsidy comes from outside",
      _fsf_i4 == 10.0 and _fsf_reg['1111111001'].applied == -2.0 and _fsf.external_public_funding == 6.0
      and _fsf.sim.ledger['public_transfers'] == 6.0 and _fsf.fare_subsidy_external_month == 6.0
      and not _fsf.fare_subsidy_due,
      f"investment {_fsf_i4}, external {_fsf.external_public_funding}")

# PUBLIC_WORKS: the month's share of GDP comes in, buys idle production at the firm's price, the rest stays
from world.funds import Funds as _PWFunds
_pw_calls = []
_pw_a = SimpleNamespace(sector='Construction', own_account=False, total_quantity=10.0, prices=2.0,
                        update_balance=lambda amount, months, date: _pw_calls.append(('a', amount, months)))
_pw_b = SimpleNamespace(sector='Construction', own_account=False, total_quantity=4.0, prices=5.0,
                        update_balance=lambda amount, months, date: _pw_calls.append(('b', amount, months)))
_pw_c = SimpleNamespace(sector='Trade', own_account=False, total_quantity=99.0, prices=1.0)
_pw_sim = SimpleNamespace(PARAMS={'PUBLIC_WORKS': [2024, 2025, 2.0], 'CONSTRUCTION_ACC_CASH_FLOW': 12},
                          clock=SimpleNamespace(year=2024, days=None), ledger=defaultdict(float),
                          stats=SimpleNamespace(funds_gdp=lambda mun, year: 1000.0),
                          geo=SimpleNamespace(mun_codes=['1100015', '1100023']),
                          firms={1: _pw_a, 2: _pw_b, 3: _pw_c})
_pw = SimpleNamespace(sim=_pw_sim, public_works_money=0.0, public_works_bought=0.0)
_PWFunds.buy_public_works(_pw)
_pw_ok = (abs(_pw_sim.ledger['ogu'] - 40.0) < 1e-9 and _pw_calls == [('a', 20.0, 12), ('b', 20.0, 12)]
          and _pw_a.total_quantity == 0.0 and _pw_b.total_quantity == 0.0 and abs(_pw.public_works_money) < 1e-9
          and abs(_pw.public_works_bought - 40.0) < 1e-9)
_pw_sim.clock.year = 2026
_pw_a.total_quantity = 3.0
_pw.public_works_money = 10.0
_PWFunds.buy_public_works(_pw)
check("PUBLIC_WORKS: the share of GDP comes in within the years, buys idle construction production, the rest stays",
      _pw_ok and abs(_pw_sim.ledger['ogu'] - 40.0) < 1e-9 and abs(_pw.public_works_money - 4.0) < 1e-9
      and _pw_c.total_quantity == 99.0, f"calls {_pw_calls}, left {_pw.public_works_money}")

# FARE_INCOME_SHARE_FUTURE: the fare share moves with the share of the future network in force
from simulation import Simulation as _FSSim
_fs = SimpleNamespace(PARAMS={'FARE_INCOME_SHARE': .06, 'FARE_INCOME_SHARE_FUTURE': .03}, clock=SimpleNamespace(days=0),
                      transport=SimpleNamespace(matrix=1, spec_at=lambda d: _fs_spec))
_fs_got = []
for _fs_spec in ('base', .5, 'otimizado'):
    _fs_got.append(_FSSim.fare_share(_fs))
_fs.PARAMS['FARE_INCOME_SHARE_FUTURE'] = None
check("FARE_INCOME_SHARE_FUTURE: 0.06 on the base network, halfway at phi 0.5, the future share on the future state",
      np.allclose(_fs_got, [.06, .045, .03]) and _FSSim.fare_share(_fs) == .06, f"{_fs_got}")

# LOCATION_CHOICE 'logit': an own-account worker adds no time cost
_lc_sim.firms['p'] = _cd_ns(region_id='J', pool=True)
_oc_fam = _cd_ns(members={'w': _cd_ns(firm_id='p', last_wage=2200.0, has_car=False, is_minor=False, is_retired=False)})
check("LOCATION_CHOICE 'logit': an own-account worker adds no time cost in any region",
      _lc.family_cost(_oc_fam, 'A') == 0.0 and _lc.family_cost(_oc_fam, 'B') == 0.0,
      f"{_lc.family_cost(_oc_fam, 'B')}")

# TRANSPORT_MONEY 'fare': fares come out of the family's Transport share first, then the other sectors pro rata
from agents.family import fare_budget as _fb
_fb_s, _fb_share = 100.0, 0.04
_fb_t1, _fb_k1 = _fb(_fb_s, 2.0, _fb_share)
_fb_t2, _fb_k2 = _fb(_fb_s, 10.0, _fb_share)
_fb_ok = (abs(_fb_t1 - (_fb_share * 102.0 - 2.0)) < 1e-12 and abs(_fb_k1 - 102.0) < 1e-9
          and _fb_t2 == 0.0 and abs(_fb_k2 * (1 - _fb_share) - _fb_s) < 1e-9
          and abs(_fb_t1 + _fb_k1 * (1 - _fb_share) - _fb_s) < 1e-9)
check("TRANSPORT_MONEY 'fare': fares come out of the Transport share first, any excess out of the others pro rata",
      _fb_ok, f"small ({_fb_t1:.4g}, {_fb_k1:.4g}), large ({_fb_t2:.4g}, {_fb_k2:.4g})")

# TRANSPORT_MONEY 'fare': a region's fares buy from every Transport seller with stock, pro rata to the value of its stock
_fc_firms = [f for f in sim.firms.values() if f.sector == 'Transport'][:2]
if len(_fc_firms) == 2:
    _fc_rm = sim.regional_market
    _fc_region = next(iter(sim.regions.values()))
    _fc_keep = [(f, f.inventory[0].quantity, f.inventory[0].price, f.total_balance, f.revenue, f.unmet_quantity,
                 f.amount_sold) for f in _fc_firms]
    _fc_treasures = {r: dict(r.treasure) for r in sim.regions.values()}
    _fc_stats = (_fc_rm.monthly_fares, _fc_rm.monthly_hh_consumption)
    _fc_rm.monthly_hh_consumption = defaultdict(float)
    for r in sim.regions.values():
        r.treasure['transport'] = 0.0
    (_fc_firms[0].inventory[0].quantity, _fc_firms[0].inventory[0].price,
     _fc_firms[1].inventory[0].quantity, _fc_firms[1].inventory[0].price) = 100.0, 2.0, 50.0, 1.0
    for f in _fc_firms:
        f.revenue = 0.0
    _fc_region.treasure['transport'] = 125.0
    _fc_rm.fare_clearing(_fc_firms)
    _fc_split = (_fc_firms[0].revenue / _fc_firms[1].revenue, _fc_region.treasure['transport'])
    _fc_region.treasure['transport'] = 400.0
    _fc_rm.fare_clearing(_fc_firms)
    _fc_left = _fc_region.treasure['transport']
    _fc_out = [f.inventory[0].quantity for f in _fc_firms]
    for f, q, p, b, rv, u, s_ in _fc_keep:
        f.inventory[0].quantity, f.inventory[0].price, f.total_balance, f.revenue = q, p, b, rv
        f.unmet_quantity, f.amount_sold = u, s_
    for r, t in _fc_treasures.items():
        r.treasure.clear()
        r.treasure.update(t)
    _fc_rm.monthly_fares, _fc_rm.monthly_hh_consumption = _fc_stats
    check("TRANSPORT_MONEY 'fare': fares split pro rata to stock value; money above all stock waits for next month",
          abs(_fc_split[0] - 4.0) < 1e-9 and abs(_fc_split[1]) < 1e-9 and _fc_out == [0.0, 0.0]
          and abs(_fc_left - 275.0) < 1e-9, f"split {_fc_split}, left {_fc_left}, stock {_fc_out}")
else:
    check("TRANSPORT_MONEY 'fare': fares split pro rata to stock value (needs two Transport sellers)", False,
          f"{len(_fc_firms)} Transport sellers")

# POSTING_EDUCATION 'census': a vacancy is filled only from applicants of its drawn level
from world.own_account import level as _pe_level, posting_education as _pe_mix
_pe_lm = sim.labor_market
_pe_firm = next(f for f in sim.firms.values() if f.sector == 'Trade' and not f.own_account)
_pe_jobless = [a for a in sim.agents.values() if a.firm_id is None and 16 < a.age < 70 and a.family is not None
               and a.family.house is not None]
for _a in _pe_jobless:
    _a.has_car = False
_pe_low = [a for a in _pe_jobless if _pe_level(a) == 1][:5]
_pe_high = [a for a in _pe_jobless if _pe_level(a) == 4][:5]
_pe_old = sim.posting_education
# The level filters the seekers (POSTING_EDUCATION_SCREEN off) in the filter and fallback cases
_pe_filter = dict(sim.PARAMS, POSTING_EDUCATION_SCREEN=False)
sim.posting_education = {None: ([1], np.array([1.0]))}
_pe_lm.candidates = _pe_low + _pe_high
_pe_lm.matching_firm_offers([(_pe_firm, 1.0)], _pe_filter)
_pe_hired = [a for a in _pe_low + _pe_high if a.firm_id == _pe_firm.id]
for _a in _pe_hired:
    _pe_firm.obit(_a)
    _a.firm_id = None
_pe_lm.candidates = list(_pe_high)
_pe_lm.matching_firm_offers([(_pe_firm, 1.0)], _pe_filter)
_pe_none = [a for a in _pe_high if a.firm_id == _pe_firm.id]
# POSTING_EDUCATION_FALLBACK: the level-1 posting takes the level-1 seeker in the first pass, the level-2 posting (no
# seeker of its level) takes a seeker of another level in the second pass
_pe_other = next(f for f in sim.firms.values() if f.sector not in ('Trade', 'Government') and not f.own_account)
_pe_one = [a for a in _pe_jobless if _pe_level(a) == 1 and a not in _pe_low][:1] or _pe_low[:1]
for _a in _pe_one:
    if _a.firm_id is not None:
        sim.firms[_a.firm_id].obit(_a)
        _a.firm_id = None
sim.posting_education = {'Trade': ([1], np.array([1.0])), None: ([2], np.array([1.0]))}
_pe_lm.candidates = _pe_one + list(_pe_high)
_pe_fb_params = dict(_pe_filter, POSTING_EDUCATION_FALLBACK=True)
_pe_lm.matching_firm_offers([(_pe_firm, 2.0), (_pe_other, 1.0)], _pe_fb_params)
_pe_fb_trade = [a for a in _pe_one + _pe_high if a.firm_id == _pe_firm.id]
_pe_fb_other = [a for a in _pe_one + _pe_high if a.firm_id == _pe_other.id]
# Without the fallback the level-2 posting stays open
for _a in _pe_fb_trade + _pe_fb_other:
    sim.firms[_a.firm_id].obit(_a)
    _a.firm_id = None
_pe_lm.candidates = _pe_one + list(_pe_high)
_pe_lm.matching_firm_offers([(_pe_firm, 2.0), (_pe_other, 1.0)], dict(_pe_filter, POSTING_EDUCATION_FALLBACK=False))
_pe_nofb_other = [a for a in _pe_one + _pe_high if a.firm_id == _pe_other.id]
for _a in [a for a in _pe_one + _pe_high if a.firm_id in (_pe_firm.id, _pe_other.id)]:
    sim.firms[_a.firm_id].obit(_a)
    _a.firm_id = None
check("POSTING_EDUCATION_FALLBACK: a vacancy with no seeker of its level hires from the others after the first pass",
      len(_pe_fb_trade) == 1 and _pe_level(_pe_fb_trade[0]) == 1 and len(_pe_fb_other) == 1
      and _pe_level(_pe_fb_other[0]) == 4 and not _pe_nofb_other,
      f"trade {[_pe_level(a) for a in _pe_fb_trade]}, other {[_pe_level(a) for a in _pe_fb_other]}, "
      f"other without fallback {len(_pe_nofb_other)}")
# POSTING_EDUCATION 'municipality': a firm takes its municipality x sector mix where the cell exists, else the run's
# sector mix by place of work, else all sectors
from world.own_account import posting_education_by_municipality as _pm_build, posting_mix as _pm_mix
from types import SimpleNamespace as _pm_ns
_pm = _pm_build(sim.mun_to_regions)
_pm_cell = next((k for k in _pm if isinstance(k, tuple)), None)
_pm_ok = _pm_cell is not None and None in _pm and all(abs(p.sum() - 1) < 1e-9 for _, p in _pm.values())
if _pm_cell is not None:
    _pm_firm = _pm_ns(region_id=_pm_cell[0] + '000000', sector=_pm_cell[1])
    _pm_ok &= _pm_mix(_pm, _pm_firm) is _pm[_pm_cell]
    _pm_ok &= _pm_mix(_pm, _pm_ns(region_id='0000000000000', sector=_pm_cell[1])) is _pm[_pm_cell[1]]
    _pm_ok &= _pm_mix(_pm, _pm_ns(region_id='0000000000000', sector='NoSuchSector')) is _pm[None]
check("POSTING_EDUCATION 'municipality': municipality x sector mix, then sector, then all; mixes sum to 1", _pm_ok,
      f"cells {sum(isinstance(k, tuple) for k in _pm)}, sectors {sum(isinstance(k, str) for k in _pm)}")
# POSTING_EDUCATION_SCREEN: a level-2 posting takes the level-2 seeker over levels 1 and 4, then level 4 over level 1;
# a level-4 posting with seekers of levels 1 and 2 takes level 2; the counts record one hire at, above and below
_ps_by = {k: [a for a in _pe_jobless if _pe_level(a) == k and a.firm_id is None] for k in (1, 2, 4)}
_ps_params = dict(sim.PARAMS, POSTING_EDUCATION_SCREEN=True)
_ps_got = []
_pe_lm.screen_counts.clear()
for _ps_min, _ps_levels in ((2, (1, 2, 4)), (2, (1, 4)), (4, (1, 2))):
    sim.posting_education = {None: ([_ps_min], np.array([1.0]))}
    _ps_pool = [_ps_by[k][0] for k in _ps_levels if _ps_by[k]]
    _pe_lm.candidates = list(_ps_pool)
    _pe_lm.matching_firm_offers([(_pe_firm, 1.0)], _ps_params)
    _ps_hired = [a for a in _ps_pool if a.firm_id == _pe_firm.id]
    _ps_got.append([_pe_level(a) for a in _ps_hired])
    for _a in _ps_hired:
        _pe_firm.obit(_a)
        _a.firm_id = None
_ps_counts = {k: list(v) for k, v in _pe_lm.screen_counts.items()}
_pe_lm.screen_counts.clear()
check("POSTING_EDUCATION_SCREEN: closest level at or above the minimum first, else the most educated below",
      _ps_got == [[2], [4], [2]] and _ps_counts == {2: [0, 2, 1, 1, 0], 4: [0, 1, 0, 0, 1]},
      f"hired {_ps_got}, counts {_ps_counts}")
sim.posting_education = _pe_old
_pe_lm.candidates = []
_pe_census = _pe_mix(sim.mun_to_regions)
check("POSTING_EDUCATION 'census': vacancy filled from its level only, open when none applies; mixes sum to 1",
      len(_pe_hired) == 1 and _pe_level(_pe_hired[0]) == 1 and not _pe_none and None in _pe_census
      and all(abs(p.sum() - 1) < 1e-9 for _, p in _pe_census.values()),
      f"hired {[_pe_level(a) for a in _pe_hired]}, none-level hires {len(_pe_none)}")

# HIRING_RULE 'applications': both postings want level 4 and rank the graduate first; the graduate keeps the higher
# offer, the other posting takes the next applicant; a seeker whose sector row has no posting sector does not apply
from types import SimpleNamespace as _ap_ns
_ap_lm = sim.labor_market
_ap_low = next(f for f in sim.firms.values() if f.sector == 'Trade' and not f.own_account)
_ap_high = next(f for f in sim.firms.values() if f.sector not in ('Trade', 'Construction', 'Government')
                and not f.own_account and not getattr(f, 'pool', False))
_ap_h, _ap_l, _ap_z = _pe_high[0], _pe_low[0], _pe_low[1]
_ap_saved = (sim.transport, sim.commute_acceptance, sim.posting_education, getattr(sim, 'fare_mode', False),
             [a.last_sector for a in (_ap_h, _ap_l, _ap_z)])
sim.transport = _ap_ns(matrix=None, minutes_between=lambda o, d, car=False: 10.0)
sim.commute_acceptance = _ap_ns(probability=lambda m, r, car=False: 1.0)
sim.posting_education = {None: ([4], np.array([1.0]))}
sim.fare_mode = True
_ap_low.offer_wage = lambda *a: 50.0
_ap_high.offer_wage = lambda *a: 100.0
_ap_lm.transitions = {'u2e': {'Mining': {'Agriculture': 1.0}}, 'j2j': {}}
_ap_lm.sector_mix = {None: {_ap_low.sector: 0.5, _ap_high.sector: 0.5}}
_ap_h.last_sector = _ap_l.last_sector = None
_ap_z.last_sector = 'Mining'
_ap_lm.available_postings = [_ap_low, _ap_high]
_ap_lm.candidates = [_ap_l, _ap_z, _ap_h]
_ap_lm.on_the_job = set()
_ap_lm.match_applications(sim.PARAMS)
_ap_out = (_ap_h.firm_id == _ap_high.id, _ap_l.firm_id == _ap_low.id, _ap_z.firm_id is None,
           _ap_h.last_sector == _ap_high.sector)
for _a, _f in ((_ap_h, _ap_high), (_ap_l, _ap_low)):
    if _a.firm_id == _f.id:
        _f.obit(_a)
    _a.firm_id = None
for _f in (_ap_low, _ap_high):
    _f.pending_replacements = 0
    del _f.offer_wage
sim.transport, sim.commute_acceptance, sim.posting_education, sim.fare_mode, _ap_ls = _ap_saved
for _a, _s in zip((_ap_h, _ap_l, _ap_z), _ap_ls):
    _a.last_sector = _s
_ap_lm.transitions = _ap_lm.sector_mix = None
_ap_lm.available_postings, _ap_lm.candidates = [], []
check("HIRING_RULE 'applications': posting level ranked first, seeker keeps the higher offer, the rejected posting "
      "takes its next applicant, no application without sector weight; last_sector set at hire",
      all(_ap_out), f"graduate at high-wage firm, low at low, Mining seeker jobless, last sector: {_ap_out}")

# HIRING_SAMPLE 'commute': a sample of one, drawn with weight P(t), takes the one near seeker out of 41
_hs_lm = sim.labor_market
_hs_firm = _pe_firm
_hs_near = _pe_jobless[0]
_hs_home = _hs_near.family.house.region_id
_hs_far = [a for a in _pe_jobless if a.family.house.region_id != _hs_home][:40]
_hs_saved = (sim.transport, sim.commute_acceptance, sim.PARAMS['HIRING_SAMPLE_SIZE'], sim.PARAMS.get('HIRING_SAMPLE'))
sim.transport = _ap_ns(matrix=None, minutes_between=lambda o, d, car=False: 5.0 if o == _hs_home else 90.0)
sim.commute_acceptance = _ap_ns(probability=lambda m, r, car=False: 1.0 if m < 30 else 1e-9)
sim.PARAMS['HIRING_SAMPLE_SIZE'], sim.PARAMS['HIRING_SAMPLE'] = 1, 'commute'
_hs_group, _hs_weights = _hs_lm.commute_sampler([_hs_near] + _hs_far)
_hs_w = _hs_weights(_hs_firm.region_id)[_hs_group]
_hs_lm.candidates = _hs_far[:20] + [_hs_near] + _hs_far[20:]
_hs_lm.on_the_job = set()
_hs_lm.matching_firm_offers([(_hs_firm, 1.0)], sim.PARAMS)
_hs_hired = [a for a in [_hs_near] + _hs_far if a.firm_id == _hs_firm.id]
for _a in _hs_hired:
    _hs_firm.obit(_a)
    _a.firm_id = None
sim.transport, sim.commute_acceptance, sim.PARAMS['HIRING_SAMPLE_SIZE'] = _hs_saved[:3]
if _hs_saved[3] is None:
    del sim.PARAMS['HIRING_SAMPLE']
else:
    sim.PARAMS['HIRING_SAMPLE'] = _hs_saved[3]
_hs_lm.candidates = []
check("HIRING_SAMPLE 'commute': seekers weighted by P(t) of their commute; the near seeker is drawn and hired",
      len(_hs_far) == 40 and _hs_w[0] == 1.0 and (_hs_w[1:] == 1e-9).all() and _hs_hired == [_hs_near],
      f"far {len(_hs_far)}, hired near {_hs_hired == [_hs_near]}")

# HIRING_SAMPLE 'commute_only': no acceptance draw, so a far seeker with P(t) = 1e-9 is hired when no one else applies;
# 'commute' rejects the seeker
_hs_out = {}
for _mode in ('commute', 'commute_only'):
    sim.transport = _ap_ns(matrix=None, minutes_between=lambda o, d, car=False: 90.0)
    sim.commute_acceptance = _ap_ns(probability=lambda m, r, car=False: 1e-9)
    sim.PARAMS['HIRING_SAMPLE_SIZE'], sim.PARAMS['HIRING_SAMPLE'] = 1, _mode
    _hs_lm.candidates = [_hs_far[0]]
    _hs_lm.on_the_job = set()
    _hs_lm.matching_firm_offers([(_hs_firm, 1.0)], sim.PARAMS)
    _hs_out[_mode] = _hs_far[0].firm_id == _hs_firm.id
    if _hs_out[_mode]:
        _hs_firm.obit(_hs_far[0])
        _hs_far[0].firm_id = None
sim.transport, sim.commute_acceptance, sim.PARAMS['HIRING_SAMPLE_SIZE'] = _hs_saved[:3]
if _hs_saved[3] is None:
    del sim.PARAMS['HIRING_SAMPLE']
else:
    sim.PARAMS['HIRING_SAMPLE'] = _hs_saved[3]
_hs_lm.candidates = []
check("HIRING_SAMPLE 'commute_only': no acceptance draw after the commute-weighted sample",
      _hs_out == {'commute': False, 'commute_only': True}, f"hired {_hs_out}")

# HIRING_SAMPLE_DECAY raises the sample weights P(t) to its power; HIRING_SAMPLE_STARTUP applies only while
# labor_market.startup is set: 'commute_only' there skips the acceptance draw that 'metro' keeps. The random states are
# restored after, so later tests draw as before
_hd_rng = (_hs_lm.seed.getstate(), _hs_lm.seed_np.get_state())
sim.transport = _ap_ns(matrix=None, minutes_between=lambda o, d, car=False: 5.0 if o == _hs_home else 90.0)
sim.commute_acceptance = _ap_ns(probability=lambda m, r, car=False: 0.5 if m < 30 else 0.25)
_hd_w = {}
for _k in (1.0, 2.0):
    sim.PARAMS['HIRING_SAMPLE_DECAY'] = _k
    _hd_g, _hd_f = _hs_lm.commute_sampler([_hs_near, _hs_far[0]])
    _hd_w[_k] = list(_hd_f(_hs_firm.region_id)[_hd_g])
sim.PARAMS['HIRING_SAMPLE_DECAY'] = 1.0
sim.transport = _ap_ns(matrix=None, minutes_between=lambda o, d, car=False: 90.0)
sim.commute_acceptance = _ap_ns(probability=lambda m, r, car=False: 1e-9)
sim.PARAMS['HIRING_SAMPLE_SIZE'], sim.PARAMS['HIRING_SAMPLE'] = 1, 'metro'
sim.PARAMS['HIRING_SAMPLE_STARTUP'] = 'commute_only'
_hd_out = {}
for _st in (False, True):
    _hs_lm.startup = _st
    _hs_lm.candidates = [_hs_far[0]]
    _hs_lm.on_the_job = set()
    _hs_lm.matching_firm_offers([(_hs_firm, 1.0)], sim.PARAMS)
    _hd_out[_st] = _hs_far[0].firm_id == _hs_firm.id
    if _hd_out[_st]:
        _hs_firm.obit(_hs_far[0])
        _hs_far[0].firm_id = None
_hs_lm.startup = False
sim.PARAMS['HIRING_SAMPLE_STARTUP'] = None
_hs_lm.seed.setstate(_hd_rng[0])
_hs_lm.seed_np.set_state(_hd_rng[1])
sim.transport, sim.commute_acceptance, sim.PARAMS['HIRING_SAMPLE_SIZE'] = _hs_saved[:3]
if _hs_saved[3] is None:
    del sim.PARAMS['HIRING_SAMPLE']
else:
    sim.PARAMS['HIRING_SAMPLE'] = _hs_saved[3]
_hs_lm.candidates = []
# HIRING_SAMPLE 'gravity': weight exp(-beta t + mu [same municipality]), beta and mu of the run's ACP or 'default'
_gv_saved = (sim.transport, sim.PARAMS.get('HIRING_TIME_DECAY'), sim.PARAMS.get('HIRING_MUNICIPALITY_WEIGHT'))
_gv_home = lambda r: _ap_ns(region_id=r)
_gv_c = [_ap_ns(family=_ap_ns(house=_gv_home(r)), has_car=False) for r in ('1111111002', '2222222001', '1111111003')]
sim.transport = _ap_ns(matrix=None, minutes_between=lambda o, d, car=False: 30.0 if o == '1111111003' else 10.0)
sim.PARAMS['HIRING_TIME_DECAY'] = {'default': 0.05}
sim.PARAMS['HIRING_MUNICIPALITY_WEIGHT'] = {sim.PARAMS['PROCESSING_ACPS'][0]: 2.0, 'default': 9.0}
_gv_g, _gv_f = _hs_lm.commute_sampler(_gv_c, 'gravity')
_gv_w = _gv_f('1111111001')[_gv_g]
_gv_within = sim.PARAMS.get('HIRING_WITHIN_DECAY')
sim.PARAMS['HIRING_WITHIN_DECAY'] = {'default': 0.2}
_gv_g2, _gv_f2 = _hs_lm.commute_sampler(_gv_c, 'gravity')
_gv_w2 = _gv_f2('1111111001')[_gv_g2]
sim.PARAMS['HIRING_WITHIN_DECAY'] = _gv_within
sim.transport = _gv_saved[0]
sim.PARAMS['HIRING_TIME_DECAY'], sim.PARAMS['HIRING_MUNICIPALITY_WEIGHT'] = _gv_saved[1:]
check("HIRING_SAMPLE 'gravity': same-municipality seeker weighs exp(mu) times the other, 20 more minutes exp(-20 beta)",
      np.isclose(_gv_w[0] / _gv_w[1], np.exp(2.0)) and np.isclose(_gv_w[2] / _gv_w[0], np.exp(-0.05 * 20)),
      f"weights {_gv_w}")
check("HIRING_WITHIN_DECAY: own-municipality seekers decay at beta_w, their total weight and the others' unchanged",
      np.isclose(_gv_w2[2] / _gv_w2[0], np.exp(-0.2 * 20)) and np.isclose(_gv_w2[0] + _gv_w2[2], _gv_w[0] + _gv_w[2])
      and np.isclose(_gv_w2[1], _gv_w[1]), f"weights {_gv_w2} against {_gv_w}")

check("HIRING_SAMPLE_DECAY powers the sample weights; HIRING_SAMPLE_STARTUP applies in the start-up rounds only",
      _hd_w == {1.0: [0.5, 0.25], 2.0: [0.25, 0.0625]} and _hd_out == {False: False, True: True},
      f"weights {_hd_w}, hired {_hd_out}")

# TRANSPORT_BASE 'census2022': transit states times the transit ratio, car times the private ratio, zero matrix minutes
# replaced by the Census minutes of the flow
from world.transport import census_scale as _cs
_cs_wide = pd.DataFrame({'base': [10.0, 0.0], 'padrao': [8.0, 0.0], 'car': [5.0, 4.0]},
                        index=pd.MultiIndex.from_tuples([('1000001001', '2000002001'), ('1000001001', '1000001002')],
                                                        names=['ap_orig', 'ap_dest']))
_cs_ratio = pd.DataFrame({'ap_orig': ['1000001001'] * 4, 'work_mun': ['2000002', '1000001'] * 2,
                          'mode': ['transit', 'transit', 'private', 'private'],
                          'ratio': [0.5, np.nan, 2.0, 3.0], 'census': [99.0, 30.0, 99.0, 99.0]})
_cs_out = _cs(_cs_wide, _cs_ratio)
check("TRANSPORT_BASE 'census2022': matrix minutes scaled by the Census ratio, zero minutes take the Census minutes",
      _cs_out.base.tolist() == [5.0, 30.0] and _cs_out.padrao.tolist() == [4.0, 30.0]
      and _cs_out.car.tolist() == [10.0, 12.0], f"{_cs_out.to_dict('list')}")

# Public investment unchanged during the base window, then its base real level at this month's
# price, the difference booked as a public transfer from outside
_gs_f = sim.funds
_gs_price, _gs_ledger, _gs_ext = sim.avg_prices, sim.ledger['public_transfers'], _gs_f.external_public_funding
_gs_months = _gs_f.gov_spending_months.pop('test', None)
sim.avg_prices = 2.0
_gs_n = sim.PARAMS['GOV_PAY_BURN_IN'] + sim.PARAMS['GOV_PAY_BASE_MONTHS']
_gs_seen = [_gs_f.real_public_spending('test', 10.0 if i < sim.PARAMS['GOV_PAY_BURN_IN'] else 4.0) for i in range(_gs_n)]
sim.avg_prices = 3.0
_gs_after = _gs_f.real_public_spending('test', 1.0)
_gs_ok = (_gs_seen[0] == 10.0 and _gs_seen[-1] == 4.0 and abs(_gs_after - 2.0 * 3.0) < 1e-12
          and abs(sim.ledger['public_transfers'] - _gs_ledger - 5.0) < 1e-12
          and abs(_gs_f.external_public_funding - _gs_ext - 5.0) < 1e-12)
sim.avg_prices, sim.ledger['public_transfers'], _gs_f.external_public_funding = _gs_price, _gs_ledger, _gs_ext
_gs_f.gov_spending_months.pop('test', None)
_gs_f.gov_spending_base.pop('test', None)
check("Public investment: unchanged in the base window, then the base real level at this month's price, the "
      "difference from outside", _gs_ok, f"seen {_gs_seen[0]}, {_gs_seen[-1]}, after {_gs_after}")

# Wage split: without a profile weights are qualification ** alpha; the profile adds the age profile and a persistent
# earnings factor drawn per agent and run, firms still pay exactly their wage bill, and the start keeps each area's
# income total
from agents import Agent as _ws_Agent
_ws_alpha = sim.PARAMS['PRODUCTIVITY_EXPONENT']
_ws_old = _ws_Agent.wage_profile
_ws_firm = next(f for f in sim.firms.values() if f.sector == 'Trade' and not f.own_account and f.num_employees >= 2)
_ws_staff = list(_ws_firm.employees.values())
_ws_Agent.wage_profile = None
_ws_off = all(a.wage_weight(_ws_alpha) == a.qualification ** _ws_alpha and a.wage_factor() == 1.0 for a in _ws_staff)
_ws_keep = [(a, a.earnings) for a in sim.agents.values()]
_ws_Agent.wage_profile = (0.06, -0.0006, 0.6, 12345)
for _a in _ws_staff:
    _a.earnings = None
_ws_w1 = [a.wage_weight(_ws_alpha) for a in _ws_staff]
_ws_w2 = [a.wage_weight(_ws_alpha) for a in _ws_staff]
_ws_e = _ws_staff[0].earnings
_ws_staff[0].earnings = None
_ws_redraw = _ws_staff[0].wage_factor() and _ws_staff[0].earnings == _ws_e
_ws_spread = len({round(a.earnings, 12) for a in _ws_staff}) == len(_ws_staff)
_ws_money = [(a, a.money, a.last_wage, a.wage_paid) for a in _ws_staff]
_ws_bal, _ws_rev = _ws_firm.total_balance, _ws_firm.revenue
_ws_firm.revenue = _ws_firm.total_balance = 1000.0
_ws_firm.make_payment(sim.regions, 0.05, _ws_alpha, 0.0, 0.0)
_ws_gross = sum(a.wage_paid for a in _ws_staff)
_ws_split = all(abs(a.wage_paid / _ws_gross - w / sum(_ws_w1)) < 1e-9 for (a, _, _, _), w in zip(_ws_money, _ws_w1))
_ws_bill = abs(_ws_gross - _ws_firm.wages_paid) < 1e-9
for a, m, lw, wp in _ws_money:
    a.money, a.last_wage, a.wage_paid = m, lw, wp
_ws_firm.total_balance, _ws_firm.revenue = _ws_bal, _ws_rev
_ws_pi = {f.id: f.permanent_income for f in sim.families.values()}
_ws_tot = defaultdict(float)
for f in sim.families.values():
    if f.region_id is not None:
        _ws_tot[f.region_id] += f.permanent_income
sim.initial_income_by_weight()
_ws_tot2 = defaultdict(float)
for f in sim.families.values():
    if f.region_id is not None:
        _ws_tot2[f.region_id] += f.permanent_income
_ws_start = all(abs(_ws_tot2[r] - t) <= 1e-9 * max(1.0, abs(t)) for r, t in _ws_tot.items())
for f in sim.families.values():
    f.permanent_income = _ws_pi[f.id]
for a, e in _ws_keep:
    a.earnings = e
_ws_Agent.wage_profile = _ws_old
_ws_profile = sim.wage_profile()
check("Wage split: no profile = q ** alpha; weights fixed per agent and seed, firm pays its bill in the "
      "weights, start keeps area totals, Census row loads",
      _ws_off and _ws_w1 == _ws_w2 and bool(_ws_redraw) and _ws_spread and _ws_split and _ws_bill and _ws_start
      and len(_ws_profile) == 4 and _ws_profile[2] > 0,
      f"off {_ws_off} same {_ws_w1 == _ws_w2} redraw {bool(_ws_redraw)} spread {_ws_spread} split {_ws_split} "
      f"bill {_ws_bill} start {_ws_start} profile {_ws_profile}")

# Partner matching: a partner's level is drawn from the Census spouses of the other's level, the nearest
# level when none is left; the start keeps every adult once and the first adult of each family; marriages pair
# disjoint agents from the candidates
import numpy as _fm_np
from world.family_matching import SpouseEducation as _fm_SE
from world.own_account import level as _fm_level
from world.population import census_pairs as _fm_pairs
_fm_partners = [(a, a.partner) for a in sim.agents.values()]
_fm_se = _fm_SE(sim.geo.processing_acps, _fm_np.random.RandomState(7))
_fm_ad = [a for a in sim.agents.values() if a.age >= 25][:400]
_fm_by = defaultdict(list)
for _a in _fm_ad:
    _fm_by[_fm_level(_a)].append(_a)
_fm_lv1 = next(a for a in _fm_ad if _fm_level(a) == 1)
_fm_se.p[1] = _fm_np.array([0.0, 0.0, 0.0, 1.0])
_fm_got = _fm_se.pick(_fm_lv1, {4: [_fm_by[4][0]], 2: [_fm_by[2][0]]})
_fm_near = _fm_se.pick(_fm_lv1, {2: [_fm_by[2][0]], 1: [_fm_by[1][0]]})
_fm_ok_pick = _fm_level(_fm_got) == 4 and _fm_level(_fm_near) == 2
_fm_gen = sim.generator
_fm_old_sp = _fm_gen.spouses
_fm_gen.spouses = _fm_SE(sim.geo.processing_acps, _fm_np.random.RandomState(8))
_fm_fams = list(range(150))
_fm_out = _fm_gen.match_partners(list(_fm_ad), _fm_fams)
_fm_ok_start = (sorted(map(id, _fm_out)) == sorted(map(id, _fm_ad)) and _fm_out[:150] == _fm_ad[:150])
_fm_pr = _fm_pairs(sim, list(_fm_ad[:60]))
_fm_flat = [id(x) for p in _fm_pr for x in p]
_fm_ok_pairs = len(_fm_pr) == 30 and len(set(_fm_flat)) == 60 and set(_fm_flat) <= set(map(id, _fm_ad[:60]))
_fm_gen.spouses = _fm_old_sp
for _a, _p in _fm_partners:
    _a.partner = _p
check("Partner matching: drawn level taken, nearest when absent; start keeps adults and heads; marriages "
      "pair disjoint candidates", _fm_ok_pick and _fm_ok_start and _fm_ok_pairs,
      f"pick {_fm_ok_pick} start {_fm_ok_start} pairs {_fm_ok_pairs}")

# House values: rents keep the INITIAL_RENTAL_PRICE level at the FipeZAP yield; building cost per m² is the state's Sinapi at
# quality 2, the CUB low / high ratios at 1 / 4, halfway at 3; a builder's planned house costs that money in output at
# its price, plus land at LOT_COST of the value
import copy as _hv_copy
from agents import House as _hv_House
from agents.firm import ConstructionFirm as _hv_CF
from world.house_values import HouseValues as _hv_HV, UF as _hv_UF
_hv = _hv_HV(sim.PARAMS)
_hv_low, _hv_high = _hv.standards[1][0], _hv.standards[1][2]
_hv_rid = next(iter(sim.regions))
_hv_unit = _hv.sinapi[_hv_UF[int(_hv_rid[:2])]] / sim.PARAMS['REAIS_PER_MONEY_UNIT']
_hv_ok_level = (abs(_hv.price_scale * _hv.rent_ratio - sim.PARAMS['INITIAL_RENTAL_PRICE']) < 1e-12
                and abs(sim.rent_ratio - _hv.rent_ratio) < 1e-12
                and abs(_hv_House.price_scale - _hv.price_scale) < 1e-12)
_hv_ok_cost = (abs(_hv.cost_per_m2(_hv_rid, 2) - _hv_unit) < 1e-12
               and abs(_hv.cost_per_m2(_hv_rid, 1) - _hv_low * _hv_unit) < 1e-12
               and abs(_hv.cost_per_m2(_hv_rid, 4) - _hv_high * _hv_unit) < 1e-12
               and abs(_hv.cost_per_m2(_hv_rid, 3) - (1 + _hv_high) / 2 * _hv_unit) < 1e-12
               and 0.7 < _hv_low < 1 < _hv_high < 1.5
               and abs(_hv.build_cost(_hv_rid, 50, 2, _hv.mean_productivity) - 50 * _hv_unit) < 1e-12)
_hv_b = next(f for f in sim.firms.values() if isinstance(f, _hv_CF) and f.prices > 0)
_hv_b2 = _hv_copy.copy(_hv_b)
_hv_b2.building, _hv_b2.houses_for_sale, _hv_b2.monthly_planned_revenue = defaultdict(dict), [], []
_hv_b2.cash_flow, _hv_b2.land_schedule, _hv_b2.total_balance = {}, None, 1e9
_hv_reg = _hv_copy.copy(sim.regions[_hv_rid])
_hv_reg.licenses, _hv_reg.treasure = 1, defaultdict(float)
_hv.sinapi = {k: 1.0 for k in _hv.sinapi}
_hv_old = sim.house_values, _hv_House.price_scale
sim.house_values, _hv_House.price_scale = _hv, _hv.price_scale
_hv_b2.plan_house([_hv_reg], sim.PARAMS, sim, np.random.RandomState(3), 0)
sim.house_values, _hv_House.price_scale = _hv_old
_hv_plan = next(iter(_hv_b2.building.values()), None)
_hv_ok_plan = (_hv_plan is not None and abs(
    _hv_plan['cost'] * _hv_b2.prices - _hv.build_cost(_hv_rid, _hv_plan['size'], _hv_plan['quality'],
                                                      _hv_b2.productivity)) < 1e-9
               and abs(1e9 - _hv_b2.total_balance - _hv_House.step(_hv_rid, _hv_plan['quality']) * _hv_reg.index
                       * _hv_plan['size']
                       * _hv.price_scale * _hv_House.area_scale.get(_hv_rid, 1.0) * sim.PARAMS['LOT_COST']) < 1e-6)
check("House values: rent level kept, cost by Sinapi state and CUB standards, builder plans in money",
      _hv_ok_level and _hv_ok_cost and _hv_ok_plan,
      f"level {_hv_ok_level} cost {_hv_ok_cost} plan {_hv_ok_plan}")

# BUILD_VACANCY_SCOPE 'region': a builder values each region at its own vacancy, so with works at the house's value
# at the neutral vacancy factor only the region below VACANCY_PRICE_REFERENCE pays; 'acp': both regions at the
# vacancy of all houses (0 here), both pay
def _bv_choices(scope, draws=20):
    old = sim.house_values, _hv_House.__dict__['land_cost'], getattr(sim, 'build_vacancy', None), sim.seed.getstate()
    regs = []
    for rid in ('A', 'B'):
        r = _hv_copy.copy(sim.regions[_hv_rid])
        r.id, r.treasure = rid, defaultdict(float)
        regs.append(r)
    sim.house_values = SimpleNamespace(
        build_cost=lambda rid, size, q, prod: q * regs[0].index * size * _hv_House.scale(rid))
    _hv_House.land_cost = staticmethod(lambda rid, units, lot, index=None: 0.0)
    sim.build_vacancy = {'A': 0.30, 'B': 0.0}
    params = dict(sim.PARAMS, BUILD_VACANCY_SCOPE=scope)
    chosen = []
    for k in range(draws):
        b = _hv_copy.copy(_hv_b)
        b.building, b.houses_for_sale, b.monthly_planned_revenue = defaultdict(dict), [], []
        b.cash_flow, b.land_schedule, b.total_balance = {}, None, 1e9
        for r in regs:
            r.licenses = 1
        b.plan_house(regs, params, sim, np.random.RandomState(k), 0.0)
        plan = next(iter(b.building.values()), None)
        chosen.append(plan['region'] if plan else None)
    sim.house_values, _hv_House.land_cost, sim.build_vacancy = old[:3]
    sim.seed.setstate(old[3])
    if old[2] is None:
        del sim.build_vacancy
    return chosen


_bv_on, _bv_off = _bv_choices('region'), _bv_choices('acp')
check("BUILD_VACANCY_SCOPE 'region': builders plan only where the region's vacancy makes the project pay; 'acp' both",
      set(_bv_on) == {'B'} and {'A', 'B'} <= set(_bv_off), f"region {sorted(set(map(str, _bv_on)))}, "
      f"acp {sorted(set(map(str, _bv_off)))}")

# RENT_LEVEL 'census': the ACP factor brings the mean rent of the rented houses to the Census mean rent of its renters,
# and House.scale applies it on top of the national scale
_rl = _hv.census_rent_scale(sim.houses.values(), sim.regions)
_rl_census = pd.read_csv('input/rent_AP_2010.csv', sep=';').set_index('AREAP')
_rl_aps = [int(r) for r in sim.regions if int(r) in _rl_census.index]
_rl_target = ((_rl_census.loc[_rl_aps].renters * _rl_census.loc[_rl_aps].mean_rent).sum()
              / _rl_census.loc[_rl_aps].renters.sum() / sim.PARAMS['REAIS_PER_MONEY_UNIT'])
_rl_rents = [float(h.rent_data[0]) * _rl[h.region_id] for h in sim.houses.values()
             if h.rent_data is not None and h.family_id is not None]
_rl_saved = dict(_hv_House.area_scale)
_hv_House.area_scale = _rl
_rl_ok_scale = abs(_hv_House.scale(_rl_aps and str(_rl_aps[0]) or _hv_rid)
                   - _hv_House.price_scale * _rl.get(str(_rl_aps[0]), 1.0)) < 1e-12 if _rl_aps else False
_hv_House.area_scale = _rl_saved
check("Rent level 'census': mean rent of rented houses equals the Census mean rent of the ACP's renters",
      len(set(_rl.values())) == 1 and _rl_rents and abs(np.mean(_rl_rents) / _rl_target - 1) < 1e-9 and _rl_ok_scale,
      f"factor {set(_rl.values())}, model {np.mean(_rl_rents) if _rl_rents else 0:.4f} vs Census {_rl_target:.4f}")

# census_ap_rent: areas shrink toward their municipality by k = s2 / tau2, a lone area keeps its own mean, an area
# without sampled renters takes the municipal mean
from world.house_values import census_ap_rent as _car
_car_c = pd.DataFrame({'sampled': [100, 100, 0, 50], 'mean_rent': [200.0, 400.0, np.nan, 300.0],
                       'sd_rent': [100.0, 100.0, np.nan, 90.0]},
                      index=[1100015001001, 1100015001002, 1100015001003, 1100023001001])
_car_v = _car(_car_c, ['1100015001001', '1100015001002', '1100015001003', '1100023001001'])
_car_k = 100.0 ** 2 / (100.0 ** 2 - 2 * 100.0 ** 2 / 200)
check("census_ap_rent: areas shrink toward the municipal mean by the estimated k, a lone area keeps its own",
      abs(_car_v['1100015001001'] - (100 * 200 + _car_k * 300) / (100 + _car_k)) < 1e-9
      and abs(_car_v['1100015001002'] - (100 * 400 + _car_k * 300) / (100 + _car_k)) < 1e-9
      and _car_v['1100015001003'] == 300.0 and _car_v['1100023001001'] == 300.0, f"{_car_v}")

# RENT_LEVEL 'census_ap': same ACP mean rent, each area's factor proportional to its shrunk Census rent over its
# expected quality x index (label classes)
_ra_steps = _hv_House.steps
_hv_House.steps = {}
_ra = _hv.census_rent_scale(sim.houses.values(), sim.regions, 'ap')
_hv_House.steps = _ra_steps
_ra_rents = [float(h.rent_data[0]) * _ra[h.region_id] for h in sim.houses.values()
             if h.rent_data is not None and h.family_id is not None]
_ra_rent = _car(_rl_census, list(sim.regions))
_ra_sh = pd.read_csv('input/dpp_2010_quali.csv', dtype={'areap': str}).set_index('areap')
_ra_q = _ra_sh[['DPP0', 'DPP1', 'DPP2', 'DPP3', 'DPP4', 'DPP5']] @ np.array([.5, 1, 2, 3, 4, 5])
_ra_ratio = [_ra[r] * _ra_q[r] * sim.regions[r].index / _ra_rent[r] for r in _ra]
check("Rent level 'census_ap': ACP mean rent kept, factors proportional to Census rent / (quality x index)",
      len(_ra) == len(sim.regions) and len(set(_ra.values())) > 1 and abs(np.mean(_ra_rents) / _rl_target - 1) < 1e-9
      and max(_ra_ratio) / min(_ra_ratio) - 1 < 1e-9,
      f"{len(_ra)} of {len(sim.regions)} areas, model {np.mean(_ra_rents):.4f} vs Census {_rl_target:.4f}")

# HOUSING_BIDDING 'filatova': bids, highest bid wins, a failed buy passes the house on, losers bid again
from markets.housing import HousingMarket as _HB
import random as _hb_random
_hb_terms = lambda s, m: (s, m, 1.3, .7, 1.15, .8, True)
check("HousingMarket.bid: means capped at 1.3 x ask, savings when they reach only 0.7 of it, None below",
      _HB.bid(_cd_ns(price=100.0), _hb_terms(200.0, 200.0)) == 130.0
      and _HB.bid(_cd_ns(price=100.0), _hb_terms(50.0, 110.0)) == 110.0
      and _HB.bid(_cd_ns(price=100.0), _hb_terms(80.0, 80.0)) == 80.0
      and _HB.bid(_cd_ns(price=100.0), _hb_terms(60.0, 60.0)) is None)


class _HBStub(_HB):
    """buy() succeeds unless the family is in `refuse`; records (family, house) in order"""
    def __init__(self, refuse=()):
        super().__init__()
        self.refuse, self.calls = set(refuse), []

    def buy(self, family, house, for_sale, sim, vacancy, terms):
        self.calls.append((family.name, house.id, round(self.bid(house, terms), 6)))
        return family.name not in self.refuse

    @staticmethod
    def terms(family, sim):
        return _hb_terms(family.means, family.means)


_hb_h = [_cd_ns(id=i, price=p, is_occupied=False) for i, p in ((1, 100.0), (2, 90.0))]
_hb_f = [_cd_ns(name='poor', means=105.0), _cd_ns(name='rich', means=125.0), _cd_ns(name='mid', means=95.0)]
_hb_sim = _cd_ns(PARAMS={'SIZE_MARKET': 5}, seed=_hb_random.Random(0))
_hb = _HBStub()
_hb.bidding(_hb_f, list(_hb_h), _hb_sim, 0.1)
_hb2 = _HBStub(refuse={'rich'})
_hb2.bidding(_hb_f, list(_hb_h), _cd_ns(PARAMS={'SIZE_MARKET': 5}, seed=_hb_random.Random(0)), 0.1)
check("HOUSING_BIDDING 'filatova': tightness (NB - NS) / (NB + NS) at least zero; 3 buyers for 2 houses cap bids at "
      "1.2 x ask; the highest bid gets the house, the loser bids next round; a refused buy passes the house on",
      abs(_HB.tightness(3, 2) - .2) < 1e-12 and _HB.tightness(2, 5) == 0.0
      and _hb.calls == [('rich', 1, 120.0), ('poor', 2, 105.0)]
      and _hb2.calls == [('rich', 1, 120.0), ('poor', 1, 105.0), ('rich', 2, 108.0), ('mid', 2, 95.0)],
      f"{_hb.calls} / {_hb2.calls}")

# HOUSING_SEARCH 'means': means with a loan capped at savings / (1 - cap), houses drawn among those within means
def _hs_terms(search, savings=10.0, smw=100.0):
    _p = {'CAPPED_TOP_VALUE': 1.3, 'CAPPED_LOW_VALUE': .7, 'MAX_LOAN_TO_VALUE': .8, 'MAX_LOAN_TO_VALUE_FGTS': .84,
          'MAX_LOAN_TO_VALUE_SBPE': .9, 'HOUSING_PURCHASE': 'occupy', 'HOUSING_SEARCH': search}
    _fam = _cd_ns(savings=savings, bank_savings=0.0, savings_with_loan=smw, loan_rate='fgts')
    return _HB.terms(_fam, _cd_ns(PARAMS=_p)), _cd_ns(PARAMS=_p)


_hs_t, _hs_sim = _hs_terms('means')
_hs_prices = [p / 10 for p in range(300, 625)]
_hs_paid = [p * _hs_t[4] if _hs_t[1] / p > _hs_t[2] else (_hs_t[1] + p) / 2 for p in _hs_prices]
_hs_h = [_cd_ns(id=1, price=50.0, is_occupied=False), _cd_ns(id=2, price=70.0, is_occupied=False),
         _cd_ns(id=3, price=40.0, is_occupied=True)]
check("HOUSING_SEARCH 'means': savings 10 at an 0.84 cap give means 62.5 (100 under 'sample'); every price buy() "
      "would pay passes the cap; only the vacant house within means is drawn from; 'sample' and cash buyers unchanged",
      abs(_hs_t[1] - 62.5) < 1e-9 and _hs_terms('sample')[0][1] == 100.0
      and _hs_terms('means', savings=120.0, smw=150.0)[0][1] == 150.0
      and _hs_terms('means', savings=-1.0)[0][1] == -1.0
      and max((pd_ - 10.0) / pd_ for pd_ in _hs_paid) <= .84 + 1e-12
      and [h.id for h in _HB().reachable(_hs_h, _hs_t, _hs_sim)] == [1]
      and _HB().reachable(_hs_h, _hs_terms('sample')[0], _hs_terms('sample')[1]) is _hs_h,
      f"means {_hs_t[1]}, max loan share {max((pd_ - 10.0) / pd_ for pd_ in _hs_paid):.4f}")

# FGTS_FUNDS 'data': a month's FGTS money is the file's money per resident / κ / 12 x the model's residents
_ff_t = pd.read_csv('input/fgts_money_pc.csv', sep=';')
_ff_v = _ff_t.set_index(['cod_mun', 'year']).money_pc
_ff_m = _HB()
_ff_sim = lambda y: _cd_ns(PARAMS={'REAIS_PER_MONEY_UNIT': 1000}, clock=_cd_ns(year=y))
_ff_last = int(_ff_t.year.max())
check("FGTS_FUNDS 'data': Senador Canedo 2013 with 1,200 residents gets money_pc / 1,000 / 12 x 1,200; years past "
      "the file take its last; a municipality missing from the file gets 0",
      abs(_ff_m.fgts_money_month(_ff_sim(2013), 522045, 1200) - _ff_v[(522045, 2013)] / 1000 / 12 * 1200) < 1e-12
      and abs(_ff_m.fgts_money_month(_ff_sim(_ff_last + 5), 522045, 1200)
              - _ff_v[(522045, _ff_last)] / 1000 / 12 * 1200) < 1e-12
      and _ff_m.fgts_money_month(_ff_sim(2013), 999999, 1200) == 0.0,
      f"{_ff_m.fgts_money_month(_ff_sim(2013), 522045, 1200):.4f}")

# FGTS_ACCOUNT: deposits from the labour tax into formal workers' accounts, withdrawals, use in a purchase
from world.fgts import FgtsAccounts as _FA
from collections import defaultdict as _fa_dd
import random as _fa_random
_fa_sim = _cd_ns(mun_to_regions={'2211001': set()}, seed=_fa_random.Random(0), ledger=_fa_dd(float),
                 clock=_cd_ns(days=1), PARAMS={'FGTS_DEPOSIT_RATE': .08, 'SALARY_SHARE': .789, 'FGTS_MIN_MONTHS': 36})
_fa = _FA(_fa_sim)
_fa_w = [_cd_ns(formal=True, fgts=0.0, fgts_months=34, money=0.0, qualification=10) for _ in range(2)]
_fa_w[1].formal = False
_fa_dep = [_fa.deposit(w, 10.0) for w in _fa_w]
_fa_after_dep = _fa_sim.ledger['fgts_accounts']
_fa_fam = _cd_ns(owned_houses=[], members={1: _fa_w[0]}, savings=1.0)
_fa_short = _fa.available(_fa_fam)
_fa_w[0].fgts_months = 36
_fa_avail = _fa.available(_fa_fam)
_fa_owner = _fa.available(_cd_ns(owned_houses=['h'], members={1: _fa_w[0]}, savings=0.0))
_fa.use(_fa_fam)
_fa_x = _cd_ns(formal=True, fgts=2.0, fgts_months=40, money=1.0)
_fa.release(_fa_x)
_fa_firm = _cd_ns(region_id='2211001001', sector='Manufacturing', own_account=False)
_fa_share = _fa.formal_share(_fa_firm, _cd_ns(qualification=10))
_fa_pool_hire = _cd_ns(formal=True, qualification=10)
_fa.hire(_cd_ns(region_id='2211001001', sector='Trade', own_account=True), _fa_pool_hire)
check("FGTS_ACCOUNT: 0.08 x 0.789 of a formal employee's gross pay goes to the account and out through the ledger, "
      "none for an informal one; balances count in a purchase after 36 months and not for a family owning a house; "
      "use moves them to savings, release to the wallet, both back through the ledger; pools hire no one formal",
      abs(_fa_dep[0] - .6312) < 1e-12 and _fa_dep[1] == 0.0 and _fa_w[0].fgts_months == 36
      and abs(_fa_after_dep + .6312) < 1e-12 and _fa_short == 0 and abs(_fa_avail - .6312) < 1e-12
      and _fa_owner == 0 and abs(_fa_fam.savings - 1.6312) < 1e-12 and _fa_w[0].fgts == 0.0
      and _fa_x.money == 3.0 and _fa_x.fgts == 0.0 and not _fa_x.formal
      and abs(_fa_sim.ledger['fgts_accounts'] - 2.0) < 1e-12 and 0 < _fa_share < 1 and not _fa_pool_hire.formal,
      f"deposit {_fa_dep}, ledger {_fa_sim.ledger['fgts_accounts']:.4f}, Teresina manufacturing level 3 {_fa_share:.3f}")

# Loan.prepay: the amount pays the last instalments at their discounted value, so the remaining principal falls by
# the amount and the term shortens
_lp = Loan(100.0, .01, 24, None, loan_type='recursos_fgts', table_type='price')
_lp.age = 3
from agents.bank import Central as _LC
_lp_before = _LC.outstanding_principal(None, _lp)
_lp_used = _lp.prepay(30.0)
_lp_after = _LC.outstanding_principal(None, _lp)
check("Loan.prepay: 30 cuts the remaining principal by 30 and zeroes the last instalments",
      abs(_lp_used - 30.0) < 1e-9 and abs(_lp_before - _lp_after - 30.0) < 1e-6 and _lp.payment[-1] == 0
      and _lp.payment[3] > 0, f"used {_lp_used}, principal {_lp_before:.4f} -> {_lp_after:.4f}")

# FgtsAccounts.amortize: eligible balances pay down an FGTS loan, then not again for 24 months
_am_clock = _cd_ns(year=2015, months=1, days=1)
_am_sim = _cd_ns(mun_to_regions={'2211001': set()}, seed=_fa_random.Random(0), ledger=_fa_dd(float), clock=_am_clock,
                 PARAMS={'FGTS_DEPOSIT_RATE': .08, 'SALARY_SHARE': .789, 'FGTS_MIN_MONTHS': 36})
_am = _FA(_am_sim)
_am_a = _cd_ns(fgts=10.0, fgts_months=40)
_am_b = _cd_ns(fgts=5.0, fgts_months=10)
_am_fam = _cd_ns(members={1: _am_a, 2: _am_b}, fgts_amortized=None)
_am_loan = Loan(100.0, .01, 24, None, loan_type='recursos_fgts', table_type='price')
_am_used = _am.amortize(_am_fam, _am_loan)
_am_a.fgts = 4.0
_am_clock.year, _am_clock.months = 2016, 12
_am_again = _am.amortize(_am_fam, _am_loan)
check("FgtsAccounts.amortize: only the 36-month member's 10 pays down the loan, no account flow, nothing within "
      "24 months",
      abs(_am_used - 10.0) < 1e-9 and _am_a.fgts == 4.0 and _am_b.fgts == 5.0 and _am_again == 0.0
      and abs(_am_sim.ledger['fgts_accounts'] + _am_sim.ledger['fgts_sbpe_repaid']) < 1e-12
      and _am.flows['amortization'] == 10.0, f"{_am_used} {_am_again} {dict(_am_sim.ledger)}")

# HOUSE_CLASS_VALUES: House.step is the label without tables, the ACP's Census step with them; the tables hold
# every class for Teresina, class 2 at 2, and steps rising from class 2 to 5
from agents.house import House as _HC
from world.house_values import class_tables as _ct
_hc_saved = _HC.steps, _HC.rooms, _HC.build_mix
_HC.steps = {}
_hc_label = _HC.step('2211001000000', 3)
_hc_steps, _hc_rooms = _ct()
_HC.steps = _hc_steps
_hc_t = {q: _HC.step('2211001000000', q) for q in [.5, 1, 2, 3, 4, 5]}
_HC.steps = {}
check("HOUSE_CLASS_VALUES: label without tables; Teresina steps from the Census, class 2 = 2, 2 < 4 < 5, rooms for "
      "every class",
      _hc_label == 3 and _hc_t[2] == 2.0 and _hc_t[2] < _hc_t[4] < _hc_t[5]
      and set(_hc_rooms['2211001']) == {.5, 1, 2, 3, 4, 5}, f"{_hc_t}")

# HOUSE_CLASS_VALUES 'census' build mix: classes 2-5 at their stock shares (classes .5 and 1 left out), m² per room
# = stock size over class mean rooms; none without the tables
class _BmH:
    def __init__(self, q, size):
        self.quality, self.size, self.region_id = q, size, '2211001000000'
_bm_stock = [_BmH(.5, 30.0), _BmH(1, 60.0), _BmH(2, 70.0), _BmH(2, 70.0), _BmH(3, 80.0), _BmH(5, 150.0)]
_HC.steps, _HC.rooms = _hc_steps, _hc_rooms
_HC.set_build_mix(_bm_stock)
_bm = _HC.build_mix
_bm_mr = {q: np.average(r, weights=w) for q, (r, w) in _hc_rooms['2211001'].items()}
_bm_m2 = sum(h.size for h in _bm_stock) / sum(_bm_mr[h.quality] for h in _bm_stock)
_HC.steps, _HC.rooms = {}, {}
_HC.set_build_mix(_bm_stock)
_bm_none = _HC.build_mix
_HC.steps, _HC.rooms, _HC.build_mix = _hc_saved
check("HOUSE_CLASS_VALUES build mix: classes 2-5 at shares .5/.25/0/.25, m² per room from the stock, none without "
      "tables",
      _bm['classes'] == [2, 3, 4, 5] and np.allclose(_bm['p'], [.5, .25, 0, .25])
      and abs(_bm['m2_per_room'] - _bm_m2) < 1e-9 and _bm_none is None, f"{_bm['p']} {_bm['m2_per_room']}")

# FGTS_FUNDS_CARRY: unlent money stays within the year, a new year starts from its own month
_fc = _HB()
_fc_f = {(2013, 1): {'recursos_fgts': 0.0}, (2014, 1): {'recursos_fgts': 0.0}}
_fc_f[(2013, 1)]['recursos_fgts'] = _fc.carry_fgts(_fc_f, 2013, 1, 5.0)
_fc_f[(2013, 1)]['recursos_fgts'] -= 3.0
_fc_feb = _fc.carry_fgts(_fc_f, 2013, 1, 5.0)
_fc_f[(2014, 1)]['recursos_fgts'] = 99.0
_fc_jan = _fc.carry_fgts(_fc_f, 2014, 1, 5.0)
check("FGTS_FUNDS_CARRY: 5 a month, 3 lent in January, February holds 7; the next January holds its own 5",
      _fc_feb == 7.0 and _fc_jan == 5.0, f"{_fc_feb} {_fc_jan}")

# FGTS_INITIAL_YEARS: at the first payroll a formal employee also gets that many years of its deposit, no ledger flow
_fi_clock = _cd_ns(days=1)
_fi_sim = _cd_ns(mun_to_regions={'2211001': set()}, seed=_fa_random.Random(0), ledger=_fa_dd(float), clock=_fi_clock,
                 PARAMS={'FGTS_DEPOSIT_RATE': .08, 'SALARY_SHARE': .789, 'FGTS_MIN_MONTHS': 36,
                         'FGTS_INITIAL_YEARS': 3.05})
_fi = _FA(_fi_sim)
_fi_w = _cd_ns(formal=True, fgts=0.0, fgts_months=0)
_fi.deposit(_fi_w, 10.0)
_fi_first = (_fi_w.fgts, _fi_w.fgts_months)
_fi_clock.days = 2
_fi.deposit(_fi_w, 10.0)
check("FGTS_INITIAL_YEARS: the first payroll adds 3.05 x 12 deposits to the balance and 37 months, later months one "
      "deposit; the ledger sees only the deposits",
      abs(_fi_first[0] - .6312 * (3.05 * 12 + 1)) < 1e-9 and _fi_first[1] == 38
      and abs(_fi_w.fgts - .6312 * (3.05 * 12 + 2)) < 1e-9 and _fi_w.fgts_months == 39
      and abs(_fi_sim.ledger['fgts_accounts'] + 2 * .6312) < 1e-9,
      f"first {_fi_first}, then {_fi_w.fgts:.4f}/{_fi_w.fgts_months}")

# House.land_cost: without land_base, LOT_COST of the value; with it, value - (1 - lot) x value at the ACP factor,
# at least zero, so value - land is the same in every region above the floor
_lc_saved = dict(_hv_House.area_scale), dict(_hv_House.land_base)
_hv_House.area_scale, _hv_House.land_base = {'A': 1.0, 'B': 1.5, 'C': .5}, {}
_lc_legacy = abs(_hv_House.land_cost('B', 10.0, .15) - 10.0 * _hv_House.price_scale * 1.5 * .15) < 1e-9
_hv_House.land_base = {'A': 1.0, 'B': 1.0, 'C': 1.0}
_lc_margin = [10.0 * _hv_House.scale(r) - _hv_House.land_cost(r, 10.0, .15) for r in 'AB']
check("House.land_cost: legacy share without land_base; with it the margin is the same above the ACP level, "
      "and land is never negative",
      _lc_legacy and abs(_lc_margin[0] - _lc_margin[1]) < 1e-6 * abs(_lc_margin[0])
      and abs(_hv_House.land_cost('A', 10.0, .15) - 10.0 * _hv_House.price_scale * .15) < 1e-9
      and _hv_House.land_cost('C', 10.0, .15) == 0.0, f"margins {_lc_margin}")
# LAND_RULE 'residual': the reference is the same house (size x quality 10) at the ACP factor and land_index, so
# value - land is the same at every index above the reference, land at the reference is LOT_COST of it, and zero
# below (1 - lot) of it
_lc_index = _hv_House.land_index
_hv_House.land_index = 1.0
_lc_res = [10.0 * i * _hv_House.scale(r) - _hv_House.land_cost(r, 10.0 * i, .15, i) for r, i in (('A', 1.2), ('B', 1.5))]
check("House.land_cost residual: the margin is the same at every index and factor above the reference, LOT_COST "
      "of the value at the reference, zero below it",
      abs(_lc_res[0] - _lc_res[1]) < 1e-6 * abs(_lc_res[0])
      and abs(_hv_House.land_cost('A', 10.0, .15, 1.0) - 10.0 * _hv_House.price_scale * .15) < 1e-9
      and _hv_House.land_cost('A', 8.0, .15, .8) == 0.0, f"margins {_lc_res}")
_hv_House.land_index = _lc_index
_hv_House.area_scale, _hv_House.land_base = _lc_saved

# Marriage: the population counters follow every agent who moves to another household
def _mp_gap():
    actual = defaultdict(int)
    for a in sim.agents.values():
        actual[a.family.region_id] += 1
    return {r: sim.reg_pops[r] - actual[r] for r in set(actual) | set(sim.reg_pops)}


_mp_before, _mp_mun = _mp_gap(), dict(sim.mun_pops)
_mp_check = sim.PARAMS['MARRIAGE_CHECK_PROBABILITY']
_mp_p = {a.id: a.p_marriage for a in sim.agents.values()}
sim.PARAMS['MARRIAGE_CHECK_PROBABILITY'] = 1
for a in sim.agents.values():
    a.p_marriage = 1 if a.age >= 21 else 0
_mp_regions = {i: a.family.region_id for i, a in sim.agents.items()}
_pp.marriage(sim)
_mp_moved = sum(a.family.region_id != _mp_regions[i] for i, a in sim.agents.items())
sim.PARAMS['MARRIAGE_CHECK_PROBABILITY'] = _mp_check
for a in sim.agents.values():
    a.p_marriage = _mp_p[a.id]
_mp_after = _mp_gap()
check("Marriage: population counters follow the agents who move",
      _mp_moved > 0 and all(_mp_after[r] == _mp_before.get(r, 0) for r in _mp_after)
      and sum(sim.mun_pops.values()) == sum(_mp_mun.values()),
      f"moved {_mp_moved}, gap changed in "
      f"{sum(_mp_after[r] != _mp_before.get(r, 0) for r in _mp_after)} regions")

# TAX_RATES 'data': the 2010 rates replace the TAX_* values; a sale pays its seller's sector rate, a sale to the rest of
# Brazil too, collected in the seller's region
from agents.firm import Firm as _tx_Firm
_tx_params = dict(sim.PARAMS, TAX_RATES='data', PROCESSING_ACPS=['GOIANIA'])
_tx_stub = SimpleNamespace(PARAMS=_tx_params)
Simulation.tax_data(_tx_stub)
_tx_rates = pd.read_csv('input/taxes_2010.csv', sep=';').set_index('tax').rate
_tx_prod = pd.read_csv('input/product_tax_2010.csv', sep=';').set_index('sector')
_tx_share = pd.read_csv('input/tax_shares_2010.csv', sep=';').set_index('acp')
_tx_ok_params = (np.isclose(_tx_params['TAX_LABOR'], _tx_rates['labour']) and np.isclose(_tx_params['TAX_FIRM'], _tx_rates['firm'])
                 and np.isclose(_tx_params['TAX_RENT'], _tx_rates['rent'])
                 and np.isclose(_tx_params['TAX_PROPERTY'], _tx_share.loc['GOIANIA', 'iptu_rate']))
_tx_f = _hv_copy.copy(next(f for f in sim.firms.values() if f.sector == 'Manufacturing' and not f.pool))
_tx_f.inventory = {0: _hv_copy.copy(_tx_f.inventory[0])}
_tx_f.inventory[0].quantity, _tx_f.inventory[0].price = 1e9, 1.0
_tx_f.revenue, _tx_f.total_balance, _tx_f.amount_sold, _tx_f.unmet_quantity = 0.0, 0.0, 0.0, 0.0
_tx_collected = []
_tx_regions = {_tx_f.region_id: SimpleNamespace(collect_taxes=lambda amount, key: _tx_collected.append(amount))}
_tx_f.sale(100.0, _tx_regions, 0.15, _tx_f.region_id, True)
_tx_domestic = _tx_f.revenue
_tx_f.sale(100.0, _tx_regions, 0.15, 'elsewhere', False, external=True)
_tx_rate = _tx_prod.loc['Manufacturing', 'domestic']
_tx_ok_sale = (np.isclose(_tx_domestic, 100 * (1 - _tx_rate)) and np.isclose(_tx_f.revenue, 2 * _tx_domestic)
               and np.allclose(_tx_collected, [100 * _tx_rate] * 2))
_tx_Firm.product_tax = _tx_Firm.product_tax_sales = None
check("Tax rates 'data': 2010 labour, firm, rent and IPTU rates; sales taxed at the seller's sector rate, exports too",
      _tx_ok_params and _tx_ok_sale, f"params {_tx_ok_params} sale {_tx_ok_sale}")

# TAX_ROUTING 'data': a region receives a month of its municipality's observed FPM per resident from outside; the taxes
# pooled 'equally' leave the ACP
_tx_funds = sim.funds
_tx_routing = getattr(_tx_funds, 'routing', False)
_tx_fpm = pd.read_csv('input/fpm_real_pc.csv', sep=';')
_tx_funds.fpm_pc = {(str(r.cod), int(r.ano)): r.fpm_pc for r in _tx_fpm.itertuples()}
_tx_funds.fpm_last_year = int(_tx_fpm.ano.max())
_tx_rid = next(r for r in sim.regions if (r[:7], 2012) in _tx_funds.fpm_pc)
_tx_pop = {r: 0 for r in sim.regions}
_tx_pop[_tx_rid] = 1000
_tx_ledger = sim.ledger['public_transfers'], sim.ledger['public_taxes_out']
_tx_pending = _tx_funds.pending_public_money[_tx_rid]['fpm']
_tx_funds.routing = True
_tx_funds.observed_fpm(sim.regions, _tx_pop, 2012)
_tx_got = _tx_funds.pending_public_money[_tx_rid]['fpm'] - _tx_pending
_tx_funds.equally(10.0, sim.regions, _tx_pop, 1000)
_tx_expected = _tx_funds.fpm_pc[(_tx_rid[:7], 2012)] / 12 / sim.PARAMS['REAIS_PER_MONEY_UNIT'] * 1000
_tx_ok_route = (np.isclose(_tx_got, _tx_expected)
                and np.isclose(sim.ledger['public_transfers'] - _tx_ledger[0], _tx_expected)
                and np.isclose(sim.ledger['public_taxes_out'] - _tx_ledger[1], -10.0))
_tx_funds.routing = _tx_routing
_tx_funds.pending_public_money[_tx_rid]['fpm'] = _tx_pending
sim.ledger['public_transfers'], sim.ledger['public_taxes_out'] = _tx_ledger
check("Tax routing 'data': observed FPM per resident paid in from outside; 'equally' taxes leave the ACP",
      _tx_ok_route, f"FPM {_tx_got:.4f} vs {_tx_expected:.4f}")

# MARRIAGE 'census': yearly rates read as monthly probabilities
_un_rates = _pp.UnionRates()
_un_w = next(a for a in sim.agents.values() if a.gender.lower() == 'female' and 25 <= a.age < 30)
_un_t = pd.read_csv('input/union_rates_2010.csv', sep=';').set_index(['sex', 'age'])
check("Unions: monthly probabilities from the yearly Census and Registro Civil rates",
      abs(_un_rates.p(_un_w, 'formation') - (1 - (1 - _un_t.loc[('female', 25), 'formation']) ** (1 / 12))) < 1e-12
      and abs(_un_rates.p(_un_w, 'separation') - (1 - (1 - _un_t.loc[('female', 25), 'separation']) ** (1 / 12)))
      < 1e-12 and _un_rates.p(next(a for a in sim.agents.values() if a.age < 15), 'formation') == 0)

# MARRIAGE 'census': the second adult is a partner of the other sex, nearest in age, at the Census couple share
_un_adults = sorted((a for a in sim.agents.values() if a.age > 21), key=lambda a: a.id)
_un_fams = list(sim.families.values())[:len(_un_adults) // 2]
_un_mode = sim.PARAMS['MARRIAGE']
sim.PARAMS['MARRIAGE'] = 'census'
_un_partners = [(a, a.partner) for a in sim.agents.values()]
for a in _un_adults:
    a.partner = None
_un_order = sim.generator.match_partners(list(_un_adults), _un_fams)
_un_heads = _un_order[:len(_un_fams)]
_un_linked = [h for h in _un_heads if h.partner is not None]
_un_share = len(_un_linked) / len(_un_heads)
_un_gap = float(np.median([abs(h.age - h.partner.age) for h in _un_linked])) if _un_linked else np.inf
check("Unions: start couples of the other sex, near in age, at the Census couple share",
      all(h.partner.partner is h and h.gender.lower() != h.partner.gender.lower() for h in _un_linked)
      and abs(_un_share - sim.generator.couple_share) < 0.1 and _un_gap <= 3,
      f"share {_un_share:.2f} vs {sim.generator.couple_share:.2f}, median age gap {_un_gap}")
for a, p in _un_partners:
    a.partner = p

# MARRIAGE 'census': a separating man leaves with half the savings; the woman keeps the children and the house
_un_fam = next((f for f in sim.families.values() if f.house is not None
                and sorted(m.gender.lower() for m in f.members.values() if m.age > 21) == ['female', 'male']
                and any(m.age < 18 for m in f.members.values())), None)
# The rental market lets only family-owned vacant houses: one is handed to another family, as a sale would
_un_vacant = [h for h in sim.houses.values() if h.family_id is None and h.family_owner]
if _un_fam is not None and not _un_vacant:
    _un_h = next((h for h in sim.houses.values() if h.family_id is None and h.owner_id in sim.firms), None)
    _un_owner = next((f for f in sim.families.values() if f is not _un_fam), None)
    if _un_h is not None and _un_owner is not None:
        if _un_h in sim.firms[_un_h.owner_id].houses_for_sale:
            sim.firms[_un_h.owner_id].houses_for_sale.remove(_un_h)
        _un_h.owner_id, _un_h.family_owner = _un_owner.id, True
        _un_owner.owned_houses.append(_un_h)
        _un_vacant = [_un_h]
if _un_fam is not None and _un_vacant:
    _un_woman = next(m for m in _un_fam.members.values() if m.age > 21 and m.gender.lower() == 'female')
    _un_man = next(m for m in _un_fam.members.values() if m.age > 21 and m.gender.lower() == 'male')
    _un_woman.partner, _un_man.partner = _un_man, _un_woman
    _un_fam.savings, _un_fam.bank_savings = 10.0, 0.0
    if sim.central.wallet.get(_un_fam):
        _un_fam.savings += sim.central.withdraw(_un_fam, sim.clock.year, sim.clock.months)
    _un_kids, _un_house, _un_sav = [m for m in _un_fam.members.values() if m.age < 18], _un_fam.house, _un_fam.savings
    _mp_before = _mp_gap()
    _pp.separate(sim, _un_woman)
    _un_new = _un_man.family
    check("Unions: separation sends the man out with half the savings, the children and house stay with the woman",
          _un_new is not _un_fam and _un_new.house is not None and _un_fam.house is _un_house
          and all(k.family is _un_fam for k in _un_kids) and _un_woman.partner is None and _un_man.partner is None
          and abs(_un_fam.savings - _un_sav / 2) < 1e-9
          and (_un_new.house.owner_id == _un_new.id or abs(_un_fam.savings + _un_new.savings - _un_sav) < 1e-9)
          and all(_mp_gap()[r] == _mp_before.get(r, 0) for r in _mp_gap()),
          f"new {_un_new is not _un_fam}, savings {_un_fam.savings:.3f} + {_un_new.savings:.3f} of {_un_sav:.3f}")
else:
    check("Unions: separation (no couple with children or no vacant house to test it)", False)

# MARRIAGE 'census': a young adult living with one parent lives with another adult; a lone adult does not
_un_lone = next((f for f in sim.families.values() if len(f.members) == 1
                 and next(iter(f.members.values())).age >= 21), None)
_un_single_parent = next((f for f in sim.families.values()
                          if sum(m.age >= 21 for m in f.members.values()) == 1
                          and any(18 <= m.age < 21 for m in f.members.values())), None)
if _un_lone is not None and _un_single_parent is not None:
    _un_young = next(m for m in _un_single_parent.members.values() if 18 <= m.age < 21)
    _un_parent = next(m for m in _un_single_parent.members.values() if m.age >= 21)
    check("Unions: living with other adults counts the other members, not the agent",
          _pp.lives_with_adults(_un_young) and not _pp.lives_with_adults(_un_parent)
          and not _pp.lives_with_adults(next(iter(_un_lone.members.values()))))
else:
    check("Unions: living with other adults (no lone adult or single parent of an 18-20 year old to test it)", False)

# MARRIAGE 'census': unions pair women and men not in a union; a death leaves the partner single
_un_p = _pp.UnionRates.p
_pp.UnionRates.p = lambda self, agent, kind: (agent.age >= 18) * (kind == 'formation')
sim.union_rates = None
_un_before = {a.id: a.partner for a in sim.agents.values()}
_mp_before = _mp_gap()
_pp.unions(sim)
_pp.UnionRates.p = _un_p
_un_pairs = [a for a in sim.agents.values() if a.partner is not None and _un_before[a.id] is None]
_un_new_gap = float(np.median([abs(a.age - a.partner.age) for a in _un_pairs])) if _un_pairs else np.inf
check("Unions: new couples are a woman and a man not in a union before, near in age, sharing a household",
      len(_un_pairs) > 0 and all(a.partner.partner is a and a.gender.lower() != a.partner.gender.lower()
                                 and a.family is a.partner.family for a in _un_pairs)
      and _un_new_gap <= 3 and all(_mp_gap()[r] == _mp_before.get(r, 0) for r in _mp_gap()),
      f"{len(_un_pairs)} partnered, median age gap {_un_new_gap}")
_un_dead = _un_pairs[0]
_un_alive = _un_dead.partner
sim.demographics.die(sim, _un_dead)
check("Unions: a death leaves the partner single", _un_alive.partner is None and _un_dead.partner is None)
sim.PARAMS['MARRIAGE'] = _un_mode

print("\n── Labour flows and own-account pools ───────────────────────────────")
from markets.labor import labour_flows
from world.firms import SECTOR_PRODUCTIVITY as _lf_sp
from world.own_account import level as _lf_level, LEVELS as _lf_levels
_lf_sep, _lf_find = labour_flows()
check("LABOUR_FLOWS 'data': monthly separation and job-finding rates are probabilities, finding above separation",
      0 < _lf_sep < _lf_find < 1, f"separation {_lf_sep:.4f}, job finding {_lf_find:.4f}")
_lf_sep_l, _lf_find_l = labour_flows(by_level=True)
check("LABOUR_FLOWS 'education': both rates for levels 1-4, probabilities, finding above separation in each level",
      sorted(_lf_sep_l) == sorted(_lf_find_l) == [1, 2, 3, 4]
      and all(0 < _lf_sep_l[k] < _lf_find_l[k] < 1 for k in _lf_sep_l), f"{_lf_sep_l} {_lf_find_l}")
check("LABOUR_FLOWS 'education': graduates separate least (PME 2010)", min(_lf_sep_l, key=_lf_sep_l.get) == 4,
      f"{_lf_sep_l}")
# Layoffs under LABOUR_FLOWS 'education' follow Firm.layoff_weight, with either generator the labour market passes
import random as _lf_random
from types import SimpleNamespace as _lf_ns
from agents.firm import Firm as _lf_Firm
_lf_saved = _lf_Firm.layoff_weight
_lf_saved_fgts, _lf_Firm.fgts = _lf_Firm.fgts, None
_lf_Firm.layoff_weight = staticmethod(lambda a: 1.0 if a.id == 'b' else 0.0)
_lf_ok = True
for _lf_gen in (np.random.RandomState(0), _lf_random.Random(0)):
    _lf_staff = {k: _lf_ns(id=k, firm_id=1, set_commute=lambda *x: None) for k in 'abc'}
    _lf_dummy = _lf_ns(employees=_lf_staff)
    _lf_Firm.fire(_lf_dummy, _lf_gen)
    _lf_ok = _lf_ok and sorted(_lf_dummy.employees) == ['a', 'c']
_lf_Firm.layoff_weight = _lf_saved
_lf_Firm.fgts = _lf_saved_fgts
check("LABOUR_FLOWS 'education': a layoff draws the employee by Firm.layoff_weight", _lf_ok)
# QUALIFICATION_SCORE: the qualification term of the hiring score, candidates equal in all else
from markets.labor import LaborMarket as _qs_LM
_qs_house = _lf_ns(distance_to_firm=lambda f: 5.0)
_qs_cands = [_lf_ns(qualification=q, has_car=False, family=_lf_ns(house=_qs_house)) for q in (1, 2, 8, 15)]
_qs = {}
for _qs_mode in ('log', 'minmax'):
    _qs_self = _lf_ns(sim=_lf_ns(PARAMS={'QUALIFICATION_SCORE': _qs_mode}, fare_mode=True,
                                 transport=_lf_ns(matrix=None)))
    _qs[_qs_mode] = _qs_LM.compute_scores_cobb_douglas_vectorized(_qs_self, _qs_cands, None, 1000.0, 1, 15, 60,
                                                                   500.0, 2000.0, 0.3, 0.2, 1.0, 1.0)
check("QUALIFICATION_SCORE 'log': score gaps are alpha * log of the years-of-study ratio",
      np.allclose(_qs['log'] - _qs['log'][0], 0.3 * np.log([1, 2, 8, 15])), f"{_qs['log']}")
check("QUALIFICATION_SCORE 'minmax': the least educated candidate takes the floor, alpha * log(0.001)",
      np.isclose(_qs['minmax'][1] - _qs['minmax'][0], 0.3 * (np.log(1 / (14 + 1e-6)) - np.log(1e-3))),
      f"{_qs['minmax']}")
# ON_THE_JOB_SEARCH 'pme': PME job-to-job rates, the job value and one employed seeker in the matching
from markets.labor import job_search as _oj_rates, VALUE_OF_TIME as _oj_vot
_oj_r, _oj_j = _oj_rates(), _oj_rates('j2j')
check("ON_THE_JOB_SEARCH 'pme': search rates for levels 1-4, probabilities, above the job-to-job rates (PME 2010)",
      sorted(_oj_r) == sorted(_oj_j) == [1, 2, 3, 4] and all(_oj_j[k] < _oj_r[k] < 0.1 for k in _oj_r),
      f"search {_oj_r}, j2j {_oj_j}")
_oj_tr = _lf_ns(matrix=True, cost_factor=1.0, minutes_between=lambda o, d, car: {'near': 20.0, 'far': 80.0}[d])
_oj_self = _lf_ns(sim=_lf_ns(transport=_oj_tr, fare_mode=True, PARAMS={}))
_oj_ag = _lf_ns(family=_lf_ns(house=_lf_ns(region_id='h')), has_car=False)
_oj_v = [_qs_LM.job_value(_oj_self, _oj_ag, _lf_ns(region_id=d), 1000.0) for d in ('near', 'far')]
check("ON_THE_JOB_SEARCH: under 'fare' the job value is the wage less the commute time at half the wage rate",
      np.allclose(_oj_v, [1000.0 * (1 - _oj_vot * 44 / 220 * m / 60) for m in (20.0, 80.0)]), f"{_oj_v}")
_oj_lm = sim.labor_market
_oj_firms = [f for f in sim.firms.values() if not (f.own_account or f.pool) and f.sector != 'Government']
_oj_a = next(a for f in _oj_firms for a in f.employees.values() if a.family is not None and 16 < a.age < 70)
_oj_old = sim.firms[_oj_a.firm_id]
_oj_new = next(f for f in _oj_firms if f.id != _oj_old.id)
_oj_pending, _oj_lm.on_the_job, _oj_lm.candidates = _oj_old.pending_replacements, {_oj_a}, [_oj_a]
_oj_lm.current_wage = {}
_oj_lm.matching_firm_offers([(_oj_new, 1e-9)], sim.PARAMS)
_oj_stay = _oj_a.firm_id == _oj_old.id and _oj_a.id in _oj_old.employees
_oj_lm.current_wage = {}
_oj_lm.matching_firm_offers([(_oj_new, 1e12)], sim.PARAMS)
_oj_moved = (_oj_a.firm_id == _oj_new.id and _oj_a.id not in _oj_old.employees and _oj_a.id in _oj_new.employees
             and _oj_old.pending_replacements == _oj_pending + 1 and sum(_oj_lm.moves.values()) == 1)
del _oj_new.employees[_oj_a.id]
_oj_old.add_employee(_oj_a)
_oj_a.set_commute(_oj_old, sim.transport)
_oj_old.pending_replacements = _oj_pending
_oj_lm.moves.clear()
_oj_lm.reset()
check("ON_THE_JOB_SEARCH: an employee keeps a job worth more and moves to a better one, the old post refilled",
      _oj_stay and _oj_moved, f"stay {_oj_stay}, moved {_oj_moved}")
# OWN_ACCOUNT_POOL 'census': each pool's output and the revenue it can take
_oa = sim.own_account
_oa_mode = _oa.producing
_oa.producing = True
_oa_pe, _oa_div = sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR']
_oa.produce(_oa_pe, _oa_div)
_oa_out_ok = all(
    abs(_p.output - sum(a.qualification ** _oa_pe for a in _p.employees.values()) / _oa_div
        * (1.0 if _s == 'Construction' else float(_lf_sp[_s])) * _oa.relative.get(_s, 1.0)) < 1e-9
    and abs(_p.room - _p.output * _p.sector_price()) < 1e-9 for _s, _p in _oa.pools.items())
check("OWN_ACCOUNT_POOL 'census': a pool's output is its members' q^α over the divisor x sector and own-account "
      "productivity, sold at the sector's mean price", _oa_out_ok)
# A pool takes a purchase up to the revenue still unsold, then nothing
_oa_pool = max(_oa.pools.values(), key=lambda p: p.room)
_oa_room = _oa_pool.room
_oa_tax = _oa_pool.consumption_tax(sim.PARAMS['TAX_CONSUMPTION'], False)
_oa_regions = {_oa_pool.region_id: SimpleNamespace(collect_taxes=lambda *a: None)}
_oa_saved = _oa_pool.total_balance, _oa_pool.revenue
_oa_take1 = _oa_pool.receive(2 * _oa_room / (1 - _oa_tax) + 1.0, _oa_regions, sim.PARAMS['TAX_CONSUMPTION'],
                             _oa_pool.region_id, True)
_oa_take2 = _oa_pool.receive(1.0, _oa_regions, sim.PARAMS['TAX_CONSUMPTION'], _oa_pool.region_id, True)
_oa_cap_ok = (_oa_room > 0 and abs(_oa_take1 * (1 - _oa_tax) - _oa_room) < 1e-9 and _oa_take2 < 1e-9
              and _oa_pool.room < 1e-9 and abs(_oa_pool.revenue - _oa_saved[1] - _oa_room) < 1e-9)
_oa_pool.total_balance, _oa_pool.revenue = _oa_saved
check("OWN_ACCOUNT_POOL 'census': a pool sells up to its output and returns the part of a purchase it took",
      _oa_cap_ok, f"room {_oa_room:.3f}, took {_oa_take1:.3f} then {_oa_take2:.3f}")
# Members of each level held at share / (1 - share) x the level's other employed, joining from the job seekers


def _oa_counts():
    own, other = defaultdict(int), defaultdict(int)
    for a in sim.agents.values():
        if a.firm_id is not None and a.firm_id in sim.firms:
            (own if sim.firms[a.firm_id].own_account else other)[_lf_level(a)] += 1
    return own, other


_oa_seekers = [a for a in sim.agents.values() if a.firm_id is None and sim.participation.is_active(a)]
_oa_left = _oa.pin(_oa_seekers)
_oa_own, _oa_other = _oa_counts()
_oa_joined = [a for a in _oa_seekers if a not in _oa_left]
_oa_pin_ok = all(a.firm_id is not None and sim.firms[a.firm_id].own_account for a in _oa_joined)
for _lv in _lf_levels:
    _sh = _oa.census.share.get(_lv, 0.0)
    _target = int(round(_sh / (1 - _sh) * _oa_other[_lv]))
    _oa_pin_ok &= (_oa_own[_lv] == _target
                   or (_oa_own[_lv] < _target and not any(_lf_level(a) == _lv for a in _oa_left)))
check("OWN_ACCOUNT_POOL 'census': members of each level at the Census share of the employed, joining from job seekers",
      _oa_pin_ok, f"members {dict(_oa_own)}, others {dict(_oa_other)}, joined {len(_oa_joined)}")
_oa.producing = _oa_mode
for _p in _oa.pools.values():
    _p.output, _p.room = 0.0, float('inf')

# ── MCMV_ALLOCATION 'metro' ──────────────────────────────────────────────────
print("\n── MCMV metro pot ───────────────────────────────────────────────────")
from world.funds import METRO  # noqa: E402

_f = sim.funds
_for_sale = sorted((h for fm in sim.firms.values() if fm.sector == 'Construction' and not fm.pool
                    for h in fm.houses_for_sale), key=lambda h: h.price)
_f.update_policy_families(sim.PARAMS['INCOME_MODALIDADES']['faixa1'], pooled=True)
_renters = [fam for fam in _f.policy_families[METRO] if not fam.owned_houses]
_k = min(len(_renters), len(_for_sale))
_pot = defaultdict(float, {METRO: sum(h.price for h in _for_sale) + 1.0})
_start = _pot[METRO]
_cheapest = {h.id for h in _for_sale[:_k]}
_prices = sum(h.price for h in _for_sale[:_k])
_diag = {METRO: _f.blank_mcmv_diag()}
_f.buy_houses_give_to_families(_pot, _diag, 'mcmv', pooled=True)
_bought = [h for h in _for_sale if h.family_owner and h.owner_id in sim.families]
check("MCMV metro pot buys the cheapest units for sale anywhere in the ACP, one per eligible renter",
      _diag[METRO]['units_bought'] == _k and {h.id for h in _bought} == _cheapest
      and abs(_start - _pot[METRO] - _prices) < 1e-6 * max(_start, 1),
      f"bought {_diag[METRO]['units_bought']}, expected {_k}, muns {len({h.region_id[:6] for h in _bought})}")
_contrib = {m: 1.0 + i for i, m in enumerate(sorted({r[:6] for r in sim.regions}))}
_diag[METRO]['money_topup'] = sum(_contrib.values())
_spread = _f.spread_pool_diag(_diag[METRO], _contrib)
check("MCMV metro diagnostics by municipality add up to the pot",
      sum(d['units_bought'] for d in _spread.values()) == _diag[METRO]['units_bought']
      and abs(sum(d['money_topup'] for d in _spread.values()) - sum(_contrib.values())) < 1e-9
      and abs(sum(d['money_residual'] for d in _spread.values()) - _diag[METRO]['money_residual']) < 1e-6,
      f"{len(_spread)} municipalities")
_f.policy_families = defaultdict(list)

# ── MCMV_COMMISSION ──────────────────────────────────────────────────────────
print("\n── MCMV commissioning ───────────────────────────────────────────────")
_yr = sim.clock.year
_cm_ceiling = 80.0
_cm_factor = {r[:2]: 1.1 for r in sim.regions}
_f.ceiling, _f.works_factor, _f.committed = {_yr: _cm_ceiling}, {_yr: _cm_factor}, 0.0
_cm_regions = list(sim.regions.values())
for _r in _cm_regions:
    _r.licenses = max(_r.licenses, 1)
_cm_builders = [fm for fm in sim.firms.values() if fm.sector == 'Construction' and not fm.own_account and not fm.pool]
_cm = max(_cm_builders, key=lambda fm: fm.free_cash())
_cm.productivity = _cm.productivity or 1.0
_cm_free = _cm.free_cash() - sim.PARAMS.get('FIRM_CAPITAL_MONTHS', 0) * _cm.capacity_value(
    sim.PARAMS['PRODUCTIVITY_EXPONENT'], sim.PARAMS['PRODUCTIVITY_MAGNITUDE_DIVISOR'])
_cm_balance0, _cm_before = _cm.total_balance, set(_cm.building)
_cm_lic = {r.id: r.licenses for r in _cm_regions}
_cm_q = 2 if _hv_House.build_mix is not None else 1
_cm_signed = _cm.take_contract(_cm_regions, sim.PARAMS, sim, sim.seed_np, _cm_ceiling, _cm_factor)
_cm_new = [k for k in _cm.building if k not in _cm_before]
_cm_ok = _cm_signed and len(_cm_new) == 1
if _cm_ok:
    _b = _cm.building[_cm_new[0]]
    _land = {r.id: _hv_House.step(r.id, _cm_q) * r.index * _b["size"] * _hv_House.scale(r.id)
             * sim.PARAMS['LOT_COST'] for r in _cm_regions}
    _profit = {r.id: _cm_ceiling - sim.house_values.build_cost(r.id, _b['size'], _cm_q, _cm.productivity) * 1.1
               - _land[r.id] for r in _cm_regions
               if _cm_lic[r.id] > 0 and _cm_balance0 > r.license_price and _cm_free >= _land[r.id]}
    _best = _b['region']
    _cm_ok = (_profit.get(_best, -1) > 0 and _b['quality'] == _cm_q and _b['contract'] == _cm_ceiling
              and abs(_cm_balance0 - _cm.total_balance - _land[_best]) < 1e-9
              and sim.regions[_best].licenses == _cm_lic[_best] - 1)
check("MCMV_COMMISSION: a builder signs one contract (quality 1, class 2 under census values) in a region where ceiling - works - land > 0,"
      " paying its land",
      _cm_ok, f"signed {_cm_signed}, new projects {len(_cm_new)}")
_cm_before = dict(_cm.building)
check("MCMV_COMMISSION: no contract when the ceiling covers no region's works and land",
      not _cm.take_contract(_cm_regions, sim.PARAMS, sim, sim.seed_np, 0.0, _cm_factor)
      and dict(_cm.building) == _cm_before)

# The commissioned project completes alone; it is held for the programme, off the market
_cm_others = {k: v for k, v in _cm.building.items() if k != _cm_new[0]}
_cm.building = defaultdict(dict, {_cm_new[0]: _cm.building[_cm_new[0]]})
_cm_tq = _cm.total_quantity
_cm.total_quantity = _cm.building[_cm_new[0]]['cost'] + 1.0
_cm_done = _cm.build_house(sim.regions, sim.generator)
_cm.building = defaultdict(dict, _cm_others)
_cm.total_quantity = _cm_tq
_cm_unit, _cm_price = _cm.commissioned[-1] if _cm.commissioned else (None, None)
check("MCMV_COMMISSION: a finished commissioned unit waits for hand-over, not for sale and not in the housing stock",
      _cm_done is None and _cm_unit is not None and _cm_price == _cm_ceiling and _cm_unit.quality == _cm_q
      and _cm_unit not in _cm.houses_for_sale and _cm_unit.id not in sim.houses)

_f.update_policy_families(sim.PARAMS['INCOME_MODALIDADES']['faixa1'], pooled=True)
_cm_renters = [fam for fam in _f.policy_families[METRO] if not fam.owned_houses]
_f.committed = _cm_price
_cm_pot = defaultdict(float, {METRO: _cm_price + 2 * _cm_ceiling + 1.0})
_cm_diag = _f.blank_mcmv_diag()
_cm_projects = {fm.id: sum(1 for b in fm.building.values() if 'contract' in b) for fm in _cm_builders}
_f.commission_units(_cm_pot, _cm_diag)
_cm_signed_now = {fm.id: sum(1 for b in fm.building.values() if 'contract' in b) - _cm_projects[fm.id]
                  for fm in _cm_builders}
_cm_n = sum(_cm_signed_now.values())
check("MCMV_COMMISSION: the pot hands the unit to the poorest renter at the contract price, then signs contracts its"
      " uncommitted money covers, one per builder",
      bool(_cm_renters) and _cm_unit.id in sim.houses and _cm_unit.owner_id == _cm_renters[0].id
      and _cm_diag['units_bought'] == 1 and abs(_cm_pot[METRO] - (2 * _cm_ceiling + 1.0)) < 1e-9
      and _cm_n <= 2 and max(_cm_signed_now.values()) <= 1 and abs(_f.committed - _cm_n * _cm_ceiling) < 1e-9
      and abs(_cm_diag['money_residual'] - (_cm_pot[METRO] - _f.committed)) < 1e-9,
      f"renters {len(_cm_renters)}, delivered {_cm_diag['units_bought']}, contracts signed {_cm_n}")
_f.policy_families = defaultdict(list)

# ── OGU_AFTER_DOSE ───────────────────────────────────────────────────────────
_od_keys = ('OGU_INVESTMENT', 'OGU_AFTER_DOSE')
_od_saved = {k: sim.PARAMS.get(k) for k in _od_keys}
sim.PARAMS['OGU_INVESTMENT'] = {'otimista': .25, 'tendencial': .25, 'pessimista': .25}
sim.PARAMS['OGU_AFTER_DOSE'] = (2030, .09)
_od = {y: sum(sim.funds.mcmv.monthly_allocation(y).values()) for y in (2030, 2031)}
_od_gdp = {y: sum(sim.stats.funds_gdp(int(m), y) for m in {int(str(c)[:6]) for c in sim.geo.mun_codes})
           for y in (2030, 2031)}
check("OGU_AFTER_DOSE: the OGU_INVESTMENT share to the last year, the after share from the next",
      abs(_od[2030] - .25 / 100 * _od_gdp[2030]) < 1e-9 * max(_od[2030], 1)
      and abs(_od[2031] - .09 / 100 * _od_gdp[2031]) < 1e-9 * max(_od[2031], 1) and _od[2031] > 0,
      f"{_od}")
sim.PARAMS.update(_od_saved)

# ── STARTUP_JOBS 'census' ────────────────────────────────────────────────────
# Two municipalities with Census shares 3:1, three firms in the first and one in the second, 8 jobs: quotas 2 and 2;
# Government and pools get none; a firm at its quota does not post at start-up
import tempfile as _sj_tmp
import world.startup_jobs as _sj
from types import SimpleNamespace as _sj_ns
_sj_firms = ([_sj_ns(id='a%d' % i, sector='Trade', own_account=False, region_id='1111111001') for i in range(3)]
             + [_sj_ns(id='b', sector='Trade', own_account=False, region_id='2222222001'),
                _sj_ns(id='g', sector='Government', own_account=False, region_id='1111111001'),
                _sj_ns(id='p', sector='Trade', own_account=True, region_id='1111111001')])
with _sj_tmp.NamedTemporaryFile('w', suffix='.csv', delete=False) as _sj_f:
    _sj_f.write('acp;work_mun;persons\nX;1111111;300\nX;2222222;100\nY;3333333;500\n')
_sj_file, _sj.FILE = _sj.FILE, _sj_f.name
_sj_q = _sj.startup_quotas(_sj_firms, ['X'], 8)
try:
    _sj.startup_quotas(_sj_firms, ['Z'], 8)
    _sj_err = False
except ValueError:
    _sj_err = True
_sj.FILE = _sj_file
os.remove(_sj_f.name)
_sj_lm = sim.labor_market
_sj_full = next(f for f in sim.firms.values() if f.sector == 'Trade' and not f.own_account)
_sj_open = next(f for f in sim.firms.values() if f.sector == 'Manufacturing' and not f.own_account)
_sj_lm.available_postings = []
_sj_lm.hire_fire({_sj_full.id: _sj_full, _sj_open.id: _sj_open}, 1, initialize=True,
                 startup_quota={_sj_full.id: _sj_full.num_employees, _sj_open.id: _sj_open.num_employees + 1})
_sj_posted = list(_sj_lm.available_postings)
_sj_lm.available_postings = []
check("STARTUP_JOBS 'census': municipal Census share split equally among its firms, Government and pools left out, "
      "a firm at its quota does not post, unknown ACP refused",
      _sj_q == {'a0': 2, 'a1': 2, 'a2': 2, 'b': 2} and _sj_posted == [_sj_open] and _sj_err,
      f"quotas {_sj_q}, posted {[f.id for f in _sj_posted]}, error {_sj_err}")

# ── STARTUP_FIRMS 'census' ───────────────────────────────────────────────────
# Census shares 3:1, 9 firms (8 in the first municipality, 1 in the second): the second's share is round(2.25) = 2,
# so it gets 1 firm, placed in its more populous region; the first, above its share, gets none
with _sj_tmp.NamedTemporaryFile('w', suffix='.csv', delete=False) as _sf_f:
    _sf_f.write('acp;work_mun;persons\nX;1111111;300\nX;2222222;100\nY;3333333;500\n')
_sf_file, _sj.FILE = _sj.FILE, _sf_f.name
_sf_q = _sj.census_firm_quotas({'1111111001': 5, '1111111002': 3, '2222222001': 1, '2222222002': 0},
                               {'1111111001': 50, '1111111002': 50, '2222222001': 10, '2222222002': 30}, ['X'])
_sj.FILE = _sf_file
os.remove(_sf_f.name)
check("STARTUP_FIRMS 'census': a municipality below its Census share gets the missing firms in its more populous "
      "region, none removed elsewhere",
      _sf_q == {'2222222002': 1}, f"added {_sf_q}")

# ── SECTOR_DECK 'municipality' ────────────────────────────────────────────────
import world.generator as _gen  # noqa: E402
from types import SimpleNamespace as _SN  # noqa: E402
with _sj_tmp.NamedTemporaryFile('w', suffix='.csv', delete=False) as _sd_f:
    _sd_f.write('cod_mun;sector;employees\n1111111;Trade;900\n1111111;Manufacturing;100\n'
                '2222222;Manufacturing;300\n2222222;Trade;100\n')
_sd_file, _gen.SECTOR_EMPLOYEES = _gen.SECTOR_EMPLOYEES, _sd_f.name
_sd_self = _SN(firm_deck=['Trade'] * 6 + ['Manufacturing'] * 4 + ['Agriculture'] * 2,
               seed_np=np.random.RandomState(0))
_sd = _gen.Generator.municipal_decks(_sd_self, {'1111111001': 4, '1111111002': 3, '2222222001': 3, '3333333001': 2})
_gen.SECTOR_EMPLOYEES = _sd_file
os.remove(_sd_f.name)
_sd_c = {m: pd.Series(d).value_counts().to_dict() for m, d in _sd.items()}
_sd_cols = pd.Series([s for d in _sd.values() for s in d]).value_counts().to_dict()
check("SECTOR_DECK 'municipality': decks keep each municipality's firm count and the ACP count by sector, "
      "Manufacturing goes where the Census puts it",
      {m: len(d) for m, d in _sd.items()} == {'1111111': 7, '2222222': 3, '3333333': 2}
      and _sd_cols == {'Trade': 6, 'Manufacturing': 4, 'Agriculture': 2}
      and _sd_c['2222222'].get('Manufacturing', 0) >= 2 and _sd_c['1111111'].get('Trade', 0) >= 5,
      f"decks {_sd_c}")

# ── SELF_BUILT ───────────────────────────────────────────────────────────────
from world.selfbuild import SelfBuild  # noqa: E402
from agents.house import House as _SbHouse  # noqa: E402
if _SbHouse.steps and _SbHouse.build_mix is not None:
    _sb = SelfBuild(sim)
    _sb_mun = next(m for m in _sb.regions if m in _SbHouse.rooms)
    _sb_f = list(sim.generator.create_families(1).values())[0]
    _sb_f.savings = 0.0
    _sb_n = len(sim.houses)
    _sb_poor = _sb.start(_sb_f, _sb_mun)
    check("SELF_BUILT: a household whose savings do not cover the plot builds nothing",
          not _sb_poor and _sb_f.house is None and len(sim.houses) == _sb_n and not _sb.works)
    _sb_f.savings = 1e6
    _sb_ok = _sb.start(_sb_f, _sb_mun)
    _sb_h = _sb_f.house
    _sb_w = _sb.works.get(_sb_h.id) if _sb_h is not None else None
    check("SELF_BUILT: the household pays the plot and moves into its class-.5 house in the municipality, owing "
          "the materials of a class-2 house at least as large",
          _sb_ok and _sb_h is not None and _sb_h.quality == .5 and _sb_h.region_id[:7] == _sb_mun
          and _sb_h.owner_id == _sb_f.id and _sb_h in _sb_f.owned_houses and sim.houses.get(_sb_h.id) is _sb_h
          and _sb_f.savings < 1e6 and _sb_w is not None and _sb_w[1] > 0 and _sb_w[2] >= _sb_h.size,
          f"ok {_sb_ok} house {_sb_h} works {_sb_w}")
    sim.families[_sb_f.id] = _sb_f
    _sb.reserve()
    _sb_rent = _sb_h.price * sim.PARAMS['RENTAL_YIELD'] / 12
    check("SELF_BUILT: the month's payment set aside is the materials owed up to the house's rent",
          abs(_sb_f.works_due - min(_sb_w[1], _sb_rent)) < 1e-12, f"{_sb_f.works_due} vs {_sb_rent}")
    _sb_w[1] = _sb_f.works_due = 0.5 * _sb_rent
    _sb_s, _sb_owed = _sb_f.savings, _sb_w[1]
    _sb.pay()
    _sb_paid = _sb_s - _sb_f.savings
    _sb_done = _sb_h.id not in _sb.works
    check("SELF_BUILT: what the household spends on materials comes off the debt, and a paid-up house becomes "
          "class 2 at its finished size",
          _sb_paid >= 0 and _sb_f.works_due == 0.0
          and (_sb_done and _sb_h.quality == 2 and _sb_h.size == _sb_w[2] and abs(_sb_paid - _sb_owed) < 1e-9
               or not _sb_done and abs(_sb.works[_sb_h.id][1] - (_sb_owed - _sb_paid)) < 1e-9),
          f"paid {_sb_paid} owed {_sb_owed} done {_sb_done}")
    _sb_g = list(sim.generator.create_families(1).values())[0]
    _sb_g.savings = 1e6
    _sb.start(_sb_g, _sb_mun)
    sim.families[_sb_g.id] = _sb_g
    _sb_g.house.owner_id = -1
    _sb.reserve()
    check("SELF_BUILT: works stop when the house changes owner",
          _sb_g.house.id not in _sb.works and _sb_g.works_due == 0.0)
    for _sb_x in (_sb_f, _sb_g):
        if _sb_x.house is not None:
            sim.houses.pop(_sb_x.house.id, None)
        sim.families.pop(_sb_x.id, None)
    _sb_mix, _SbHouse.build_mix = _SbHouse.build_mix, None
    try:
        SelfBuild(sim)
        _sb_raised = False
    except ValueError:
        _sb_raised = True
    _SbHouse.build_mix = _sb_mix
    check("SELF_BUILT needs HOUSE_CLASS_VALUES 'census'", _sb_raised)

# ── HOUSEHOLD_FORMATION 'headship' ──────────────────────────────────────────
import math  # noqa: E402
import world.headship as _hs_mod  # noqa: E402
from types import SimpleNamespace as _HsNS  # noqa: E402


def _hs_files(r10, r22, son=0.5):
    """Temporary Census files for the test area: every cell at rate r10 in 2010 and r22 in 2022"""
    rows = ['mun;year;sex;age;rate'] + ['%s;%d;%s;%d;%s' % (m, y, x, g, r10 if y == 2010 else r22)
                                        for m in sim.geo.mun_codes for y in (2010, 2022)
                                        for x in ('male', 'female') for g in range(0, 80, 5)]
    hh = ['mun;year;persons_per_household;son_in_law_share'] + ['%s;%d;%s;%s' % (m, y, 4 if y == 2010 else 3, son)
                                                                 for m in sim.geo.mun_codes for y in (2010, 2022)]
    names = []
    for text in (rows, hh):
        with _sj_tmp.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
            f.write('\n'.join(text) + '\n')
        names.append(f.name)
    _hs_mod.Headship.RATES, _hs_mod.Headship.HOUSEHOLDS = names
    return _hs_mod.Headship(sim)


_hs_paths = _hs_mod.Headship.RATES, _hs_mod.Headship.HOUSEHOLDS
_hs = _hs_files(0.2, 0.8)
_hs_w = _hs.weight()
_hs.update()
_hs_pers = defaultdict(int)
_hs_fams = defaultdict(int)
for _f in sim.families.values():
    if _f.region_id is not None:
        _hs_fams[_f.region_id[:7]] += 1
        _hs_pers[_f.region_id[:7]] += len(_f.members)
_hs_r = 0.2 + 0.6 * _hs_w
check("HOUSEHOLD_FORMATION 'headship': the target is the rates times persons, interpolated between 2010 and 2022, "
      "the count is the households of the municipality",
      0 < _hs_w < 1 and all(abs(_hs.target[m] - _hs_r * _hs_pers[m]) < 1e-6 for m in _hs_pers)
      and _hs.count == dict(_hs_fams) and abs(_hs.persons_per_household(str(sim.geo.mun_codes[0])) - (4 - _hs_w)) < 1e-9,
      f"weight {_hs_w}, target {_hs.target}, persons {dict(_hs_pers)}")

# Who may leave: the oldest adult and their partner stay, a couple leaves together, children never
_hs_fam = _HsNS(members={})
_hs_mk = lambda i, age: _HsNS(id=i, age=age, partner=None, family=_hs_fam)  # noqa: E731
_hs_gm, _hs_d, _hs_dp, _hs_s, _hs_c = _hs_mk(1, 70), _hs_mk(2, 40), _hs_mk(3, 42), _hs_mk(4, 22), _hs_mk(5, 10)
_hs_d.partner, _hs_dp.partner = _hs_dp, _hs_d
_hs_fam.members = {a.id: a for a in (_hs_gm, _hs_d, _hs_dp, _hs_s, _hs_c)}
_hs_u = sorted(tuple(sorted(m.id for m in u)) for u in _hs.units(_hs_fam))
_hs_gm.partner, _hs_s.partner = _hs_s, _hs_gm
_hs_u2 = sorted(tuple(sorted(m.id for m in u)) for u in _hs.units(_hs_fam))
check("HOUSEHOLD_FORMATION 'headship': the oldest adult and their partner stay, a couple leaves together, adults "
      "under 21 stay",
      _hs_u == [(2, 3), (4,)] and _hs_u2 == [(2, 3)], f"{_hs_u} {_hs_u2}")

# Adults of the same age with a numeric id (born in the run) and a text id (start-up population) in one household
_hs_fam = _HsNS(members={})
_hs_mixed = [_HsNS(id=i, age=a, partner=None, family=_hs_fam) for i, a in ((7, 21), ('i12', 21), ('i3', 50))]
_hs_fam.members = {a.id: a for a in _hs_mixed}
try:
    _hs_u3 = sorted(tuple(sorted(str(m.id) for m in u)) for u in _hs.units(_hs_fam))
except TypeError as _e:
    _hs_u3 = repr(_e)
check("HOUSEHOLD_FORMATION 'headship': adults of the same age with numeric and text ids are ordered",
      _hs_u3 == [('7',), ('i12',)], f"{_hs_u3}")

# Below the target a twelfth of the shortfall leaves home, each unit settled in a house of its own
_hs = _hs_files(1.0, 1.0)
_hs.update()
_hs_n0 = len(sim.families)
_hs_short = {m: _hs.target[m] - _hs.count[m] for m in _hs.target}
_hs_pop0 = dict(sim.mun_pops)
_hs.leave_home()
_hs_added = len(sim.families) - _hs_n0
_hs_cap = sum(math.ceil(v / 12) for v in _hs_short.values() if v > 0)
check("HOUSEHOLD_FORMATION 'headship': below the target at most a twelfth of the shortfall leaves home, each new "
      "household in a house, the count follows, population kept",
      0 < _hs_added <= _hs_cap and all(f.house is not None for f in sim.families.values() if f.region_id)
      and sum(_hs.count.values()) == sum(_hs_fams.values()) + _hs_added
      and sum(sim.mun_pops.values()) == sum(_hs_pop0.values()),
      f"added {_hs_added}, cap {_hs_cap}")

# A unit that finds no house stays where it was
_hs.update()
_hs_settle, _hs_mod.settle = _hs_mod.settle, lambda *a, **k: False
_hs_sizes = {f.id: len(f.members) for f in sim.families.values()}
_hs.leave_home()
_hs_mod.settle = _hs_settle
check("HOUSEHOLD_FORMATION 'headship': a unit that finds no house stays in its household",
      {f.id: len(f.members) for f in sim.families.values()} == _hs_sizes)

# At or above the target a couple who both live with other adults moves into the woman's household (son-in-law
# share 1) and no household forms
_hs = _hs_files(0.0, 0.0, son=1.0)
sim.headship, _hs_saved = _hs, sim.headship
_hs.update()
_hs_pair = None
for _w in sim.agents.values():
    if _w.gender.lower() != 'female' or _w.partner is not None or _w.age < 21 or not _pp.lives_with_adults(_w):
        continue
    for _m in sim.agents.values():
        if (_m.gender.lower() == 'male' and _m.partner is None and _m.age >= 21 and _m.family is not _w.family
                and _pp.lives_with_adults(_m)):
            _hs_pair = (_w, _m)
            break
    if _hs_pair:
        break
if _hs_pair:
    _hs_n0 = len(sim.families)
    _w, _m = _hs_pair
    _pp.unite(sim, _w, _m)
    check("HOUSEHOLD_FORMATION 'headship': above the target a couple moves into the woman's household",
          len(sim.families) == _hs_n0 and _m.family is _w.family and _w.partner is _m)
else:
    check("HOUSEHOLD_FORMATION 'headship': no single woman and man living with other adults to test the gate", False)
sim.headship = _hs_saved

for _p in (_hs_mod.Headship.RATES, _hs_mod.Headship.HOUSEHOLDS):
    os.remove(_p)
_hs_mod.Headship.RATES, _hs_mod.Headship.HOUSEHOLDS = _hs_paths
_hs_part = pd.read_csv(_hs_paths[0], sep=';', dtype={'mun': str})
with _sj_tmp.NamedTemporaryFile('w', suffix='.csv', delete=False) as _f:
    _hs_part[_hs_part.mun != str(sim.geo.mun_codes[0])].to_csv(_f, sep=';', index=False)
_hs_mod.Headship.RATES = _f.name
try:
    _hs_mod.Headship(sim)
    _hs_raised = False
except ValueError:
    _hs_raised = True
os.remove(_hs_mod.Headship.RATES)
_hs_mod.Headship.RATES = _hs_paths[0]
check("HOUSEHOLD_FORMATION 'headship': a municipality without Census rates is refused", _hs_raised)

# ── SEPARATION_HOME 'relatives' ──────────────────────────────────────────────
# At or above the target a separating man returns to the household he came from (share 1), which keeps the count
_sh = _hs_files(0.0, 0.0)
for _p in (_hs_mod.Headship.RATES, _hs_mod.Headship.HOUSEHOLDS):
    os.remove(_p)
_hs_mod.Headship.RATES, _hs_mod.Headship.HOUSEHOLDS = _hs_paths
_sh.homes = {str(m): {y: (np.array([15]), np.array([1.0])) for y in (2010, 2022)} for m in sim.geo.mun_codes}
sim.headship, _sh_saved = _sh, sim.headship
_sh.update()
_sh_fam = next((f for f in sorted(sim.families.values(), key=lambda f: f.id)
                if f.house is not None and f.region_id
                and any(m.gender.lower() == 'female' and m.age >= 21 for m in f.members.values())
                and any(m.gender.lower() == 'male' and m.age >= 21 for m in f.members.values())), None)
_sh_origin = next((f for f in sorted(sim.families.values(), key=lambda f: f.id)
                   if f.house is not None and f is not _sh_fam), None)
if _sh_fam is not None and _sh_origin is not None:
    _sh_w = next(m for m in _sh_fam.members.values() if m.gender.lower() == 'female' and m.age >= 21)
    _sh_m = next(m for m in _sh_fam.members.values() if m.gender.lower() == 'male' and m.age >= 21)
    for _a in (_sh_w, _sh_m):
        if _a.partner is not None:
            _a.partner.partner = None
    _sh_w.partner, _sh_m.partner = _sh_m, _sh_w
    _sh_m.origin = _sh_origin.id
    _sh_fam.savings, _sh_fam.bank_savings = 10.0, 0.0
    if sim.central.wallet.get(_sh_fam):
        _sh_fam.savings += sim.central.withdraw(_sh_fam, sim.clock.year, sim.clock.months)
    _sh_total, _sh_o0 = _sh_fam.savings, _sh_origin.savings
    _sh_n0, _mp_before = len(sim.families), _mp_gap()
    _sh_below = _sh.below(_sh_fam.region_id[:7])
    _pp.separate(sim, _sh_w)
    check("SEPARATION_HOME 'relatives': at or above the target the man returns to the household he came from with "
          "half the savings, no household forms",
          not _sh_below and _sh_m.family is _sh_origin and _sh_w.partner is None and _sh_m.partner is None
          and len(sim.families) == _sh_n0 and abs(_sh_fam.savings - _sh_total / 2) < 1e-9
          and abs(_sh_origin.savings - _sh_o0 - _sh_total / 2) < 1e-9
          and all(_mp_gap()[r] == _mp_before.get(r, 0) for r in _mp_gap()),
          f"family {_sh_m.family is _sh_origin}, savings {_sh_fam.savings:.3f}, households {len(sim.families) - _sh_n0}")
    _sh_w.partner, _sh_m.partner = _sh_m, _sh_w
    _sh_origin.remove_agent(_sh_m)
    _sh_fam.add_agent(_sh_m)
    sim.update_pop(_sh_origin.region_id, _sh_fam.region_id)
    _sh_origin_house, _sh_origin.house = _sh_origin.house, None
    _sh_no_house = _sh.home(_sh_m, _sh_fam)
    _sh_origin.house = _sh_origin_house
    _sh_mun = _sh_fam.region_id[:7]
    _sh.target[_sh_mun] = _sh.count.get(_sh_mun, 0) + 1
    _sh_below_home = _sh.home(_sh_m, _sh_fam)
    _sh_m.origin = None
    _sh.target[_sh_mun] = 0.0
    _sh_no_origin = _sh.home(_sh_m, _sh_fam)
    _sh_w.partner = _sh_m.partner = None
    check("SEPARATION_HOME 'relatives': no return below the target, to a household without a house, or without a "
          "household of origin",
          _sh_no_house is None and _sh_below_home is None and _sh_no_origin is None,
          f"{_sh_no_house}, {_sh_below_home}, {_sh_no_origin}")
else:
    check("SEPARATION_HOME 'relatives' (no couple with a house to test it)", False)
sim.headship = _sh_saved

# An area without Census shares is refused
_sh_params = sim.PARAMS.get('SEPARATION_HOME')
sim.PARAMS['SEPARATION_HOME'] = 'relatives'
_sh_paths = _hs_mod.Headship.HOMES
_sh_part = pd.read_csv(_sh_paths, sep=';')
_sh_acps = set(pd.read_csv('input/ACPs_MUN_CODES.csv', sep=';').ACPs)
with _sj_tmp.NamedTemporaryFile('w', suffix='.csv', delete=False) as _f:
    _sh_part[~_sh_part.acp.isin(sim.PARAMS['PROCESSING_ACPS'])].to_csv(_f, sep=';', index=False)
_hs_mod.Headship.HOMES = _f.name
try:
    _hs_mod.Headship(sim)
    _sh_raised = False
except ValueError:
    _sh_raised = True
os.remove(_hs_mod.Headship.HOMES)
_hs_mod.Headship.HOMES = _sh_paths
_sh_ok = _hs_mod.Headship(sim).homes is not None
sim.PARAMS['SEPARATION_HOME'] = _sh_params
check("SEPARATION_HOME 'relatives': loads the Census shares, an area without them is refused", _sh_raised and _sh_ok)

# ── AGE_GROUP_LOOKUP ─────────────────────────────────────────────────────────
# Rows are five-year groups named by their first age: 'lower' gives ages 31 and 34 the 30 row and 61, 64 the 60 row,
# 'next' gives them the 35 and 65 rows
_ag_women = [a for a in sim.agents.values() if a.gender.lower() == 'female' and 20 <= a.age < 40][:3]
_ag_men = [a for a in sim.agents.values() if a.gender.lower() == 'male' and 50 <= a.age < 70][:2]
_ag_fert = {k: {'2010': k / 1000} for k in range(10, 55, 5)}
_ag_mort = {k: {'2010': 1.0 if k == 60 else 0.0} for k in [0, 1] + list(range(5, 95, 5))}
_ag_die, _ag_preg = _dm.die, _dm.pregnant
_ag_lookup = sim.PARAMS.get('AGE_GROUP_LOOKUP')
_ag_out = {}
for _ag in ('lower', 'next'):
    sim.PARAMS['AGE_GROUP_LOOKUP'] = _ag
    _ag_dead, _ag_p = [], {}
    _dm.die = lambda s, a: _ag_dead.append(a.age)
    _dm.pregnant = lambda s, a, p: _ag_p.__setitem__(a.age, p)
    _ag_keep = [(a, a.age, a.qualification, a.p_marriage) for a in _ag_women + _ag_men]
    _ag_bd = {30: [_ag_women[0]], 33: [_ag_women[1]], 34: [_ag_women[2]], 60: [_ag_men[0]], 63: [_ag_men[1]]}
    for _k, _v in _ag_bd.items():
        _v[0].age = _k
    _dm.check_demographics(sim, _ag_bd, 2010, _ag_mort, _ag_mort, _ag_fert)
    for _a, _age, _q, _pm in _ag_keep:
        _a.age, _a.qualification, _a.p_marriage = _age, _q, _pm
    _ag_out[_ag] = (sorted(_ag_dead), {k: round(v, 3) for k, v in sorted(_ag_p.items())})
_dm.die, _dm.pregnant = _ag_die, _ag_preg
sim.PARAMS['AGE_GROUP_LOOKUP'] = _ag_lookup
check("AGE_GROUP_LOOKUP: 'lower' takes the age's own five-year group, 'next' the group above",
      _ag_out['lower'] == ([61, 64], {31: 0.03, 34: 0.03, 35: 0.035})
      and _ag_out['next'] == ([], {31: 0.035, 34: 0.035, 35: 0.035}), f"{_ag_out}")

# ── STARTUP_ROUNDING 'random' ────────────────────────────────────────────────
# Each cell rounded down or up, the region's total kept, and over many draws each cell near its exact value; the same
# run seed and region give the same counts
_sr_r = max(sim.regions, key=lambda r: sim.reg_pops.get(r, 0))
_sr_draws = [_pp.region_counts(sim.pops, _sr_r, _pr_pct, np.random.RandomState(i)) for i in range(2000)]
_sr_exact = {}
for _sr_g in ('male', 'female'):
    _sr_m = sim.pops[_sr_g][sim.pops[_sr_g]['code'] == str(_sr_r)]
    if _sr_m.empty:
        _sr_m = sim.pops[_sr_g][sim.pops[_sr_g]['code'] == str(_sr_r)[:7]]
    for _sr_a in range(101):
        _sr_col = _sr_a if _sr_a in _sr_m.columns else str(_sr_a)
        _sr_exact[(_sr_g, _sr_a)] = float(_sr_m[_sr_col].iloc[0]) * _pr_pct
_sr_old = sum(_sr_exact[(g, a)] for g in ('male', 'female') for a in range(75, 101))
_sr_mean_old = np.mean([sum(d[(g, a)] for g in ('male', 'female') for a in range(75, 101)) for d in _sr_draws])
_sr_params = sim.PARAMS.get('STARTUP_ROUNDING')
sim.PARAMS['STARTUP_ROUNDING'] = 'random'
_sr_same = (_pp.region_counts(sim.pops, _sr_r, _pr_pct, sim.generator.rounding_rng(_sr_r))
            == _pp.region_counts(sim.pops, _sr_r, _pr_pct, sim.generator.rounding_rng(_sr_r)))
sim.PARAMS['STARTUP_ROUNDING'] = 'remainder'
_sr_none = sim.generator.rounding_rng(_sr_r) is None
sim.PARAMS['STARTUP_ROUNDING'] = _sr_params
check("STARTUP_ROUNDING 'random': each cell rounded down or up, the total kept, the 75+ cells near their exact sum "
      "over 2,000 draws, the same seed and region give the same counts, 'remainder' draws nothing",
      all(sum(d.values()) == round(sum(_sr_exact.values()))
          and all(int(v) <= d[k] <= int(v) + 1 for k, v in _sr_exact.items()) for d in _sr_draws)
      and abs(_sr_mean_old - _sr_old) < 0.05 * max(_sr_old, 1) and _sr_same and _sr_none,
      f"{_sr_r}: 75+ exact {_sr_old:.2f}, mean drawn {_sr_mean_old:.2f}, same {_sr_same}, none {_sr_none}")

# Simulation.data_fallbacks: without a travel-time matrix the settings that read minutes fall back, CAR_OWNERSHIP
# 'census2022' is 'census' where the ACP has no Census 2022 row; with both, nothing changes
_df_keys = ('LOCATION_CHOICE', 'COMMUTE_ACCEPTANCE', 'HIRING_SAMPLE', 'CAR_OWNERSHIP')
import logging  # noqa: E402
_df_log = SimpleNamespace(logger=logging.getLogger('tests'))


def _df_stub(acp, matrix):
    return SimpleNamespace(PARAMS=dict(LOCATION_CHOICE='logit', COMMUTE_ACCEPTANCE='census2022', HIRING_SAMPLE='gravity',
                                       HIRING_SAMPLE_STARTUP=None, CAR_OWNERSHIP='census2022'),
                           transport=SimpleNamespace(matrix=matrix), geo=SimpleNamespace(processing_acps=[acp]),
                           logger=_df_log)


_df_none, _df_full = _df_stub('ARACAJU', None), _df_stub('TERESINA', object())
Simulation.data_fallbacks(_df_none)
Simulation.data_fallbacks(_df_full)
check("data_fallbacks: ARACAJU (no matrix, no 2022 car row) gets LOCATION_CHOICE off, COMMUTE_ACCEPTANCE off, "
      "HIRING_SAMPLE metro, CAR_OWNERSHIP census; TERESINA keeps every setting",
      [_df_none.PARAMS[k] for k in _df_keys] == ['off', 'off', 'metro', 'census']
      and _df_none.PARAMS['HIRING_SAMPLE_STARTUP'] is None
      and [_df_full.PARAMS[k] for k in _df_keys] == ['logit', 'census2022', 'gravity', 'census2022'],
      f"{[_df_none.PARAMS[k] for k in _df_keys]}, {[_df_full.PARAMS[k] for k in _df_keys]}")

# ── summary ──────────────────────────────────────────────────────────────────
print(f"\n{'─' * 50}")
print(f"Results: {PASS} PASS  |  {FAIL} FAIL  |  {PASS + FAIL} total")
if FAIL:
    raise SystemExit(1)
