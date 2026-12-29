import datetime

# MODEL PARAMETERS

# FIRMS #########################################################
# Production function, labor with decaying exponent, Alpha for K. [0, 1]
PRODUCTIVITY_EXPONENT = 0.686
# Production divided by this. Set after start-up hiring so that the value added of the private staff's capacity
# (national input coefficients) equals the IBGE 2010 value added per resident of the run's municipalities, net of imputed
# rent and own-account income (input/municipal_va_2010.csv, auxiliary/municipal_va.py), in model money
PRODUCTIVITY_MAGNITUDE_DIVISOR = 1
# Value added of a unit of capacity at price 1 in the divisor. 'gross': 1 - the sector's input coefficients. 'net': the
# same less TAX_CONSUMPTION, which firms do not keep from a sale.
PRODUCTIVITY_VA = 'net'
# GENERAL CALIBRATION PARAMETERS
# INTEREST: market/SELIC scenario. Choose: 'real', 'media', 'fixed'
INTEREST = "real"
# INTEREST_HOUSING: SBPE/FGTS regulated rate scenario for PlanHab. Choose: 'alta', 'media', 'baixa', or 'real': the
# 'media' SBPE and FGTS rates and the market mortgage rate deflated by expected inflation (auxiliary/real_housing_rates.py),
# the mortgage rate replacing the INTEREST file's
INTEREST_HOUSING = 'real'
# By how much percentage to increase prices
MARKUP = 0.1
# Frequency firms change prices. Probability < than parameter
STICKY_PRICES = 0.817
# Price ruggedness a positive value (below 1) that multiplies the magnitude of price reduction
# Reflects a reluctance of businesses to lower prices. Amount estimated for reduction multiplied by parameter
PRICE_RUGGEDNESS = 0.1
# Maximum premium above market average before the inventory-driven price rise is capped.
# Decouples the inventory signal from the relative-price gate: firms respond to low inventory
# freely up to avg_prices * (1 + PRICE_MARKUP_CAP), then stop. Set to 0 for old joint-condition.
PRICE_MARKUP_CAP = 0.0875
# Reference price of the inventory rule above. 'national': P_imp, the price of the same good in the rest of Brazil.
# 'average' (old model): the average price of the firm's group (tradable or not).
PRICE_ANCHOR = 'national'
# Safety-stock buffer: fraction of monthly sales firms want to hold above productive capacity.
# Higher values keep more firms in "low inventory" mode → more hiring signals, less deflation risk.
INVENTORY_TARGET_RATIO = 0.2
# Demand signal for production and hiring (step 2b). True: sales plus the quantity refused for lack of stock, so demand a
# firm could not serve (household, input or external) asks for more output. False (old model): sales only.
DEMAND_SIGNAL_UNMET = True
# Price response to refused demand, θ (step 2b/3). A firm that refused buyers for lack of stock this month raises its
# price, when it revises it (STICKY_PRICES), by θ × refused / (sold + refused), beyond PRICE_MARKUP_CAP, and does not
# lower it that month. Goods firms only (not Construction). 0 (old model): refusals do not move prices.
PRICE_DEMAND_RESPONSE = 0.1
# True: the PRICE_DEMAND_RESPONSE rise stops at the inventory rule's ceiling, avg_prices x (1 + PRICE_MARKUP_CAP), and a
# price already above it does not rise. False: the rise has no ceiling.
PRICE_REFUSAL_CAP = True
# Number of firms consulted before consumption
SIZE_MARKET = 5
# A household refused (or served only in part) for lack of stock by the firm it picked tries the other stocked firms of
# the same sample, in the order of its strategy (price or distance), until the money is spent. False (old model): the
# rest goes back to savings. Refused quantity stays recorded at each firm that refused it (its demand signal).
HOUSEHOLD_RETRY = True
# 'municipality': for HOUSEHOLD_LOCAL_SECTORS a household draws its SIZE_MARKET firms from the stocked firms of its own
# municipality, and from the whole ACP when its municipality has none. 'distance': for HOUSEHOLD_LOCAL_SECTORS it
# draws them from the stocked firms of the whole ACP without replacement, with weight
# exp(-HOUSEHOLD_DISTANCE_DECAY x km + HOUSEHOLD_MUNICIPALITY_WEIGHT x [firm in the household's municipality]), km in a
# straight line from the centroid of the household's region. 'acp': uniformly from the whole ACP for every sector.
HOUSEHOLD_MARKET = 'distance'
# Sectors bought under HOUSEHOLD_MARKET 'municipality' and 'distance'
HOUSEHOLD_LOCAL_SECTORS = ['Trade', 'OtherServices']
# Per km, by sector, and the log weight of the household's own municipality, by sector: maximum likelihood over
# home-based trips of São Paulo OD 2017 (Trade: shopping trips to commerce jobs; OtherServices: health, personal and meal
# trips to personal, food and health service jobs), private/analysis/enmu/od_sp2017_decay.py
HOUSEHOLD_DISTANCE_DECAY = {'Trade': 0.396, 'OtherServices': 0.236}
HOUSEHOLD_MUNICIPALITY_WEIGHT = {'Trade': 1.508, 'OtherServices': 1.828}
# Number of firms to buy from in the INTERMEDIATE market
INTERMEDIATE_SIZE_MARKET = 10
# Frequency firms enter the market
LABOR_MARKET = 0.41

# Monthly probability an employed worker separates (quits, contract end, etc.).
NATURAL_SEPARATION_RATE = 0.010
# Worker flows: 'legacy' separations at NATURAL_SEPARATION_RATE and every job seeker in the month's matching; 'data'
# separations at the monthly employee -> unemployed rate and each job seeker in the matching with the monthly
# unemployed -> employed rate (PME 2010, input/labour_flows_2010.csv); 'education' both rates of the worker's Census
# education level, and layoffs drawn with weights equal to the level's separation rate
# (input/labour_flows_level_2010.csv)
LABOUR_FLOWS = 'education'
# On-the-job search. 'off': only job seekers without a job meet the month's posts. 'pme': each employee aged 17-69 of a
# firm (own-account workers apart) meets them too, with the PME 2010 share of employees of the employee's Census
# education level who took a step to get another job in the last 30 days (input/labour_flows_level_2010.csv, flow
# search), and moves when the offer beats the current job (markets/labor.py LaborMarket.job_value).
ON_THE_JOB_SEARCH = 'off'
# A builder's offer, the wage job seekers compare (markets/labor.py), also the value of a builder job in on-the-job
# search. 'month': this month's pay per worker (Firm.wage_base). 'trailing': the builder's mean pay per worker over its
# last CONSTRUCTION_ACC_CASH_FLOW months with staff, months without pay included, this month's while it has none.
# Pay itself is unchanged.
CONSTRUCTION_OFFER = 'month'
# A builder's wage bill. 'month': the Construction labour share of this month's value added after land recovery
# (Firm.wage_base), nothing in a month when it is not positive. 'trailing': the labour share of the mean value added
# after land over the last CONSTRUCTION_ACC_CASH_FLOW months, negative months included, at least zero; the offer
# follows it.
CONSTRUCTION_PAY = 'trailing'
# Firms that pay no wages for this many consecutive months fire one worker per adjustment (0 = off).
# Tolerates short revenue droughts from erratic, small-sample demand; sheds staff only when they persist.
FIRE_UNPAID_MONTHS = 3
# Firm capital, in months of a firm's monthly cost (its staff's output at current price; Construction at least one
# median project: land plus the building cost it advances as wages before the first sale). Initial firms are sized
# after start-up hiring; builders buy land only from cash above the buffer and not owed as wages; firms with no revenue
# advance 1/FIRM_CAPITAL_MONTHS of capital as wages. Each month all of a private firm's cash above the buffer leaves
# it: the corporate investment rate (FBCF / gross operating surplus, input/investment_rate_2015.csv) is spent the next
# month as investment demand with the national FBCF composition (final_demand.csv), the rest goes to owners outside
# the ACP (money_profits_out); entrants' capital comes from those owners (money_firm_entry).
FIRM_CAPITAL_MONTHS = 3
# With FIRM_CAPITAL_MONTHS > 0: True, the monthly payout leaves a firm with no staff (an entrant before its first hire,
# or a firm that lost its staff) the buffer of its sector's median staffed firm, the capital an entrant receives.
# False: its buffer is zero, so the payout takes all its cash.
UNSTAFFED_BUFFER = True
# With FIRM_CAPITAL_MONTHS > 0: a construction firm's capital in months of its cost, and at least one median project
# (land plus the wages it advances before the first sale). Builders have no production credit and a 2-3 year project
# cycle, so they hold more than other firms. Their land purchases are recovered from revenue before wages over
# CONSTRUCTION_ACC_CASH_FLOW months, which rebuilds the buffer; the land gate itself keeps FIRM_CAPITAL_MONTHS.
CONSTRUCTION_CAPITAL_MONTHS = 12
# A firm exits after this many consecutive months insolvent (balance <= 0) or idle (no staff and no sales); its staff
# become unemployed, its remaining capital goes to its sector's firms, and it moves to sim.firm_grave. Government never
# exits; Construction only with no house for sale or under construction. 0 = original, no exit.
FIRM_EXIT_MONTHS = 6
# Where entrants go. 'rais': each municipality's mean monthly change in RAIS establishments, placed by region profit
# and staff, sector from the ACP shares. 'unserved': the same ACP total each month; each entrant's municipality and
# sector are drawn in proportion to last month's unserved demand there (quantity firms refused times their price, plus
# household money that HOUSEHOLD_MARKET 'municipality' sent outside a municipality with no stocked firm of the
# sector), Government and Construction excluded; region within the municipality as 'rais'. With no unserved demand
# the month follows 'rais'.
FIRM_ENTRY = 'unserved'
# Builders' output. Other private firms top their stock up to last month's sold plus refused quantity times
# (1 + INVENTORY_TARGET_RATIO), and to at least INVENTORY_TARGET_RATIO x capacity, within capacity, and shed the
# workers whose capacity exceeds that need, at most half their staff. 'pipeline': builders produce at capacity and hire and shed on their house pipeline
# (pending houses short of stock, a profitable plot found, too many houses for sale). 'sales': they plan as the other
# private firms, their demand being goods sold plus refused plus the stock their completed houses used, and their stock
# target adding the cost of their cheapest pending house.
CONSTRUCTION_PLAN = 'pipeline'
# Firm count by sector, in the IBGE nível 12 classification of the input-output matrix (Trade = G, Business = J,
# Government = O and public P/Q, OtherServices = I, M, N, R, S, T, U and private P/Q). 'ibge12': RAIS 2010 shares.
# 'census': Census 2010 employees aged 17-69 (domestic workers included) by sector. Output per unit of labour by sector
# is national output per job relative to the mean, IBGE national accounts 2015 (input/sector_productivity.csv);
# builders keep 1.
SECTOR_SHARES = 'ibge12'
# Initial firms' sectors by municipality. 'acp': one deck for the whole ACP dealt to its regions, so every
# municipality gets the ACP mix. 'municipality': each municipality's deck keeps the ACP count by sector and the
# municipality's firm count, fitted to Census 2010 employees by municipality of work and sector
# (input/sector_employees_municipality.csv, world/generator.py municipal_decks). Firms entering later keep the ACP shares.
SECTOR_DECK = 'municipality'
# Firms refill workers lost to natural separation or death (one post each) unless shrinking. False = off.
REPLACE_SEPARATIONS = True
# Growing firms post the vacancies their production plan needs (gap between sales plus stock target and current
# output, over output per worker), capped at doubling headcount in a month. False = original one post a month.
PLANNED_GROWTH_POSTS = True
# Revised public sector. (1) Government headcount is set only by gov_hire_fire (RAIS target), not by the profit and
# insolvency firing, which emptied Government within a few years. (2) Balanced budget, per municipality
# (Funds.settle_government_budget): public revenue pays the public payroll, then government purchases (input-output
# ratio to payroll), then policy money, and the rest is spent as public investment (input-output FBCF shares), also
# recorded as the regions' applied public money for the QLI fiscal leg. False = original, which multiplied the
# equally-divided share by the number of municipalities, never paid the FPM and local shares, destroyed the regions'
# share, and let Government firms spend their start-up capital as demand.
GOV_REVISED = True
# Public wage rule (GOV_REVISED). A municipality's public jobs are split by level of government (input/gov_levels.csv,
# Ipea Atlas do Estado Brasileiro 2021; auxiliary/gov_levels.py). Federal and state staff are paid the observed
# multiple of private pay for their level (input/gov_pay.csv: Ipea Atlas state pay per level over the ACP's CEMPRE
# private pay, 2010; auxiliary/gov_pay.py) times the ACP's private pay per worker, its mean over GOV_PAY_BASE_MONTHS
# months after GOV_PAY_BURN_IN, then fixed in real terms. Municipal staff:
# 'premium': what private firms pay per unit of qualification (qualification ** PRODUCTIVITY_EXPONENT, the same split
#   as make_payment) times (1 + GOV_PREMIUM_MUNICIPAL), for the qualification Government actually employs; job seekers
#   are offered that times the municipality's mean private wage.
# 'cempre_ratio': GOV_WAGE_RATIO x the observed raw public/private wage ratio (input/gov_wage_ratio.csv, IBGE CEMPRE;
#   auxiliary/gov_wage_ratio.py) x the mean private wage.
# 'uniform': GOV_WAGE_RATIO x the mean private wage.
GOV_WAGE_RULE = 'premium'
# Public headcount by municipality and year (gov_hire_fire). 'census': Census 2010 militares e estatutários by
# residence x the national RAIS / Census ratio (input/gov_headcount_census.csv); 'pnad': the same Census count x the
# state's PNAD Contínua 2012 public employees / Census ratio (input/gov_headcount_pnad.csv). Path: the ACP's RAIS trend.
GOV_HEADCOUNT = 'pnad'
GOV_PREMIUM_MUNICIPAL = 0.0
GOV_WAGE_RATIO = 1.0
# Federal and state staff are paid from national and state revenue, not from the taxes raised in the ACP. True: when a
# municipality's budget cannot pay its public payroll (and the purchases and inputs that go with it), the shortfall is
# funded from outside the ACP, up to the federal and state staff's cost; the inflow is counted in
# Funds.external_public_funding. False: the budget caps the public wage.
GOV_EXTERNAL_FUNDING = True
# Public spending in the ACP. 'budget': as GOV_EXTERNAL_FUNDING sets, public investment is what the municipality's budget
# leaves, held in real terms after the base months. 'observed': the public payroll target (headcount and pay above), its
# purchases and inputs, and public investment at the national ratio to public payroll (input/public_spending_2010.csv,
# IBGE Contas Econômicas Integradas 2010) are paid every month; what the municipality's budget cannot pay comes from
# outside the ACP, and a budget above that is invested too.
GOV_SPENDING = 'observed'
# Months before, and months averaged for, the fixed real bases of federal and state pay and of public investment:
# public investment, the municipal budget's residual after payroll and purchases, is then held at its base months' real
# level, the difference paid from (or to) outside the ACP
GOV_PAY_BURN_IN = 12
GOV_PAY_BASE_MONTHS = 12
# The taxes pooled 'equally' (labour and firm taxes net of the FPM share, the state share of consumption tax, tax on
# bank interest, the import tax that returns) are federal and state revenue. True: they leave the ACP through the
# external account (money_public_taxes_out), so the net public transfer is GOV_EXTERNAL_FUNDING minus these. False: they
# stay and fund the municipalities' budgets, while GOV_EXTERNAL_FUNDING still pays in (money grows ~25 %/yr in PALMAS).
# Off until the model has the federal spending that comes back (pensions, Bolsa Família, SUS): with only the payroll
# transfer, BH and Goiânia pay out ~10x what returns and unemployment reaches 35 % (step test 2026-09-29).
PUBLIC_TAXES_OUT = False
# Education of a vacancy. 'off': none. 'census': each vacancy draws its level from the Census 2010 employees of its
# sector in the run's municipalities and is filled from applicants of that level; it stays open if none applies.
# 'municipality': as 'census', the level from the Census 2010 employees of its sector working in the firm's
# municipality (input/posting_education_2010.csv), the run's sector mix by place of work where that cell has under
# 30 sample persons.
POSTING_EDUCATION = 'municipality'
# With POSTING_EDUCATION 'census': True, a vacancy with no applicant of its level samples, after the first pass, the
# seekers of any level still unmatched, with the HIRING_SAMPLE weights. False: it stays open.
POSTING_EDUCATION_FALLBACK = False
# True, with POSTING_EDUCATION 'census' or 'municipality': each vacancy samples seekers of every level with the
# HIRING_SAMPLE weights, and its level is a minimum. It hires a sampled seeker at or above the minimum, the closest
# level first, else the most educated below it. POSTING_EDUCATION_FALLBACK does not apply. False: the level filters
# the seekers before the sample.
POSTING_EDUCATION_SCREEN = True
# 'census': each sector's output per worker (input/sector_productivity.csv, builders 1) is divided by its Census 2010
# employees' mean qualification ** PRODUCTIVITY_EXPONENT over the all-employee mean (world/firms.education_factors).
# 'off': as the file.
SECTOR_PRODUCTIVITY_EDUCATION = 'census'
# True: an agent's chance of being in the labour force also follows its education level, the Census 2010 active share of
# its level over that of all levels for its sex and age group, rescaled so each municipality's sex x age group keeps
# its share (world/participation.py, input/participation_education_2010.csv). False: by sex, age group and
# municipality only.
PARTICIPATION_EDUCATION = True
# Percentage of employees' firms hired by distance
PCT_DISTANCE_HIRING = 0.2
# GOV_REVISED False: Government's wage share exp(-unemployment x this)
RELEVANCE_UNEMPLOYMENT_SALARIES = 1.5
# Candidate sample size for the labor market
HIRING_SAMPLE_SIZE = 20
# 'score': each posting scores a sample of HIRING_SAMPLE_SIZE seekers, a global greedy pass matches by score, then
# COMMUTE_ACCEPTANCE. 'applications': each seeker applies to HIRING_SAMPLE_SIZE postings drawn without replacement with
# weight A[last sector, posting sector] x P(commute minutes), A the PME 2010 sector moves (input/
# pme_sector_transitions_2010.csv, j2j rows for employees, u2e for the unemployed, Census sector mix of the seeker's
# level for a seeker never employed), P the COMMUTE_ACCEPTANCE curve. Each posting ranks its applicants of its
# POSTING_EDUCATION level first, then by qualification, then by job value. Firm-proposing deferred acceptance: a seeker
# keeps the offer of highest job value (LaborMarket.job_value). Needs POSTING_EDUCATION 'census' and COMMUTE_ACCEPTANCE.
HIRING_RULE = 'score'
# 'commute': under HIRING_RULE 'score', each posting draws its HIRING_SAMPLE_SIZE seekers without replacement with weight
# P(t) of the COMMUTE_ACCEPTANCE curve, t the seeker's one-way minutes to the firm. 'metro': every seeker in the metro
# with equal weight. 'commute_only': the 'commute' sample, a score without the commute term (CB_COMMUTING 0) and no
# acceptance draw, so a posting takes its sampled seekers in draw order. 'commute' and 'commute_only' need
# COMMUTE_ACCEPTANCE. 'gravity': each posting draws its seekers without replacement with weight
# exp(-HIRING_TIME_DECAY x minutes + HIRING_MUNICIPALITY_WEIGHT x [seeker lives in the firm's municipality]), minutes
# by car for car owners, with no commute term in the score and no acceptance draw; needs a travel-time matrix.
HIRING_SAMPLE = 'gravity'
# Per minute and the log weight of the firm's own municipality, by ACP ('default': the others), for HIRING_SAMPLE
# 'gravity': doubly constrained gravity model of Census 2022 home-work flows (commuters returning daily, minutes under
# TRANSPORT_BASE 'census2022'), private/analysis/enmu/census2022_work_choice.py. Manaus is one municipality and takes
# 'default', the inverse-variance mean of the other five. The weight of Brasilia, Fortaleza and Goiania is fitted inside
# the model with HIRING_WITHIN_DECAY set, on the Census 2022 share of periphery employee jobs held by core residents.
HIRING_TIME_DECAY = {'BAIXADA SANTISTA': 0.0434, 'BRASILIA': 0.0256, 'FORTALEZA': 0.0443, 'GOIANIA': 0.0569,
                     'TERESINA': 0.0275, 'default': 0.0415}
HIRING_MUNICIPALITY_WEIGHT = {'BAIXADA SANTISTA': 2.232, 'BRASILIA': 3.88, 'FORTALEZA': 3.45, 'GOIANIA': 3.84,
                              'TERESINA': 2.340, 'default': 2.510}
# Per minute, by ACP ('default': the others), for HIRING_SAMPLE 'gravity': the time decay among seekers living in the
# firm's municipality, their total weight kept as under HIRING_TIME_DECAY. None: HIRING_TIME_DECAY. Fitted inside the
# model on the Census 2022 share within 30 minutes of daily commuters working in their own municipality. Baixada
# Santista keeps HIRING_TIME_DECAY.
HIRING_WITHIN_DECAY = {'BRASILIA': 0.09, 'FORTALEZA': 0.08, 'GOIANIA': 0.12, 'MANAUS': 0.16, 'TERESINA': 0.08,
                       'default': None}
# The sample rule of the start-up hiring rounds, any HIRING_SAMPLE value; None: HIRING_SAMPLE
HIRING_SAMPLE_STARTUP = None
# Under 'commute' and 'commute_only': each seeker's sample weight is P(t) raised to this power. With the exponential
# acceptance curves it multiplies the decay rate per minute. 1: P(t) as fitted
HIRING_SAMPLE_DECAY = 1.0
# 'census': at start-up each firm other than Government posts while its staff is below its quota: its municipality's
# share of Census 2010 employees with or without carteira by place of work, public administration left out
# (input/census_jobs_workplace_2010.csv), of the firm jobs to fill, split equally among the municipality's firms
# (world/startup_jobs.py). 'off': every such firm posts one vacancy a round until the unemployment target.
STARTUP_JOBS = 'census'
# 'census': a municipality whose share of the start-up firms (RAIS 2010 establishments by weighting area x
# PERCENTAGE_ACTUAL_POP) falls short of its share of the same Census 2010 employees gets the missing firms, spread over
# its weighting areas by population, sectors other than Government by the ACP shares (world/startup_jobs.py). 'rais': RAIS counts only.
STARTUP_FIRMS = 'census'

# Reduction size in case of eco innovation success: multiplies firm parameters
ENVIRONMENTAL_EFFICIENCY_STEP = .99
# Innovation process probability: 1 - exp(lambda * investment / wage_base)
ECO_INVESTMENT_LAMBDA = 10
# Adjustment factor for emissions within firms
EMISSIONS_PARAM = 1000
# Money base the sector emission intensities (tCO2e per R$ million of gross output) multiply.
# 'output': the firm's monthly revenue. 'value_added': revenue less input cost.
EMISSIONS_BASE = 'output'

# GOVERNMENT ####################################################################
# ALTERNATIVE OF DISTRIBUTION OF TAXES COLLECTED. REPLICATING THE NOTION OF A COMMON POOL OF RESOURCES ################
# Alternative0 is True, municipalities are just normal as INPUT
# Alternative0 is False, municipalities are all together
ALTERNATIVE0 = True
# Apply FPM distribution as current legislation assign TRUE
# Distribute locally, assign FALSE
FPM_DISTRIBUTION = True
# alternative0  TRUE,           TRUE,       FALSE,  FALSE
# fpm           TRUE,           FALSE,      TRUE,   FALSE
# Results     fpm + eq. + loc,  locally,  fpm + eq,   eq

# POLICIES #######################################################################
# POVERTY POLICIES. If POLICY_COEFFICIENT=0, do nothing.
# Size of the budget designated to the policy
POLICY_COEFFICIENT = 0
# Policies alternatives may include: 'buy', 'rent' or 'wage' or 'no_policy'. For no policy set to empty strings ''
# POLICY_COEFFICIENT needs to be > 0.
POLICIES = "no_policy"

# POLICY_MCMV indicates whether MCMV is active
POLICY_MCMV = True
# MCMV Faixa 1 allocation. 'municipal': each municipality's pot buys new units for sale in the municipality for its
# own poorest renters. 'metro': the municipalities' top-ups go into one ACP pot that buys the cheapest new units for
# sale anywhere in the ACP for the ACP's poorest renters.
MCMV_ALLOCATION = 'metro'
# MCMV_COMMISSION (needs MCMV_ALLOCATION 'metro'): instead of buying units for sale, the metro pot commissions
# quality-1 units from construction firms at the ACP's FAR price per unit of the year (input/mcmv_ceiling.csv), one
# contract per firm a month while its uncommitted money covers one, and hands each finished unit to the ACP's poorest
# renter. The works cost of a commissioned unit is scaled by the state Sinapi over IPCA of the year
# (input/sinapi_ipca.csv).
MCMV_COMMISSION = True
OGU_INVESTMENT = {'otimista': .25,
                  'tendencial': .09,
                  'pessimista': .04}
# None, or (last year, share): the OGU_INVESTMENT share applies from 2026 to the last year, this share after it
OGU_AFTER_DOSE = None
# FUNDS AVAILABILITY can be 'otimista', 'tendencial' or 'pessimista' [positive, tendencial or negative perspectives].
# NOTICE: It interferes on both OGU investment and FGTS AND SBPE investments
FUNDS_AVAILABILITY = 'tendencial'
# Programme funds come from outside the ACP. The OGU and the FGTS and SBPE lines are their shares of last month's
# municipal GDP for FUNDS_BURN_IN + FUNDS_BASE_MONTHS months; then of the municipality's real GDP over the base months
# (GDP / the national real GDP index, input/national_real_gdp.csv) times this year's index. FGTS and SBPE instalments
# go back to the national funds, out of the ACP.
FUNDS_BURN_IN = 12
# FGTS lending each month. 'gdp': the recursos_fgts share of FUNDS_AVAILABILITY times the municipal GDP above. 'data':
# the municipality's MCMV-FGTS money per resident of the year (value financed + subsidy, R$ of 2010,
# input/fgts_money_pc.csv, auxiliary/fgts_money.py) over REAIS_PER_MONEY_UNIT and 12, times its residents in the model
FGTS_FUNDS = 'data'
# True: FGTS money a municipality does not lend in a month stays available until the end of the year (an annual
# budget); False: each month's money replaces the last
FGTS_FUNDS_CARRY = True
FUNDS_BASE_MONTHS = 12
INCOME_MODALIDADES = {'faixa1': .38,
                      # 'rural': .38,
                      'melhorias': .38,
                      'fgts': .65,
                      'sbpe': .85
                      }
# Scalar aliases — income quantile ceilings for subsidised credit channels.
# Families with permanent_income BELOW this quantile of the current income distribution
# qualify for that channel. Mirrors INCOME_MODALIDADES['fgts'/'sbpe'] but exposed as
# individual scalars so OAT sensitivity can sweep them without touching the dict.
FGTS_INCOME_QUANTILE = 0.70
SBPE_INCOME_QUANTILE = 0.85
# Mirrors INCOME_MODALIDADES['melhorias'] but exposed as a scalar so OAT sensitivity
# can sweep it without touching the dict.
MELHORIAS_INCOME_QUANTILE = 0.38
TOTAL_TARGETING_POLICY = False
# Without TOTAL_TARGETING_POLICY, the order in which eligible families receive units. 'random': a seeded lottery each
# month. 'region': region-id order, so families of the lowest AP codes come first (the tag ps3-model-2026.3 rule).
MCMV_FAMILY_ORDER = 'random'
POLICY_MELHORIAS = False
# Share of the works' market price the state pays for a melhorias upgrade. The works
# are the .5 -> 1 quality delta, worth `size * .5 * region.index` under
# House.update_price, which is the house's own pre-upgrade price. At 1 the builder
# earns the same revenue per unit of construction capacity as it would by putting that
# capacity into a new house and selling it, so the contract is capacity-neutral.
UPGRADE_COST = 1
POLICY_DAYS = 360
# Days until environmental policies start
ECO_POLICY_DAYS = 360 * 5
# Size of the poorest families to be helped
POLICY_QUANTILE = 0.2
# Change of policy for collecting consumption tax at:
# firms' municipalities origin (True) or destiny (consumers' municipality)
TAX_ON_ORIGIN = True
# BNDES test with (True) and without (False) TRANSPORT investments.
# Variation in time_travel implemented in labor market decisions -- BNDES test
TRANSPORT_TIME = False
# Opening schedule of the network (world/transport.py): list of [date, spec], date 'YYYY-MM-DD' or a year,
# spec a matrix state ('base', 'nec', ...) or phi in [0, 1] blending base into nec. Base before the first date.
# None: static network for the whole run, chosen by TRANSPORT_TIME.
# E.g. 14-year phase-in from 2026: transport.linear_phase_in(2026, 14)
TRANSPORT_SCHEDULE = None
# None: input/transport/travel_times_<ACP>.parquet or the partner file. 'trips' or 'area': the ENMU zone matrices (2054,
# morning peak) converted to PS3 regions with that weighting, states base, padrao, otimizado and car
# (tools/transport/partner_matrix.py, private files).
# Where the processing ACPs have no matrix of these weights, the settings that read minutes fall back (Simulation.data_fallbacks)
TRANSPORT_WEIGHTS = 'trips'
# The state TRANSPORT_TIME switches to and a TRANSPORT_SCHEDULE phi blends toward: 'nec' in the DF partner file,
# 'padrao' or 'otimizado' in the ENMU zone matrices.
TRANSPORT_FUTURE = 'nec'
# 'census': a job candidate accepts an offer with probability P(t) / P(0), logistic in its one-way commute minutes, T50
# and T_SCALE fitted per ACP to the Census 2010 home-to-work bands (input/commute_acceptance_2010.csv,
# auxiliary/commute_acceptance.py, world/transport.CommuteAcceptance). 'census2022': T50 and T_SCALE per ACP and mode,
# fitted to the Census 2022 bands of private-vehicle and of transit commuters (input/commute_acceptance_2022.csv).
# Both need TRANSPORT_WEIGHTS. 'off': every offer is accepted.
COMMUTE_ACCEPTANCE = 'census2022'
# 'census': car minutes of the ENMU zone matrices (state 'car', free flow) times the ACP's congestion factor, which
# makes the car-to-transit time ratio that of the Census 2022 commutes (input/car_congestion_2022.csv,
# auxiliary/car_congestion.py). 'off': free flow.
CAR_CONGESTION = 'census'
# 'census2022': the matrix minutes of each origin weighting area to each municipality scaled to the Census 2022 reported
# minutes of that flow, by mode (input/transport/census_ratio_2022__<TRANSPORT_WEIGHTS>.parquet, auxiliary/
# census_minutes.py), every state of a pair by the same transit ratio and the car minutes by the private ratio, so the
# partner networks set the change between states and the Census the base level. CAR_CONGESTION is then unused, and
# COMMUTE_ACCEPTANCE 'census2022' reads its curves fitted on these minutes (input/commute_acceptance_2022_census_base.csv).
# 'partner': the matrices as delivered.
TRANSPORT_BASE = 'census2022'
# 'logit': buyers and renters choose among the houses they can pay for by housing-service value minus the family's
# commuting time cost plus a Gumbel draw, settled renters move only to a house of higher value, and the time cost as a
# share of income adds to the need to enter the housing market (world/location.py). Needs a travel-time matrix.
# 'off': buyers take the most expensive house they can pay for, renters a random one in budget.
LOCATION_CHOICE = 'logit'
# Scale of the Gumbel draw as a share of the mean monthly price x rent ratio of the family's sample. 0: no draw
LOCATION_CHOICE_SCALE = 0.0
# Housing-service value in the location choice. 'price': the house price. 'intrinsic': the price before the
# time-on-market and vacancy terms, minus the difference between the price and that value (world/location.py)
LOCATION_VALUE = 'intrinsic'
# Value of commuting time as a share of the hourly salary: Small (2012) p. 5, USDOT (2016) p. 11. Sensitivity 0.74:
# World Bank (2023, Wardman et al.) p. 26, Tab. 4.4, LMIC urban in-vehicle time
VOT_WAGE_SHARE = 0.5
# 'region': house prices respond to their region's vacancy, shrunk toward the municipality's by empirical Bayes
# (world/location.regional_vacancy). 'acp': the vacancy of all houses in the run.
VACANCY_SCOPE = 'region'
# 'region': a builder values a project in a region at that region's vacancy (world/location.regional_vacancy, last
# month's), the same vacancy factor house prices use under VACANCY_SCOPE 'region'. 'acp': at the vacancy of all houses.
# The chance of planning at all follows the vacancy of all houses either way.
BUILD_VACANCY_SCOPE = 'region'
# LOANS ##############################################################################
# Maximum age of borrower at the end of the contract
MAX_LOAN_AGE = 70
# Used to calculate monthly payment for the families, thus limiting maximum loan by number of months and age
# Because permanent income includes wealth, it should be just a small percentage,
# otherwise compromises monthly consumption.
LOAN_PAYMENT_TO_PERMANENT_INCOME = 0.35
# Refers to the maximum loan monthly payment to total wealth
# MAX_LOAN_PAYMENT_TO_WEALTH=.4
# Refers to the maximum rate of the loan on the value of the estate
MAX_LOAN_TO_VALUE = 0.8
# Share of the price FGTS loans and MCMV subsidies cover (MCMV-FGTS contracts for new units, 2010-22, median)
MAX_LOAN_TO_VALUE_FGTS = 0.84
MAX_LOAN_TO_VALUE_SBPE = 0.90
# This parameter refers to the total amount of resources available at the bank.
MAX_LOAN_BANK_PERCENT = 0.6
BANK_DEPOSIT_RESERVE = .2
# The bank and the rest of Brazil: deposits earn each month's rate every month; the cash earns nothing; every month the
# bank's equity (cash plus the remaining principal of market loans, minus deposits) returns to its initial value, the
# difference leaving the ACP or covered from outside.

# HOUSING AND REAL ESTATE MARKET #############################################################
CAPPED_TOP_VALUE = 1.3
CAPPED_LOW_VALUE = 0.7
# Vacancy-price sensitivity: formula is 1 + (VACANCY_PRICE_REFERENCE - vacancy) * OFFER_SIZE_ON_PRICE
# Symmetric around the reference: tight markets (vacancy < reference) generate a premium;
# slack markets (vacancy > reference) generate a discount.
OFFER_SIZE_ON_PRICE = 5
# Vacancy rate at which prices sit at base level — the market equilibrium point.
VACANCY_PRICE_REFERENCE = 0.08
# TOO LONG ON THE MARKET:
# value=(1 - MAX_OFFER_DISCOUNT) * e ** (ON_MARKET_DECAY_FACTOR * MONTHS ON MARKET) + MAX_OFFER_DISCOUNT
# AS SUCH (-.02) DECAY OF 1% FIRST MONTH, 10% FIRST YEAR. SET TO 0 TO ELIMINATE EFFECT
ON_MARKET_DECAY_FACTOR = -0.02
# LOWER BOUND, THAT IS, AT LEAST 60% PERCENT OF VALUE WILL REMAIN AT END OF PERIOD, IF PARAMETER IS .6
MAX_OFFER_DISCOUNT = 0.65
# UPPER BOUND: maximum price premium in tight markets (vacancy near zero)
MAX_OFFER_PREMIUM = 1.3
# How strong construction firms respond to vacancy.
# Used in exponential suppression: P(skip) = 1 - exp(-vacancy * sensitivity).
# At equilibrium vacancy (8%) → ~54% skip; at 15% → ~77% skip; at 25% → ~91% skip.
BUILD_VACANCY_SENSITIVITY = 9.77
# Percentage of households pursuing new location (on average families move about once every 20 years)
# Brazilian households move on average every 15-20 years → 0.4-0.5% per month.
# At 2.5% the buyer pool (~470/month in BH) far exceeds monthly housing supply (~14),
# so the wealthiest buyers absorb all supply regardless of need-based scoring.
# At 0.5% the pool (~94/month) is closer to supply, allowing some months where
# available houses exceed active buyers and vacancy begins to accumulate.
PERCENTAGE_ENTERING_ESTATE_MARKET = 0.005
NEIGHBORHOOD_EFFECT = 0.2
# 'legacy': a house stays on the sales list after a family moves in, a house sold stays in the month's submarket list
# and can be sold again the same month, and a buyer moves only between houses it owns, so a tenant that buys keeps
# renting. 'occupy': only vacant houses are for sale, a house is sold at most once a month, and a tenant that buys moves
# into the house.
HOUSING_PURCHASE = 'occupy'
# 'off': buyers go through their submarket one at a time and each buys the first house it can pay for. 'filatova'
# (Filatova et al. 2009): in rounds, each buyer bids on its preferred house and each house goes to its highest bid,
# priced as now at (ask + bid) / 2; bids are capped at the ask x (1 + ε), ε = (buyers - houses) / (buyers + houses) of
# the submarket, at least zero, in place of CAPPED_TOP_VALUE (markets/housing.py)
HOUSING_BIDDING = 'filatova'
# 'sample': a buyer draws 3 x SIZE_MARKET houses at random from its submarket and its means are savings plus its
# largest loan. 'means': its means with a loan are at most savings / (1 - its loan-to-value cap), and it draws the
# houses from those it can bid on (not occupied, within its means) (markets/housing.py terms, reachable)
HOUSING_SEARCH = 'means'
# FGTS_ACCOUNT: workers' FGTS accounts (world/fgts.py). A firm's hire is formal at the Census 2010 share of employees
# with a signed work card of its municipality, education level and sector (input/formal_share_2010.csv); each month
# FGTS_DEPOSIT_RATE of a formal employee's salary goes from the labour tax into the worker's account; the balance is
# withdrawn on losing the job, leaving the labour force or at death, and counts in a purchase by a family that owns no
# house once the member has FGTS_MIN_MONTHS months of deposits (Lei 8.036/1990, arts. 15 and 20)
FGTS_ACCOUNT = True
FGTS_DEPOSIT_RATE = 0.08
FGTS_MIN_MONTHS = 36
# Months between two uses of FGTS balances to pay down an FGTS or SBPE housing loan (Lei 8.036, art. 20, VI)
FGTS_AMORTIZE_MONTHS = 24
# Balance a formal employee holds at the start, in years of its deposits: FGTS active accounts at the end of 2010 over
# the year's gross deposits, R$ 188.45 bn / R$ 61.80 bn (Caixa, Demonstrações financeiras do FGTS 2010)
FGTS_INITIAL_YEARS = 3.05

# RENTAL #######################
# Reais (2010) per model money unit (κ). Converts Census income into each family's initial permanent income, which
# drives the first rental market at generation (#30). Step 1 of the units plan measured κ ≈ 880-1,100 from household
# income in Goiânia (≈ 1,100 from rents, 1,300-1,500 from wages)
REAIS_PER_MONEY_UNIT = 1000
INITIAL_RENTAL_SHARE = 0.40
# Monthly rent per unit of size x quality x region index, in model money: the level of rents (world/house_values.py)
INITIAL_RENTAL_PRICE = 0.002
# Level of rents and house prices. 'legacy': INITIAL_RENTAL_PRICE. 'census': in each ACP, scaled so that the mean rent
# of the houses rented at the start equals the Census 2010 mean rent of its renting households (input/rent_AP_2010.csv)
# 'census_ap': the same ACP level, divided among its areas (APs) in proportion to each area's Census mean rent,
# shrunk toward its municipality's, over its expected quality x index (world/house_values.py). Land then takes the
# area's value above the ACP level (House.land_cost)
RENT_LEVEL = 'census_ap'
# House values: rents keep the level of INITIAL_RENTAL_PRICE x size x quality x region index; prices are rent x 12 /
# RENTAL_YIELD, the FipeZAP 2010 national gross rental yield; builders' cost is size x the Sinapi 2010 cost per m² of
# the state (input/sinapi_2010.csv) x the CUB/m² 2010 ratio of the quality's finish standard to the normal one
# (input/cub_2010.csv) x productivity over its mean, in money, plus land at LOT_COST of the house value
# (world/house_values.py)
RENTAL_YIELD = 0.0664
# Dwelling quality classes (DPP0-DPP5, labels .5-5). 'label': input/dpp_2010_quali.csv, the label multiplies value
# per m², sizes lognormal around the region's mean floor area. 'census': input/dpp_2010_quali_v2.csv (each tract in
# one class, auxiliary/dpp_classes_2010.py), value per m² multiplied by the class's Census 2010 rent step in the ACP
# and sizes in proportion to Census rooms of the class (input/quality_rent_2010.csv, input/quality_rooms_2010.csv,
# auxiliary/quality_census_2010.py). Builders build classes 2 to 5 at their shares of the 2010 stock, sizes from Census
# rooms of the class, MCMV commissions class 2. Building costs keep the labels.
HOUSE_CLASS_VALUES = 'census'
# Maximum fraction of permanent income a household will commit to rent when choosing to move.
# 0.3 matches the Brazilian "comprometimento de renda" standard used in PlanHab/MCMV eligibility.
# Applies only to already-housed families in maybe_move; homeless families are unaffected.
MAX_RENT_TO_INCOME_RATIO = 0.3

# HOUSING PURCHASE DECISION #######################
# Minimum fraction of target house price that must be held in savings + bank deposits
# before a family enters the housing market. Enforces equity accumulation before buying
# (consistent with MAX_LOAN_TO_VALUE = 0.80, which already requires 20% equity at negotiation).
MIN_DOWN_PAYMENT_FRACTION = 0.20
# Months of current wages kept as a liquid emergency buffer before depositing surplus
# in the bank. Anchored to wages (not permanent income) so the buffer tracks actual
# cash needs rather than compounding with house appreciation or interest returns.
# 3 months matches standard financial-planning guidance for employed households.
SAVINGS_BUFFER_MONTHS = 2
# Scales the opportunity-cost term in decision_enter_house_market.
# opportunity_cost = max(0, bank_rate - RENTAL_YIELD / 12) × HOUSING_FINANCIAL_WEIGHT
HOUSING_FINANCIAL_WEIGHT = 60
# Minimum months of permanent income that must remain liquid after the down payment.
# Discourages families from locking all savings into a house and being cash-poor.
# At 6 months: a family spending 100% of available savings on a down payment scores
# a full liquidity_penalty of 1.0, reducing their entry score significantly.
LIQUIDITY_BUFFER_MONTHS = 6

# CONSTRUCTION #################################################################################
# LICENSES ARE URBANIZED LOTS AVAILABLE FOR CONSTRUCTION PER NEIGHBORHOOD PER MONTH.
# Expected number of NEW licenses created monthly by region (neighborhood). Set to 0 for no licenses.
# Reduced from 3 → 1: at 3/region the pool accumulated so fast that licenses never
# constrained which regions could be built in; at 1/region repeatedly chosen profitable
# regions can run short, providing a secondary throttle alongside BUILD_VACANCY_SENSITIVITY.
EXPECTED_LICENSES_PER_REGION = 1.5
# Minimum total licenses issued city-wide per month, regardless of number of regions.
# Small cities (few neighborhoods) have proportionally more free urban land and should not
# be starved by low per-region rates. Effective rate = max(EXPECTED_LICENSES_PER_REGION, floor/n_regions).
# At 6: an 8-region city gets max(0.65, 0.75)=0.75/region; a 76-region city is unchanged at 0.65.
# Set to 0 to disable (pure per-region Poisson with no floor).
LICENSE_MIN_CITY_MONTHLY = 10
# PERCENT_CONSTRUCTION_FIRMS = 0.07 This has been deprecated with the introduction of sectors
# Months that construction firm will divide its income into monthly revenue installments.
# Although prices are accounted for at once.
CONSTRUCTION_ACC_CASH_FLOW = 12
# Cost of lot in PERCENTAGE of construction
LOT_COST = 0.15
# 'share': land is LOT_COST of the house's value (House.land_cost), under RENT_LEVEL census_ap plus the region's rent
# factor above the ACP's. 'residual': the reference value is the same house at the ACP's rent factor and at the mean
# region index over all houses, land is the house's value less (1 - LOT_COST) of the reference value, at least zero,
# so the builder's margin is the same in every region valued above the reference.
LAND_RULE = 'share'
# Self-built housing (world/selfbuild.py, needs HOUSE_CLASS_VALUES 'census'). True: a new household that finds no
# house to buy or rent buys a plot in its municipality (LOT_COST of a finished class-2 house) and moves into a class-.5
# house; it pays the materials of the finished house each month up to the house's rent, and the house becomes class 2
# when they are paid (materials: the low standard cost per m² times the Sinapi materials share, input/sinapi_materials.csv)
SELF_BUILT = True
# Household formation (MARRIAGE 'census'): 'unions', a couple who both live with other adults always forms a household
# of its own. 'headship': each municipality has a target number of households, the Census headship rates of its zone by
# sex and age group times its persons (input/headship_rates.csv, 2010 to 2022). A couple forms its own only below the
# target, and below it a twelfth of the shortfall leaves home each month (world/headship.py)
HOUSEHOLD_FORMATION = 'headship'
# Where a man goes after a separation (HOUSEHOLD_FORMATION 'headship'): 'own', a household of his own. 'relatives': while
# the municipality is at or above its target, he returns to the household he left to form or join the couple, at the
# Census share of men out of a union who live in a relative's household (input/separation_home.csv, by area and age),
# when that household still has a house. Otherwise he forms his own
SEPARATION_HOME = 'own'
# Initial percentage of vacant houses
HOUSE_VACANCY = 0.1
# MAX_NUMBER OF HOUSES IN STOCK
MAX_HOUSE_STOCK = 36
# Categories of submarkets for the housing markets
PERC_HOUSE_CATEGORIES = [0.4, 0.3, 0.2, 0.1]
# HOW LARGER IS CONSTRUCTION FIRMS PROFIT RELATIVE TO USUAL MARKUP (firms' productivity, given current prices)
CONSTRUCTION_FIRM_MARKUP_MULTIPLIER = 5

# POPULATION AND DEMOGRAPHY
# Agents per area at the start: the area's Census 2010 total at PERCENTAGE_ACTUAL_POP rounded once and its sex x age
# cells filled by largest remainder. Education is drawn per agent for its age group (world/education.py), partners by
# the Census couples' education (world/family_matching.py), wages split by qualification ** PRODUCTIVITY_EXPONENT
# times a Census age profile and a persistent individual factor (input/wage_dispersion_2010.csv), each area's initial
# Census income shared among its families by those weights. Who is in the labour force follows Census 2010
# participation by sex, age group, municipality and education level (world/participation.py); start-up hiring stops
# at the Census share of the active without a job. Federal benefits (RGPS, BPC, Bolsa Família) are paid from outside the ACP
# (world/social_transfers.py); own-account workers share their sector's own-account part of every purchase
# (world/own_account.py); public jobs follow the Census 2010 public servants by residence x the state's PNAD Contínua
# public employment ratio (input/gov_headcount_pnad.csv). Immigration and emigration steer each municipality to its
# population at the start grown at its 2010-2022 Census rate, housed and removed within it.

# Families run parameters (on average) for year 2000, or no information. 2010 uses APs average data
EXOGENOUS_HEAD_RATE = False
MEMBERS_PER_FAMILY = 2.5
MARRIAGE_CHECK_PROBABILITY = 0.03
# 'legacy': any adult may marry at MARRIAGE_CHECK_PROBABILITY x the age table, leaving a partner behind.
# 'census': partners are linked; couples separate at the 2010 divorce rate of the woman's age, the man leaving with half
# the household's savings, and adults not in a union form one at the Census 2010 rate of their sex and age
# (input/union_rates_2010.csv); a new household buys a house if it can afford one, else rents.
MARRIAGE = 'census'
# Fertility and mortality by age (input/Demografia, rows are five-year groups named by their first age): 'next', an age
# without its own row takes the rate of the next group up. 'lower', it takes the rate of its own group
AGE_GROUP_LOOKUP = 'lower'
# Rounding of each region's Census cells (sex x single age) to agents at start-up: 'remainder', the agents left after
# rounding down go to the cells with the largest remainders. 'random', they go to cells drawn with probability equal to
# their remainder (seeded by the run's seed and the region), so small cells such as the oldest ages keep their share
STARTUP_ROUNDING = 'random'
# 'market': a new household from a union or a separation tries a purchase only when it has savings, at market credit
# terms, and partners leaving for a union bring no savings. 'credit': it is given the credit terms of that month's
# housing market by income (FGTS, SBPE, market), tries a purchase whatever its savings, each partner leaving for a
# union brings a per-person share of the household's savings, and immigrants try a purchase in their municipality
# before renting.
HOUSEHOLD_ACCESS = 'credit'
# 'off': immigrant families start with permanent income 1. 'census2022': their permanent income is the municipality's
# mean permanent income per resident aged 10+ times the ratio of arrivals from outside the concentration area to stayers
# in household income per capita (Census 2022, input/census2022_migrant_income.csv), times their members aged 10+.
MIGRANT_INCOME = 'census2022'

# CONSUMPTION #############################################################
# Fraction of permanent income actually spent on goods; remainder flows to savings.
CONSUMPTION_PROPENSITY = 1
# Household wealth norm, on liquid wealth (cash and bank deposits) against WEALTH_TARGET_MONTHS of permanent income:
# spending moves by WEALTH_ADJUSTMENT of the gap each month, up above the target and down below it, drawing on deposits
# for any spending cash cannot cover. Agents aged 10+ start with WEALTH_TARGET_MONTHS of their area's Census income per
# person times their lognormal(3, 0.5) draw over its mean (immigrants: the ACP's initial income per person); the
# permanent-income average starts full of the Census permanent income.
WEALTH_TARGET_MONTHS = 4.5
WEALTH_ADJUSTMENT = 1 / 12
# Months from the start before the norm applies
WEALTH_NORM_BURN_IN = 24
# Fraction of accumulated balance government firms spend each month; remainder carried forward.
GOVERNMENT_EXECUTION_RATE = 1

# TAXES ##################################################################
TAX_CONSUMPTION = 0.15
TAX_LABOR = 0.15
TAX_ESTATE_TRANSACTION = 0.004
TAX_FIRM = 0.15
TAX_PROPERTY = 0.012
TAX_TRANSPORT = 0

# EMISSIONS POLICIES ######################################################
# Taxes on emission are given by tax * total_emissions. Roughly R$ * tonCO2. .1 is about R$10
# Brazil taxes no emissions: 0 in the baseline; policy arms set it (runner_emissions.py)
TAX_EMISSION = 0
# Subsidies in (0,1) is the amount of investment paid by the gov(subsidies * total_invested)
# 0 is none, 1 is full. With TAX_EMISSION = 0 a subsidy is paid unfunded (Firm.decision_on_eco_efficiency),
# so the baseline keeps both off
ECO_INVESTMENT_SUBSIDIES = 0
TARGETED_SUBSIDIES = False
TARGETED_SECTORS = ['Agriculture', 'Transport', 'Utilities']
CARBON_TAX_RECYCLING = False
CARBON_RECYCLING_QUANTILE = 0.25

# Consumption_equal: ratio of consumption tax distributed at state level (equal)
# Fpm: ratio of 'labor' and 'firm' taxes distributed per the fpm ruling
TAXES_STRUCTURE = {"consumption_equal": 0.1875, "fpm": 0.235}
# Tax rates. 'legacy': the TAX_* values above, TAX_CONSUMPTION on every sale, TAX_LABOR also on rents. 'data': 2010
# national accounts (auxiliary/taxes_2010.py): taxes on products by selling sector on every sale, sales to the rest of
# Brazil included and collected where produced (input/product_tax_2010.csv); TAX_LABOR, TAX_FIRM, TAX_RENT (input/taxes_2010.csv); TAX_PROPERTY, the ACP's IPTU over
# its housing stock value (input/tax_shares_2010.csv).
TAX_RATES = 'data'
# Where taxes go. 'legacy': consumption tax 'consumption_equal' to 'equally' and the rest locally, FPM a share of labour
# and firm taxes, PUBLIC_TAXES_OUT as set. 'data': the ACP's municipal share of product taxes (ISS + cota-parte ICMS,
# input/tax_shares_2010.csv) locally, the rest with labour, firm and bank taxes to the Union and the state, out of the
# ACP; each municipality receives its observed FPM per resident in real terms (input/fpm_real_pc.csv) from outside.
TAX_ROUTING = 'data'
# Official pensions paid to residents (world/social_transfers.py). 'rgps': RGPS benefits per municipality
# (input/social_transfers_2010.csv). 'census': Census 2010 pensioners per resident and mean pension from an official
# institute, RGPS and RPPS (input/census_pensions_2010.csv).
PENSIONS = 'census'

# TRANSPORT ######################################################################################
# Cobb-Douglas parameters for matching utility:
# log(U) = α log_qualification + β log_commuting + γ log_wages
# GAMMA is 1 - alpha - beta
CB_QUALIFICATION = 0.0
CB_COMMUTING = .2
# The qualification term of the hiring score. 'minmax': the log of years of study rescaled to 0-1 across the month's
# candidates, floored at 0.001. 'log': the log of years of study (1 to 15), no rescaling.
QUALIFICATION_SCORE = 'minmax'

# 'census': every agent aged 16-70 owns a car with the Census 2010 probability of its ACP and wage decile, or of the
# agents without a wage (input/car_ownership_2010.csv, world/cars.py). 'census2022': the same rule on that table with
# each ACP's odds scaled so that the mean over the ten deciles is the private-vehicle share of the Census 2022
# motorised commuters (input/private_use_2022.csv, auxiliary/private_use_2022.py). 'deciles': job candidates with a
# wage draw from WAGE_TO_CAR_OWNERSHIP_QUANTILES at each search, the others own none.
CAR_OWNERSHIP = 'census2022'
# Car ownership by wage decile of the paid workers in a half sample of agents
WAGE_TO_CAR_OWNERSHIP_QUANTILES = [
    0.1174,
    0.1429,
    0.2303,
    0.2883,
    0.3395,
    0.4667,
    0.5554,
    0.6508,
    0.7779,
    0.9135,
]
# PUBLIC_TRANSIT_COST and PRIVATE_TRANSIT_COST reflect perceived commuting penalties,
# with higher values indicating greater sensitivity to distance when evaluating job offers.
# Employers pay vale-transporte (Lei 7.418/1985): a public transport commuter's fare above 6 % of the gross wage.
PRIVATE_TRANSIT_COST = .25
PUBLIC_TRANSIT_COST = .05
# Commuting money. 'distance': an employed agent pays its commute units times PRIVATE_TRANSIT_COST (car) or
# PUBLIC_TRANSIT_COST (transit). 'fare': a car owner pays nothing, and a transit commuter's monthly fare bill is
# FARE_INCOME_SHARE times the previous month's mean salary of employed agents. A firm pays the part of its employee's
# bill above 6 % of the salary, and the employee pays the rest out of the family's Transport budget. The salary is the
# gross wage times SALARY_SHARE (TAX_RATES 'data'), the gross wage otherwise. Each region's fares
# buy from every Transport seller with stock, pro rata to the value of its stock. The hiring score penalises commute
# time (or distance) alike for car owners and transit commuters.
TRANSPORT_MONEY = 'fare'
# The monthly bill of 50 transit fares as a share of the mean salary of the employed (TRANSPORT_MONEY 'fare'). 0.06 is
# ENMU's Rede Base for the RIDE-DF and 0.033 its Cenário Otimizado.
FARE_INCOME_SHARE = 0.06
# None, or the FARE_INCOME_SHARE of the future network: the share moves from FARE_INCOME_SHARE to this value with the
# share of the future network in force (0 on the base network, the phi of a TRANSPORT_SCHEDULE, 1 on a named state)
FARE_INCOME_SHARE_FUTURE = None
# Operating subsidy of a lower fare (TRANSPORT_MONEY 'fare', GOV_REVISED). 'off', or 'gap': each month, for every
# transit commuter paid that month, the bill at FARE_INCOME_SHARE less the bill in force goes into the commuter's home
# region's transport treasure and comes out of the home municipality's public investment at that month's settlement.
# What the investment cannot pay comes from outside the ACP (public_transfers). 'external': the same subsidy, all of it
# from outside the ACP, and the public investment stays whole.
FARE_SUBSIDY = 'off'
# None, or [first year, last year, share]: in each month of those years, share percent of the month's GDP of the run's
# municipalities comes in from outside the ACP and buys production from the ACP's construction firms
# (Funds.buy_public_works)
PUBLIC_WORKS = None
# Price of imported inputs (step 2b). 'exogenous': 1, the initial goods price held in real terms, plus freight, so local
# price rises do not feed back into import prices. 'local' (old model): the local seller's price plus freight.
IMPORT_PRICE = 'local'
# Sectors whose goods are traded with the rest of Brazil at P_imp = 1, the national input coefficients and final-demand
# shares buying transport margins from Transport. They price against the tradable average, their ceiling the lower of
# that average times (1 + PRICE_MARKUP_CAP) and import parity, 1 plus the product's national transport margin
# (input/transport_margins.csv, IBGE TRU 2015); refused demand does not raise their price; spending on them that no
# local firm served is bought outside. The other firms price against the non-tradable average.
TRADABLE_SECTORS = ['Agriculture', 'Mining', 'Manufacturing']
# Trade with the rest of Brazil follows the Brazilian interstate input-output system (Haddad et al.) for every buyer.
# The local share of product i is s_i = TRADE_POTENTIAL[i] x min(local output_i / local demand_i, 1); firms buy s_i of
# their national input coefficients locally and the rest outside, households and government import 1 - s_i of their
# spending. Exports of i = local output_i - s_i x local demand_i. Output (staff capacity) and demand (inputs, household,
# government and expected investment spending, fares) are measured in month 1 with s_i = TRADE_POTENTIAL[i]; recomputed
# once at month 4 with household spending scaled by the household income paid in months 2-3 over the month-1 permanent
# income. Exports are then held in quantity times the national real GDP index relative to month 1, times
# (price / P_imp) ** -EXPORTS_PRICE_ELASTICITY, and bought from every stocked firm of the sector by stock value.
# Construction and Government: s_i = TRADE_POTENTIAL[i], no exports. Written to trade_base.csv.
EXPORTS_PRICE_ELASTICITY = 1.0
# Exports after the last year of input/national_real_gdp.csv. 'hold': the index stays at its last value. 'population':
# the last value times the growth of the area's target population (the 2010-2022 Census growth of each municipality)
# since 1 January of that year, so exports per resident of the target stay at their last-year level.
EXPORTS_AFTER_DATA = 'population'
# Local output in the trade base. 'firms': the firms' staff capacity. 'market': the firms' staff capacity over 1 - the
# own-account pool's part of a purchase of the product (Construction and Government: the firms'), or plus the pool's
# output under OWN_ACCOUNT_POOL 'census', since every buyer pays the pool its part first.
TRADE_BASE_OUTPUT = 'market'
# Own-account pools: 'entry' members join and leave on the pool's pay against (1 - u) x the private wage of their level;
# 'census' members of each level held at the Census 2010 own-account share of the employed, joining from the month's
# job seekers, and each pool sells at most its members' output (own-account relative productivity,
# input/own_account_productivity_2010.csv), the rest of its share of a purchase going to the firms
OWN_ACCOUNT_POOL = 'census'
# Haddad et al. (2019, p. 614), F: 0.5 for products 1-87 (agriculture, mining, manufacturing), 0.9 for products 88-128
# (utilities, construction, trade and services)
TRADE_POTENTIAL = {'Agriculture': 0.5, 'Mining': 0.5, 'Manufacturing': 0.5, 'Utilities': 0.9, 'Construction': 0.9,
                   'Trade': 0.9, 'Transport': 0.9, 'Business': 0.9, 'Financial': 0.9, 'RealEstate': 0.9,
                   'OtherServices': 0.9, 'Government': 0.9}

# RUN DETAILS ###############################################################################
# Percentage of actual population to run the simulation
# Minimum value to run depends on the size of municipality 0,001 is recommended minimum
PERCENTAGE_ACTUAL_POP = 0.01

# QLI / IDHM DEVELOPMENT ######################################################################
# Monthly growth rate scaling factor. Calibrated so a municipality at the reference
# development level (QLI_GDP_NORM) grows ≈ +0.0007/month = +0.008/year, consistent
# with Brazilian IDHM improvement of ~0.006–0.010/year in 2010–2020.
# The logistic ceiling naturally slows growth as QLI approaches QLI_MAX.
QLI_GROWTH_RATE = 0.002
# Theoretical ceiling for the QLI/IDHM index (HDI max = 1.0).
QLI_MAX = 1.0
# Reference GDP per capita (model units) representing a typical Brazilian state capital
# at mid-calibration (≈ 2015). Sets the scale so that economic_driver ≈ 1.0 for an
# average city. Richer cities (higher GDP/pop) develop faster; poorer ones slower.
# Estimated from wave calibration data: median GDP/pop across capitals ≈ 3.5.
QLI_GDP_NORM = 3.5
# Weight of the FISCAL leg of the QLI driver: the share of the monthly growth impulse
# that comes from public spending per capita rather than from GDP per capita.
#   driver = (1 - w) * sqrt(gdp_pc / QLI_GDP_NORM) + w * sqrt(spend_pc / QLI_SPEND_NORM)
# At w = 0 the model behaves exactly as before this parameter existed, so the fiscal
# channel is a designed arm, not a silent change of the baseline. It is what lets a
# government move neighbourhood quality — and through region.index, house prices — by
# collecting or transferring differently; FPM is redistributive, so spend per capita
# varies across municipalities independently of GDP per capita.
QLI_TAX_WEIGHT = 0.0
# Reference public spending per capita (model units, monthly), the fiscal counterpart of
# QLI_GDP_NORM. Set so that fiscal_driver ≈ economic_driver for an average city, which is
# what keeps the w = 1 baseline comparable with the w = 0 one:
#   QLI_SPEND_NORM = mean(spend_pc / gdp_pc) * QLI_GDP_NORM
# Measured at w = 0 over 2010-2040 on GOIANIA / MACAPA / CUIABA / ARACAJU: mean of the four
# city means of spend_pc/gdp_pc is 0.3342, so 0.3342 x 3.5 = 1.170. Cities are weighted
# equally rather than by municipality count, so Goiania's 15 municipalities do not set it
# alone. See model_defects.md §QLI.
QLI_SPEND_NORM = 1.170

# Write exactly like the list below
PROCESSING_ACPS = ["GOIANIA"]

# Selecting the starting year to build the Agents can be: 1991, 2000 or 2010
STARTING_DAY = datetime.date(2010, 1, 1)

# The Maximum running time (restrained by official data) is 30 years,
TOTAL_DAYS = (datetime.date(2040, 1, 1) - STARTING_DAY).days

# Select the possible ACPs (Population Concentration Areas) from the list below.
# Actually, they are URBAN CONCENTRATION AREAS FROM IBGE, 2022

"""
ABAETETUBA
ACAILANDIA
ALAGOINHAS
AMERICANA - SANTA BARBARA D'OESTE
ANAPOLIS
ANGRA DOS REIS
APUCARANA
ARACAJU
ARACATUBA
ARAGUAINA
ARAGUARI
ARAPIRACA
ARAPONGAS
ARARAQUARA
ARARAS
ARARUAMA
ATIBAIA
BACABAL
BAGE
BAIXADA SANTISTA
BARBACENA
BARREIRAS
BARRETOS
BAURU
BELEM
BELO HORIZONTE
BENTO GONCALVES
BIRIGUI
BLUMENAU
BOA VISTA
BOTUCATU
BRAGANCA
BRAGANCA PAULISTA
BRASILIA
BRUSQUE
CABO FRIO
CACHOEIRO DE ITAPEMIRIM
CAMETA
CAMPINA GRANDE
CAMPINAS
CAMPO GRANDE
CAMPOS DOS GOYTACAZES
CARAGUATATUBA - UBATUBA - SAO SEBASTIAO
CARUARU
CASCAVEL
CASTANHAL
CATALAO
CATANDUVA
CAXIAS
CAXIAS DO SUL
CHAPECO
CODO
COLATINA
CONSELHEIRO LAFAIETE
CRICIUMA
CUIABA
CURITIBA
DIVINOPOLIS
DOURADOS
EUNAPOLIS
FEIRA DE SANTANA
FLORIANOPOLIS
FORMOSA
FORTALEZA
FRANCA
GARANHUNS
GOIANIA
GOVERNADOR VALADARES
GUARAPARI
GUARAPUAVA
GUARATINGUETA
ILHEUS
IMPERATRIZ
INDAIATUBA
INTERNACIONAL DE CORUMBA
INTERNACIONAL DE FOZ DO IGUACU
INTERNACIONAL DE PEDRO JUAN CABALLERO
INTERNACIONAL DE SANT'ANA DO LIVRAMENTO
INTERNACIONAL DE URUGUAIANA
IPATINGA
ITABIRA
ITABUNA
ITAJAI - BALNEARIO CAMBORIU
ITAJUBA
ITAPETININGA
ITAPIPOCA
ITATIBA
ITU - SALTO
JARAGUA DO SUL
JAU
JEQUIE
JI-PARANA
JOAO PESSOA
JOINVILLE
JUAZEIRO DO NORTE
JUIZ DE FORA
JUNDIAI
LAGES
LAJEADO
LAVRAS
LIMEIRA
LINHARES
LONDRINA
MACAE - RIO DAS OSTRAS
MACAPA
MACEIO
MANAUS
MARABA
MARILIA
MARINGA
MOGI GUACU - MOGI MIRIM
MONTES CLAROS
MOSSORO
MURIAE
NATAL
NOVA FRIBURGO
OURINHOS
PALMAS
PARANAGUA
PARAUAPEBAS
PARINTINS
PARNAIBA
PASSO FUNDO
PASSOS
PATOS
PATOS DE MINAS
PAULO AFONSO
PELOTAS
PETROLINA
PETROPOLIS
PIRACICABA
POCOS DE CALDAS
PONTA GROSSA
PORTO ALEGRE
PORTO SEGURO
PORTO VELHO
POUSO ALEGRE
PRESIDENTE PRUDENTE
RECIFE
RESENDE
RIBEIRAO PRETO
RIO BRANCO
RIO CLARO
RIO DE JANEIRO
RIO GRANDE
RIO VERDE
RONDONOPOLIS
SALVADOR
SANTA CRUZ DO SUL
SANTA MARIA
SANTAREM
SAO BENTO DO SUL - RIO NEGRINHO
SAO CARLOS
SAO JOAO DEL REI
SAO JOSE DO RIO PRETO
SAO JOSE DOS CAMPOS
SAO LUIS
SAO MATEUS
SAO PAULO
SAO ROQUE - MAIRINQUE
SERTAOZINHO
SETE LAGOAS
SINOP
SOBRAL
SOROCABA
TAQUARA - PAROBE - IGREJINHA
TATUI
TEIXEIRA DE FREITAS
TEOFILO OTONI
TERESINA
TERESOPOLIS
TOLEDO
TRAMANDAI - OSORIO
TRES LAGOAS
TRES RIOS - PARAIBA DO SUL
TUBARAO - LAGUNA
UBA
UBERABA
UBERLANDIA
UMUARAMA
VARGINHA
VITORIA
VITORIA DA CONQUISTA
VITORIA DE SANTO ANTAO
VOLTA REDONDA - BARRA MANSA

"""

