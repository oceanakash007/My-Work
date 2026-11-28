# FDE Projects (Forward-Deployed Engineering)

Production-style backend services for real operational problems across retail, healthcare, logistics, energy, finance, the public sector and infrastructure. Each one is a **FastAPI + Pydantic v2** microservice with a reproducible synthetic-data generator and domain logic grounded in the relevant standards (FAO-56, EPA AQI, FLSA, ISO/TS 15066, IWA water balance and others).

**60 projects.** Every project folder has its own README with setup and usage.

**Run any project:** `cd NN-project && pip install -r requirements.txt && python dataset_generator.py && uvicorn app:app --reload`. Datasets are generated locally and are not stored in the repo.

| # | Project | What it does |
|---|---|---|
| 01 | [Grocery Budgeting & Receipt Parsing Assistant (Enterprise Edition)](01-grocery-budget-engine/) | A high-performance FastAPI + Pydantic v2 microservice backend for a "scan as you shop" budgeting application. |
| 02 | [Bluetooth Device Volume Fatigue Utility](02-bluetooth-volume-utility/) | A backend that works out what volume to set when a Bluetooth accessory connects. |
| 03 | [Visual Pill Recognition & Medication Adherence Verification Platform](03-medication-adherence-platform/) | A FastAPI + Pydantic v2 gateway. |
| 04 | [Automated Lease Document Parsing & Notification Management Pipeline](04-lease-oversight-pipeline/) | This engine watches every corporate lease for notice deadlines. |
| 05 | [Physical Asset Tracking Core](05-asset-tracking-core/) | A mobile-first custody service for expensive field equipment: survey instruments, cinema cameras, workstations, drones, and test and measurement gear. |
| 06 | [Geofenced Workplace Reservation & Automatic Release Architecture](06-workplace-reservation-release/) | People book meeting rooms and then don't show up. |
| 07 | [Urban Food Surplus Redistribution Marketplace](07-food-surplus-marketplace/) | A hyper-local B2B2C marketplace backend. |
| 08 | [Deadhead-Reduction Logistics Network](08-freight-deadhead-network/) | A backend for a peer-to-peer freight network of independent owner-operators. |
| 09 | [Household Utility Bill Anomaly & Leak Detector](09-utility-bill-anomaly-detector/) | A FastAPI + Pydantic v2 microservice for smart electricity, water and gas meters. |
| 10 | [Subscription Leak Tracker](10-subscription-leak-tracker/) | A FastAPI + Pydantic v2 microservice that turns raw bank and card transactions into a clean subscription inventory. |
| 11 | [Smart Parking Availability & Dynamic Pricing](11-smart-parking-pricing/) | A FastAPI + Pydantic v2 microservice behind a city parking app. |
| 12 | [Pantry Expiry & Meal Planner](12-pantry-expiry-meal-planner/) | A FastAPI + Pydantic v2 microservice that cuts household food waste. |
| 13 | [Invoice Three-Way Match & Fraud Screening](13-invoice-three-way-match/) | An accounts-payable control service built on FastAPI + Pydantic v2. |
| 14 | [Field Service Technician Dispatch & SLA](14-field-service-dispatch/) | A FastAPI + Pydantic v2 dispatch engine for field-service operations covering HVAC, elevators, POS terminals, fibre and standby generators. |
| 15 | [Retail Stockout Risk & Replenishment](15-retail-replenishment/) | A FastAPI + Pydantic v2 replenishment engine for grocery and convenience retail. |
| 16 | [Employee Expense Policy Compliance](16-expense-policy-compliance/) | A FastAPI + Pydantic v2 rule engine that audits employee expense reports against a travel and expense (T&E) policy before reimbursement. |
| 17 | [Fleet Predictive Maintenance](17-fleet-predictive-maintenance/) | A FastAPI + Pydantic v2 service for mixed commercial fleets: Class 8 tractors, Class 6 box trucks, cargo vans, refuse trucks and transit buses. |
| 18 | [Precision Irrigation Scheduling (FAO-56)](18-precision-irrigation/) | A FastAPI + Pydantic v2 irrigation scheduler built on FAO Irrigation and Drainage Paper 56 (Allen, Pereira, Raes and Smith, 1998). |
| 19 | [Livestock Health & Heat Detection](19-livestock-health-heat/) | A FastAPI + Pydantic v2 service for a dairy herd fitted with sensors: |
| 20 | [Community P2P Solar Energy Trading](20-p2p-solar-energy-trading/) | A FastAPI + Pydantic v2 day-ahead peer-to-peer energy market for a solar community behind one distribution transformer. |
| 21 | [Smart Waste Bin Fill Prediction & Routing](21-smart-waste-routing/) | A FastAPI + Pydantic v2 service that replaces fixed weekly collection rounds with demand-driven routes. |
| 22 | [Urban Air Quality (EPA AQI) Exposure Alerts](22-air-quality-exposure/) | A FastAPI + Pydantic v2 service that turns a dense network of low-cost PM sensors, anchored by a few regulatory reference monitors, into: |
| 23 | [Pharma Cold-Chain Excursion Monitoring (MKT)](23-cold-chain-mkt/) | A FastAPI + Pydantic v2 service that reviews temperature data-logger records from pharmaceutical shipments and proposes a disposition in line with Good Distribution Practice (EU GDP Guidelines 2013/C 343/01, WHO TRS 961 Annex 9) and USP… |
| 24 | [Emergency Department Triage & Bed Flow](24-ed-triage-bed-flow/) | A FastAPI + Pydantic v2 decision-support service for the front door of an emergency department. |
| 25 | [Clinical Trial Patient Matching](25-clinical-trial-matching/) | A FastAPI + Pydantic v2 prescreening engine for clinical research recruitment. |
| 26 | [P&C Insurance Claims Triage](26-insurance-claims-triage/) | A FastAPI + Pydantic v2 first-notice-of-loss (FNOL) triage engine for personal auto and HO-3 homeowners business. |
| 27 | [Consumer Loan & Mortgage Underwriting](27-loan-underwriting/) | A FastAPI + Pydantic v2 underwriting and pricing engine for a four-program consumer lending shop: 30-year and 15-year first-lien fixed-rate mortgages, an auto loan secured by the vehicle, and an unsecured personal installment loan. |
| 28 | [Restaurant Kitchen Order Orchestration](28-kitchen-display-orders/) | A FastAPI + Pydantic v2 kitchen display system (KDS) and expediting engine for a single-kitchen, multi-channel restaurant: dine-in courses, pickup quotes and third-party delivery hand-offs all fed from one make line. |
| 29 | [Hospital Blood Bank Inventory & Crossmatch](29-blood-bank-inventory/) | A FastAPI + Pydantic v2 transfusion-service engine over an inventory of red cells, apheresis platelets, plasma and cryoprecipitate. |
| 30 | [Airline Disruption Re-accommodation](30-airline-reaccommodation/) | A FastAPI + Pydantic v2 engine for an airline's irregular-operations (IRROPS) day. |
| 31 | [Bus Arrival Prediction & Headway Control](31-transit-headway-control/) | A FastAPI + Pydantic v2 real-time control engine for frequent bus service. |
| 32 | [EV Charging Load Management](32-ev-charging-load-mgmt/) | A FastAPI + Pydantic v2 smart-charging controller for a workplace car park and a fleet depot that share one utility service. |
| 33 | [Payroll Calculation & Multi-State Withholding](33-payroll-withholding/) | A FastAPI + Pydantic v2 gross-to-net payroll engine for a multi-state employer. |
| 34 | [Card Chargeback Dispute Lifecycle](34-chargeback-disputes/) | A FastAPI + Pydantic v2 decision engine for a card-accepting merchant's open chargeback inventory. |
| 35 | [Tax-Loss Harvesting & Wash-Sale Compliance](35-tax-loss-harvesting/) | A FastAPI + Pydantic v2 engine that values every open tax lot in a household's brokerage accounts, decides which unrealised losses may legally be harvested, and builds a trade plan to a loss target without tripping the wash-sale rule. |
| 36 | [Operating Room Scheduling & Turnover](36-or-scheduling/) | A FastAPI + Pydantic v2 perioperative scheduling engine. |
| 37 | [Medication Safety: Renal Dosing & Interaction Screening](37-medication-safety-dosing/) | A FastAPI + Pydantic v2 prescribing-safety engine for inpatient pharmacy. |
| 38 | [Container Terminal Yard Planning & Crane Sequencing](38-container-terminal-yard/) | A FastAPI + Pydantic v2 service for the landside half of a container terminal. |
| 39 | [Drone Delivery Flight Planning](39-drone-delivery-planning/) | A FastAPI + Pydantic v2 flight-planning engine for a small unmanned aircraft parcel network: six launch sites, a mixed multirotor and hybrid VTOL fleet, a modelled airspace with no-fly polygons and temporary flight restrictions, an… |
| 40 | [Wind Farm Performance & Curtailment](40-wind-farm-performance/) | A FastAPI + Pydantic v2 engine for a 72-turbine onshore wind farm. |
| 41 | [Water Loss & District Metered Area Balance](41-water-loss-dma/) | A FastAPI + Pydantic v2 engine for district metered area (DMA) water balance, leakage analysis and active leakage control planning. |
| 42 | [Factory OEE & Changeover Sequencing](42-factory-oee-scheduling/) | A FastAPI + Pydantic v2 service for a multi-line packaged-goods plant. |
| 43 | [Corporate GHG Accounting & Target Tracking](43-ghg-carbon-accounting/) | A FastAPI + Pydantic v2 greenhouse-gas inventory and science-based-target engine for a fictional multinational with twelve sites in eight countries. |
| 44 | [Building Permit Zoning & Plan Review](44-building-permit-zoning/) | A FastAPI + Pydantic v2 plan-review service for a fictional municipality's building department. |
| 45 | [Property Assessment Equity & Appeals](45-property-assessment-equity/) | A FastAPI + Pydantic v2 service for a fictional county assessor's office. |
| 46 | [Election Precinct Resourcing & Queue Modelling](46-election-precinct-resourcing/) | A FastAPI + Pydantic v2 service for a fictional county election office. |
| 47 | [Cloud Cost Anomaly Detection & Rightsizing](47-cloud-cost-rightsizing/) | A FastAPI + Pydantic v2 FinOps service over a vendor-neutral, multi-account cloud estate: 500 resources across 9 accounts and 6 regions, with 30 days of daily cost and utilisation telemetry. |
| 48 | [SLO Error Budgets & Incident Escalation](48-slo-error-budget/) | A FastAPI + Pydantic v2 reliability service over a synthetic platform: 500 service-level objectives across 60 services, 12 teams, 8 critical user journeys and 180 on-call engineers. |
| 49 | [Post-Quantum Cryptography Migration & Crypto-Agility](49-pqc-migration/) | A FastAPI + Pydantic v2 service over a cryptographic inventory: 4,000 keys, certificates and protocol endpoints across 400 systems, a 42-algorithm catalogue spanning classical and post-quantum standards, 36 hardware security modules and… |
| 50 | [LLM Inference Serving Capacity & GPU Fleet Economics](50-llm-inference-capacity/) | A FastAPI + Pydantic v2 service over a model-serving fleet: 3,000 deployments of 28 model architectures — half a billion to 671 billion parameters, dense and mixture-of-experts — across 12 accelerator types, each deployment with its own… |
| 51 | [Differential Privacy Budget & Federated Learning Accounting](51-privacy-budget-accounting/) | A FastAPI + Pydantic v2 service over a privacy ledger: 4,500 releases drawn from 220 source datasets by 48 analysts through 16 mechanisms, with 36 federated training jobs behind them. |
| 52 | [Satellite Constellation Link Budgets, Interference Coordination & Pass Scheduling](52-satellite-link-spectrum/) | A FastAPI + Pydantic v2 service over a week of network operations: 5,000 planned contacts between 520 spacecraft and 48 ground stations across 7 frequency bands and 16 DVB-S2X modulation and coding schemes, with 3,893 interference… |
| 53 | [Clinical Laboratory Analytical Quality, QC Design & Measurement Uncertainty](53-lab-quality-sigma/) | A FastAPI + Pydantic v2 service over a pathology network's analytical performance: 3,600 measurement procedures -- one measurand on one analyser -- across 36 measurands, 300 analysers and 10 laboratories, with 225,002 internal control… |
| 54 | [Maritime Decarbonisation Compliance: IMO Carbon Intensity, FuelEU Maritime & EU ETS](54-maritime-decarbonisation/) | A FastAPI + Pydantic v2 service over a reporting year of fleet operations: 5,000 voyages by 320 ships of 10 types, burning 14 marine fuels between 44 ports. |
| 55 | [Airport Slot Coordination: Declared Capacity, Historic Precedence & Seasonal Allocation](55-airport-slot-coordination/) | A FastAPI + Pydantic v2 service over one season's slot filing at 24 Level 3 coordinated airports: 7,000 requests from 90 carriers, flying 32 aircraft types, covering 848,000 dated slots, against declared capacities expressed as rolling… |
| 56 | [Airside Capacity: Wake Turbulence Separation, Departure Sequencing & Stand Allocation](56-airside-wake-sequencing/) | A FastAPI + Pydantic v2 service over one operational day of airside planning at six European hubs: 6,500 movements on 23 real runways, flown by 38 real ICAO aircraft types, against the RECAT-EU wake turbulence scheme, the radar minima,… |
| 57 | [Electricity Imbalance Settlement: Balancing Actions, the Single Price Stack & Party Cashflows](57-imbalance-settlement/) | A FastAPI + Pydantic v2 service over one week of balancing-mechanism activity on a Great Britain-style electricity market: 6,500 bid-offer acceptances issued to 280 balancing mechanism units owned by 40 parties across 336 half-hour… |
| 58 | [Water Network Leakage: the IWA Water Balance, District Night Flow & an Economic Reduction Programme](58-water-leakage/) | A FastAPI + Pydantic v2 service over twenty-six days of night-flow logging across 250 district metered areas: 6,500 zone-days, each carrying the inlet meter's night window, the day's pressure, the day's billed and unbilled consumption… |
| 59 | [Customs Tariff: Valuation, Rules of Origin, Tariff-Rate Quotas & Duty Assessment](59-customs-tariff/) | A FastAPI + Pydantic v2 service over six months of import declarations into a European-style customs territory: 6,500 entries from 380 importers buying from 320 suppliers in 26 origins, against a tariff of 28 commodity codes, eight… |
| 60 | [Collaborative Robot Cell Safety: ISO/TS 15066 Contact Limits, Separation Monitoring & Performance Levels](60-cobot-cell-safety/) | A FastAPI + Pydantic v2 service over a validation campaign across 120 collaborative robot cells: 6,500 motion segments on 26 cobot models in current production, each assessed against the biomechanical limits of the 29 body areas of… |

See [TOPICS.md](TOPICS.md) for the one-line topic list.
