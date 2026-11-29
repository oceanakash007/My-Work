"""A synthetic corpus large enough to make scale problems visible.

The bundled thirteen documents show that the system works. They cannot show
whether it *scales*, and a retrieval system that is fast on 158 chunks and
falls over on 50,000 is the ordinary case, not the exception. So the corpus
generator produces as many contracts, policies and reports as asked, from the
same templates as the bundled ones, with:

- **repeated boilerplate** -- every contract carries the identical liability,
  confidentiality and general-provisions clauses, so at 500 contracts the
  dedup index holds families of 500 and the diversity constraint actually
  has 500 copies to suppress;
- **distinct material terms** -- fees, term months, notice periods, governing
  law and the vendor's service line are drawn per document from ranges, so
  the corpus supports the same enumeration questions as the bundled one at
  scale ("which contracts have a notice period over 90 days?" has a
  computable answer);
- **filterable metadata** -- department, year, counterparty, tags, all
  varied, so that metadata pre-filtering is exercised on a population where
  post-filtering would visibly lose recall;
- **deterministic output** -- seeded, so the load-test numbers in
  OPERATIONS.md are reproducible.

A generated contract chunks to 17–18 children, a policy to 15, a report to 9
(measured with the default chunk settings; the test pins it). 50,000 chunks is
therefore about 3,100 documents, and ``dr synth --chunks 50000`` works the
mix out.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from docrag.logging_setup import get_logger

log = get_logger(__name__)

CHILDREN_PER_CONTRACT = 17  # measured: 17-18 children per generated contract, see tests
CHILDREN_PER_POLICY = 15  # measured
CHILDREN_PER_REPORT = 9  # measured

DEPARTMENTS = [
    "Procurement",
    "Legal",
    "Engineering",
    "Finance",
    "Security",
    "Operations",
    "People",
    "Marketing",
]
STATES = [
    "Delaware",
    "New York",
    "California",
    "Texas",
    "Washington",
    "Illinois",
    "Massachusetts",
    "England and Wales",
]
SERVICE_LINES = [
    "freight and warehousing services",
    "cloud infrastructure and managed hosting",
    "managed security monitoring",
    "contract staffing services",
    "data analytics platform licence",
    "outside counsel retainer",
    "building maintenance and cleaning",
    "payment processing services",
    "product design and research services",
    "telecommunications and connectivity",
    "recruitment process outsourcing",
    "print and fulfilment services",
    "fleet leasing and maintenance",
    "translation and localisation",
    "penetration testing and red-team services",
    "customer support outsourcing",
]
VENDOR_FIRST = [
    "Acme",
    "Borealis",
    "Cinder",
    "Dovetail",
    "Ember",
    "Fathom",
    "Granite",
    "Harbor",
    "Iris",
    "Juniper",
    "Kestrel",
    "Lumen",
    "Meridian",
    "Nimbus",
    "Orchard",
    "Pinnacle",
    "Quarry",
    "Riverbend",
    "Summit",
    "Tundra",
    "Umber",
    "Vantage",
    "Willow",
    "Xenon",
    "Yarrow",
    "Zephyr",
    "Aldrin",
    "Basalt",
    "Cobalt",
    "Delta",
    "Everest",
    "Falcon",
]
VENDOR_SECOND = [
    "Logistics",
    "Cloud",
    "Security",
    "Staffing",
    "Analytics",
    "Legal",
    "Facilities",
    "Payments",
    "Design",
    "Networks",
    "Talent",
    "Print",
    "Fleet",
    "Language",
    "Labs",
    "Support",
    "Systems",
    "Partners",
    "Group",
    "Holdings",
]


@dataclass(frozen=True)
class ContractTerms:
    vendor: str
    service_line: str
    effective: str
    term_months: int
    monthly_fee: int
    notice_days: int
    cure_days: int
    convenience: bool
    convenience_days: int
    auto_renew: bool
    renew_notice_days: int
    law: str
    liability_multiple: int
    uptime: str
    department: str
    year: int
    tags: tuple[str, ...]


def _terms(rng: random.Random, index: int) -> ContractTerms:
    vendor = f"{VENDOR_FIRST[index % len(VENDOR_FIRST)]} {VENDOR_SECOND[(index // len(VENDOR_FIRST)) % len(VENDOR_SECOND)]}"
    if index >= len(VENDOR_FIRST) * len(VENDOR_SECOND):
        vendor = f"{vendor} {index}"
    year = rng.choice([2021, 2022, 2023, 2024, 2025])
    month = rng.randint(1, 12)
    convenience = rng.random() < 0.55
    auto_renew = rng.random() < 0.6
    return ContractTerms(
        vendor=vendor,
        service_line=rng.choice(SERVICE_LINES),
        effective=f"{year}-{month:02d}-01",
        term_months=rng.choice([12, 24, 36, 48, 60]),
        monthly_fee=rng.choice([4_500, 8_000, 12_500, 18_000, 25_000, 32_000, 45_000, 60_000, 85_000]),
        notice_days=rng.choice([14, 30, 45, 60, 90, 120, 180]),
        cure_days=rng.choice([10, 15, 30]),
        convenience=convenience,
        convenience_days=rng.choice([30, 45, 60, 90, 120]) if convenience else 0,
        auto_renew=auto_renew,
        renew_notice_days=rng.choice([15, 30, 60, 90]) if auto_renew else 0,
        law=rng.choice(STATES),
        liability_multiple=rng.choice([6, 12, 12, 12, 24]),
        uptime=rng.choice(["99.5%", "99.9%", "99.95%", "99.99%"]),
        department=rng.choice(DEPARTMENTS),
        year=year,
        tags=tuple(
            sorted(
                rng.sample(["msa", "critical", "data-processor", "renewal-2026", "reviewed", "offshore"], k=2)
            )
        ),
    )


# The boilerplate is byte-identical across every generated contract. That is
# the point: it is what dedup must catch and what the diversity cap must
# hold back at scale.
BOILERPLATE_LIABILITY = """EXCEPT FOR BREACHES OF SECTION 9 (CONFIDENTIALITY) OR A PARTY'S INDEMNIFICATION
OBLIGATIONS, IN NO EVENT SHALL EITHER PARTY BE LIABLE TO THE OTHER FOR ANY
INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR PUNITIVE DAMAGES, INCLUDING LOST
PROFITS, LOSS OF DATA OR BUSINESS INTERRUPTION, HOWEVER CAUSED AND UNDER ANY
THEORY OF LIABILITY, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. THIS
LIMITATION APPLIES TO THE FULLEST EXTENT PERMITTED BY APPLICABLE LAW."""

BOILERPLATE_CONFIDENTIALITY = """Each party (the "Receiving Party") shall hold in confidence all non-public
information disclosed by the other party (the "Disclosing Party") that is
marked confidential or that a reasonable person would understand to be
confidential, and shall use such information only to perform its obligations
under this Agreement. The Receiving Party shall protect Confidential
Information with at least the same degree of care it uses for its own
confidential information, and no less than reasonable care. These obligations
survive for five years after termination, and indefinitely for trade secrets.
Confidential Information excludes information that is or becomes public
through no fault of the Receiving Party, was known to it before disclosure, or
is independently developed without reference to the Disclosing Party's
information."""

BOILERPLATE_GENERAL = """This Agreement constitutes the entire agreement between the parties on its
subject matter and supersedes all prior proposals, negotiations and
agreements, written or oral. No amendment is effective unless in writing and
signed by both parties. Neither party may assign this Agreement without the
other's prior written consent, except to a successor in a merger or sale of
substantially all its assets. If any provision is held unenforceable, the
remainder continues in effect. Notices must be in writing and delivered by
courier or certified mail to the addresses on the signature page. Waiver of
any breach is not a waiver of any other breach. This Agreement may be executed
in counterparts, each of which is an original."""

BOILERPLATE_SLA = """Vendor shall make the services available in accordance with the service
level targets in the applicable statement of work. Availability is measured
monthly and excludes scheduled maintenance announced at least 72 hours in
advance, force majeure events, and outages caused by Customer's own systems.
For each full percentage point by which monthly availability falls below the
target, Customer receives a service credit of 5% of that month's fees, up to a
maximum of 25% of monthly fees. Service credits are Customer's sole remedy for
availability shortfalls, except that three consecutive months below target is
a material breach."""


def contract_markdown(t: ContractTerms, doc_id: str) -> str:
    convenience = (
        f"Customer may terminate this Agreement for convenience, without cause and without liability, "
        f"on {t.convenience_days} days' written notice to {t.vendor}. {t.vendor} may not terminate for "
        "convenience during the Initial Term."
        if t.convenience
        else "Neither party may terminate this Agreement for convenience during the Initial Term."
    )
    renewal = (
        f"This Agreement renews automatically for successive twelve-month periods unless either party gives "
        f"notice of non-renewal at least {t.renew_notice_days} days before the end of the then-current term."
        if t.auto_renew
        else "This Agreement does not renew automatically. Any extension requires a written amendment signed by both parties."
    )
    return f"""---
doc_id: {doc_id}
title: Master Services Agreement — {t.vendor}
doc_type: contract
department: {t.department}
author: Legal
counterparty: {t.vendor}
effective_date: {t.effective}
year: {t.year}
tags: [{", ".join(t.tags)}]
---

# Master Services Agreement

This Master Services Agreement (the "Agreement") is entered into as of {t.effective} between
Meridian Systems, Inc. ("Customer") and {t.vendor} ("Vendor").

## 1. Services

Vendor shall provide {t.service_line} as described in one or more statements of work
executed under this Agreement. Each statement of work is incorporated by reference. Vendor shall
perform the services in a professional and workmanlike manner consistent with industry standards,
using personnel with appropriate skill and experience.

## 2. Term

The initial term of this Agreement is {t.term_months} months from the Effective Date (the "Initial
Term"). {renewal}

## 3. Fees and Payment

Customer shall pay Vendor a monthly fee of ${t.monthly_fee:,} for the services, invoiced monthly in
arrears. Invoices are due within 30 days of receipt. Late payments accrue interest at one percent per
month or the maximum rate permitted by law, whichever is lower. Fees exclude applicable taxes, which
Customer shall pay unless it provides a valid exemption certificate.

## 4. Termination

Either party may terminate this Agreement for material breach if the breach is not cured within
{t.cure_days} days after written notice describing the breach. {convenience} Termination for breach
requires {t.notice_days} days' written notice specifying the grounds. On any termination, Customer
shall pay for services rendered through the termination date, and Vendor shall return or destroy
Customer data within thirty days and certify that it has done so.

## 5. Service Levels

{BOILERPLATE_SLA}

Vendor commits to monthly availability of at least {t.uptime} for production services.

## 9. Confidentiality

{BOILERPLATE_CONFIDENTIALITY}

## 11. Governing Law

This Agreement is governed by the laws of {t.law}, without regard to its conflict of laws
principles. The parties submit to the exclusive jurisdiction of the courts located in {t.law} for any
dispute arising out of this Agreement.

## 12. Limitation of Liability

{BOILERPLATE_LIABILITY}

EACH PARTY'S TOTAL CUMULATIVE LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED THE FEES PAID OR
PAYABLE BY CUSTOMER TO {t.vendor.upper()} IN THE {t.liability_multiple} MONTHS PRECEDING THE EVENT GIVING
RISE TO THE CLAIM.

## 13. General Provisions

{BOILERPLATE_GENERAL}
"""


POLICY_TOPICS = [
    ("Access Control", "access to production systems", "Security"),
    ("Data Retention", "retention and deletion of business records", "Legal"),
    ("Vendor Management", "onboarding and review of third-party vendors", "Procurement"),
    ("Expense Reimbursement", "employee expense claims", "Finance"),
    ("Incident Response", "handling of security incidents", "Security"),
    ("Remote Work", "working from locations other than a company office", "People"),
    ("Change Management", "changes to production systems", "Engineering"),
    ("Records Classification", "labelling of documents by sensitivity", "Legal"),
]


def policy_markdown(rng: random.Random, index: int, doc_id: str) -> str:
    name, scope, dept = POLICY_TOPICS[index % len(POLICY_TOPICS)]
    version = index // len(POLICY_TOPICS) + 1
    year = rng.choice([2022, 2023, 2024, 2025])
    review_days = rng.choice([90, 180, 365])
    threshold = rng.choice([10_000, 25_000, 50_000, 100_000])
    sections = []
    for i in range(1, 8):
        sections.append(
            f"## {i}. Requirement {i}\n\n"
            f"Requirement {i} of the {name} policy (version {version}) applies to {scope}. "
            f"Owners must review this requirement every {review_days} days and record the review in the "
            f"compliance register. Exceptions require written approval from the {dept} lead and expire after "
            f"{rng.choice([30, 60, 90])} days. Spending or risk above ${threshold:,} under this requirement must be "
            f"escalated to the {dept} committee before approval. Evidence of compliance is retained for "
            f"{rng.choice([3, 5, 7])} years.\n"
        )
    return f"""---
doc_id: {doc_id}
title: {name} Policy v{version}
doc_type: policy
department: {dept}
author: {dept} Team
effective_date: {year}-01-15
year: {year}
tags: [policy, {dept.lower()}]
---

# {name} Policy

This policy governs {scope} at Meridian Systems. It is reviewed every {review_days} days.

{chr(10).join(sections)}
"""


def report_markdown(rng: random.Random, index: int, doc_id: str) -> str:
    del index  # reports are not templated by index; the signature matches the other generators
    year = rng.choice([2023, 2024, 2025])
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    dept = rng.choice(DEPARTMENTS)
    vendors = rng.sample(VENDOR_FIRST, k=4)
    lines = []
    for i, v in enumerate(vendors, start=1):
        spend = rng.randint(50, 900) * 1000
        change = rng.randint(-30, 40)
        lines.append(
            f"## {i}. {v}\n\nSpend with {v} in {quarter} {year} was ${spend:,}, a change of {change:+d}% on the prior "
            f"quarter. {rng.choice(['Contract renewal is due within six months.', 'No renewal action is due this year.', 'A rate reduction of 8% was negotiated.', 'Two service credits were claimed for availability shortfalls.'])} "
            f"The {dept} team rates the relationship {rng.choice(['green', 'amber', 'red'])}.\n"
        )
    return f"""---
doc_id: {doc_id}
title: {dept} Vendor Spend Report {quarter} {year}
doc_type: report
department: {dept}
author: {dept} Analytics
effective_date: {year}-{ {"Q1": "03", "Q2": "06", "Q3": "09", "Q4": "12"}[quarter] }-30
year: {year}
tags: [report, spend]
---

# {dept} Vendor Spend Report — {quarter} {year}

This report summarises spend with the {dept} department's principal vendors for {quarter} {year}.

{chr(10).join(lines)}
"""


@dataclass
class SynthPlan:
    contracts: int
    policies: int
    reports: int

    @property
    def documents(self) -> int:
        return self.contracts + self.policies + self.reports

    @property
    def estimated_children(self) -> int:
        return (
            self.contracts * CHILDREN_PER_CONTRACT
            + self.policies * CHILDREN_PER_POLICY
            + self.reports * CHILDREN_PER_REPORT
        )


def plan_for_chunks(target_chunks: int) -> SynthPlan:
    """Roughly 80% contracts, 12% policies, 8% reports by document count."""
    per_hundred = 80 * CHILDREN_PER_CONTRACT + 12 * CHILDREN_PER_POLICY + 8 * CHILDREN_PER_REPORT
    hundreds = max(1, -(-target_chunks // per_hundred))  # ceil
    return SynthPlan(contracts=80 * hundreds, policies=12 * hundreds, reports=8 * hundreds)


def generate(directory: Path, plan: SynthPlan, seed: int = 7) -> int:
    """Write the corpus; returns the number of files written. Deterministic for a seed."""
    rng = random.Random(seed)
    directory.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(plan.contracts):
        doc_id = f"synth-contract-{i:05d}"
        (directory / f"{doc_id}.md").write_text(contract_markdown(_terms(rng, i), doc_id), encoding="utf-8")
        written += 1
    for i in range(plan.policies):
        doc_id = f"synth-policy-{i:05d}"
        (directory / f"{doc_id}.md").write_text(policy_markdown(rng, i, doc_id), encoding="utf-8")
        written += 1
    for i in range(plan.reports):
        doc_id = f"synth-report-{i:05d}"
        (directory / f"{doc_id}.md").write_text(report_markdown(rng, i, doc_id), encoding="utf-8")
        written += 1
    log.info(
        "synthetic_corpus_written",
        directory=str(directory),
        files=written,
        estimated_children=plan.estimated_children,
    )
    return written
