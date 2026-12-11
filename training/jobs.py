"""Synthetic job-posting and store-listing text: the structured, field-heavy text of job
boards, careers pages and store locators, where the parser otherwise bleeds template labels,
store numbers and brand names into address components and mistakes lists, counts and
hospital unit names for addresses.

JobText(split).example() returns (text, tags) in the dataset's tag format (one character per
text character: "." outside, a letter per label, upper case at the start of a component):

  * an address with template noise around it, all outside: field labels before it
    ("Work Location:", "Job Schedule Full time Locations"), store numbers and city codes
    ("6082 - Bristol -", "Store #1234 -", "Brand #5331"), brand names after it, field labels
    after it ("Schedule: Days", "Benefits include"), "(On-site)";
  * coded site strings: country-region-city-site code ~ street ~ building
    ("US-CA-GOLETA-H01 ~ 6380 Hollister Ave ~ BLDG H01", "USA-PA-Warrington-1661 S. Easton Rd");
  * a city and region named in prose ("a travel nursing job in Nashville, Tennessee"), tagged
    city and region only;
  * negatives, all outside: template field runs, comma and bullet lists, counts and money,
    hospital unit names; a lone place name in such text is left outside too (a location
    needs at least two components).

JobText(split).page_pieces() returns a job posting as [(text, tags)] pieces for training/pages.py.
Addresses come from the dataset's US rows (train or test split), so test text shares no
address with training.
"""

import glob
import os
import random
import re

import pyarrow.parquet as pq

from negatives import synthetic_phone

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATASET = os.environ.get("ADDRESSPARSER_DATA", os.path.join(ROOT, "data", "dataset-v6"))
LABEL_CHARS = {"name": "a", "house_number": "b", "street": "c", "unit": "d", "district": "e", "city": "f",
               "region": "g", "postcode": "h", "country": "i", "phone": "j"}
CHAR_LABEL = {v: k for k, v in LABEL_CHARS.items()}

STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}
STATE_ABBR = {v.casefold(): k for k, v in STATES.items()}

LOCATION_LEADS = ["Location:", "Location", "Locations", "Locations:", "Work Location:", "Work Location",
                  "Position Location:", "Job Location:", "Job Location", "Primary Location:", "Office Location:",
                  "Worksite:", "Work Site:", "Address:", "Facility Address:", "Store Address:", "Site:",
                  "Location Address:", "Branch:", "Workplace:", "Reporting Location:"]
FIELDS = [  # template field labels and values seen around addresses
    ("Job Schedule", ["Full time", "Part time", "Full-Time", "Per Diem", "PRN", "Temporary"]),
    ("Schedule:", ["Days", "Nights", "Part Time", "Full Time", "M-F", "Mon-Fri 8-5", "Rotating", "Weekends"]),
    ("Work Schedule:", ["M-F", "Monday - Friday", "4x10s", "Days", "Variable"]),
    ("Shift:", ["Day", "Night", "Evening", "1st", "2nd", "3rd", "Days/Nights", "12-Hour Shifts"]),
    ("Job Type:", ["Full-time", "Part-time", "Contract", "Seasonal", "Internship"]),
    ("Employment Type:", ["Full time", "Part time", "Regular", "Temporary"]),
    ("Job Category", ["Driver", "Retail", "Nursing", "Engineering", "Warehouse", "Sales", "Customer Service"]),
    ("Job Category:", ["Driver", "Retail", "Nursing", "Engineering", "Warehouse", "Administrative"]),
    ("Department:", ["Operations", "Pharmacy", "Logistics", "Finance", "Human Resources", "IT"]),
    ("Position Type:", ["Regular", "Temporary", "Contract", "Full Time"]),
    ("Role Type", ["Regular", "Temporary", "Contingent"]),
    ("Travel:", ["None", "Up to 25%", "10%", "Minimal"]),
    ("Remote:", ["No", "Hybrid", "On-site"]),
    ("Workplace type:", ["On-site", "Hybrid", "Remote"]),
    ("Specialty:", ["Pediatric Behavioral Health", "Med Surg", "ICU", "Oncology", "Telemetry", "Labor and Delivery"]),
    ("Discipline:", ["RN", "LPN", "CNA", "Allied Health", "Therapy"]),
    ("Pay:", ["$22/hr", "$18.50 - $24.00 per hour", "$65,000 - $80,000 a year", "Competitive"]),
    ("Salary", ["$65,000", "$52,000 - $61,000", "Competitive", "DOE"]),
    ("Openings:", ["1", "2", "3", "5"]),
    ("Number of Openings", ["1", "2", "4"]),
    ("Application Deadline", ["12/18/2026", "01/05/2027", "Open until filled"]),
    ("Posted:", ["2 days ago", "30+ days ago", "Today", "11/02/2026"]),
    ("Date Posted:", ["11/30/2026", "2026-12-01", "Dec 1, 2026"]),
    ("Req ID:", None), ("Requisition ID:", None), ("Job ID:", None), ("Job Identification", None),
    ("Job Number:", None), ("Reference:", None),
]
AFTER_FIELDS = ["Benefits include", "Benefits include...", "Responsibilities include", "Responsibilities:",
                "Requirements:", "Qualifications:", "Apply now", "Apply Now", "Job Description", "Overview",
                "Position Summary", "About the Role", "What you'll do", "Description", "Summary:", "Duties:",
                "Who we are", "Why join us?", "Essential Functions", "Compensation:", "Perks:"]
WORK_MODES = ["(On-site)", "(Onsite)", "(Hybrid)", "(Remote)", "- On-site", "| Hybrid", "(In person)"]
SECTION_HEADS = ["Job Info", "Job Details", "Position Overview", "Job Description & Requirements",
                 "Position Role Type", "Job Summary", "Details", "Job Information", "Overview"]
BRAND_WORDS = ["Supercenter", "Neighborhood Market", "Auto", "Motors", "Toyota", "Honda", "Ford", "Chevrolet",
               "Nissan", "Pharmacy", "Distribution Center", "Fulfillment Center", "Warehouse", "Market",
               "Grocery", "Express", "Outlet", "Superstore", "Home Center", "Travel Center"]
HOTEL_WORDS = ["Embassy Suites", "Hampton Inn", "Inn & Suites", "Marriott", "Courtyard", "Holiday Inn Express",
               "Residence Inn", "Hilton Garden Inn", "Comfort Inn", "Fairfield Inn"]
SITE_WORDS = ["BLDG", "Bldg", "Building", "BLD", "Bldg.", "Suite", "Ste"]

ROLES = ["line cook", "prep cook", "dishwasher", "cashier", "server", "host", "busser", "barista", "driver",
         "stocker", "picker", "packer", "forklift operator", "nurse", "medical assistant", "receptionist",
         "pharmacy technician", "store manager", "sales associate", "warehouse associate", "delivery driver",
         "custodian", "security officer", "maintenance technician", "electrician", "welder", "machinist",
         "software engineer", "data analyst", "product designer", "teacher", "paraprofessional", "tutor"]
BENEFITS = ["medical", "dental", "vision", "paid time off", "retirement benefits", "401(k) match", "life insurance",
            "tuition reimbursement", "employee discount", "paid holidays", "sick leave", "parental leave",
            "flexible spending account", "short-term disability", "long-term disability", "wellness program",
            "Paid orientation", "Insurance package available", "Flexible Schedule", "Travel Reimbursement",
            "Weekly pay", "Sign-on bonus", "Overtime available", "Free parking", "Referral bonus",
            "Continuing education", "Uniform allowance", "Daily pay"]
SKILLS = ["user flows", "journey maps", "information architecture", "wireframes", "prototypes", "usability testing",
          "account creation and access", "identity verification", "address change transactions", "updates",
          "diagnostic testing", "drug development solutions", "data entry", "inventory control", "customer service",
          "cash handling", "food preparation", "sanitation", "scheduling", "documentation", "patient care",
          "medication administration", "vital signs", "care plans", "quality assurance", "safety compliance",
          "budgeting", "forecasting", "vendor management", "stakeholder communication", "root cause analysis"]
SETTINGS = ["Outpatient clinic setting", "All ages patient population", "Collaborative health team",
            "Fast-paced environment", "Level I Trauma Center", "Magnet-designated hospital", "Day shift",
            "Night shift", "shift", "Teaching hospital", "Rural community", "Small team", "Supportive leadership",
            "Climate-controlled warehouse", "Growth opportunities", "Team-oriented culture"]
UNITS = ["Medical Surgical", "Med Surg", "Oncology", "Telemetry", "Cardiac", "Orthopedics", "Neuro",
         "Pediatrics", "Mother Baby", "Behavioral Health", "Step Down", "Rehab", "Surgical Trauma",
         "Progressive Care", "Cardiovascular", "Labor and Delivery"]
UNIT_CODES = [("ICU", "Intensive Care Unit"), ("PCU", "Progressive Care Unit"), ("CVICU", "Cardiovascular ICU"),
              ("NICU", "Neonatal Intensive Care Unit"), ("PICU", "Pediatric Intensive Care Unit"),
              ("ED", "Emergency Department"), ("OR", "Operating Room"), ("PACU", "Post Anesthesia Care Unit"),
              ("L&D", "Labor and Delivery"), ("MICU", "Medical Intensive Care Unit"), ("TCU", "Transitional Care Unit")]
CERTS = ["Certified Nurse Aide (CNA)", "Registered Nurse (RN)", "Licensed Practical Nurse (LPN)",
         "Basic Life Support (BLS)", "commercial driver's license (CDL)", "Pharmacy Technician license",
         "teaching certificate", "ACLS certification"]
ORGS = ["U.S. Customs and Border Protection", "the Department of Veterans Affairs", "our health system",
        "the company", "our network", "the district", "the agency", "our team", "the organization"]
COUNT_NOUNS = ["employees", "team members", "cities", "locations", "stores", "patients", "students", "scholars",
               "customers", "brands and retail clients", "countries", "hospitals", "clinics", "members",
               "partners", "communities", "deliveries a day", "beds"]
PROSE_LEADS = [  # "... in {City}, {State}"
    "a travel nursing job in", "join their clinic location in", "an exciting opportunity in",
    "Flexible Scheduling in", "Outpatient Clinic in", "is hiring in", "now hiring in", "a new position in",
    "our growing team in", "a full-time role based in", "a contract assignment in", "Home Health Aide jobs in",
    "Travel RN needed in", "a leading hospital in", "an elementary school in", "a warehouse role in",
    "relocation assistance to", "work from our office in", "a 13-week assignment in", "Physical Therapist in",
    "School Psychologist within the vibrant", "positions available throughout", "Hiring immediately in",
    "the beautiful", "located in", "based in", "near",
]
PROSE_TAILS = ["", "", "", " area", " metro area", ".", "!", " and surrounding areas", " region", ",",
               " - apply today", " (relocation available)", " area hospitals"]
COMPASS = ["W", "E", "N", "S", "West", "East", "North", "South", "NW", "SE"]


def spans_of(tags):
    """[(start, end, label char)] from a tag string."""
    out, i = [], 0
    while i < len(tags):
        c = tags[i]
        if c == ".":
            i += 1
            continue
        lab, j = c.lower(), i + 1
        while j < len(tags) and tags[j] == lab:
            j += 1
        out.append((i, j, lab))
        i = j
    return out


GOOD_CITY = re.compile(r"^[A-Za-z][A-Za-z .'-]{2,}$")
GOOD_PC = re.compile(r"^\d{5}(-\d{4})?$")


def clean_us(comps):
    """Keep rows that look like ordinary US addresses (the OA data has some junk)."""
    city, street, region, pc = comps.get("city"), comps.get("street"), comps.get("region"), comps.get("postcode")
    if not city or not street or not GOOD_CITY.match(city) or len(city) > 30:
        return False
    if "null" in street.casefold() or "#" in street or len(street) > 40 or not re.search(r"[A-Za-z]{2}", street):
        return False
    if region and region.upper() not in STATES and region.casefold() not in STATE_ABBR:
        return False
    if pc and not GOOD_PC.match(pc):
        return False
    return True


def load_us(split, limit):
    """US address rows as {label: value} plus the rendered (text, tags) pair."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATASET, split, "*.parquet"))):
        t = pq.read_table(f, columns=["text", "tags", "country", "source"]).to_pydict()
        for text, tags, cc, src in zip(t["text"], t["tags"], t["country"], t["source"]):
            if cc != "US" or src == "negative" or src.endswith("+context") or "\n" in text:
                continue
            comps = {}
            for a, b, lab in spans_of(tags):
                comps.setdefault(CHAR_LABEL[lab], text[a:b])
            if not clean_us(comps):
                continue
            out.append((comps, text, tags))
            if len(out) >= limit:
                return out
    return out


class Builder:
    """Accumulates (text, tags) piece by piece."""

    def __init__(self):
        self.text, self.tags = [], []

    def out(self, s):
        if s:
            self.text.append(s)
            self.tags.append("." * len(s))
        return self

    def comp(self, s, label):
        if s:
            c = LABEL_CHARS[label]
            self.text.append(s)
            self.tags.append(c.upper() + c * (len(s) - 1))
        return self

    def raw(self, text, tags):
        self.text.append(text)
        self.tags.append(tags)
        return self

    def get(self):
        return "".join(self.text), "".join(self.tags)


class JobText:
    def __init__(self, split="train", seed=0, n_addresses=None, names=None):
        self.rng = random.Random(seed)
        dsplit = "train" if split == "train" else "test"
        self.us = load_us(dsplit, n_addresses or (60_000 if split == "train" else 5_000))
        self.names = names or []
        # held-out vocabulary halves would starve the lists; test text differs by address and combination

    # ------------------------------------------------------------------ small pieces
    def _num(self, lo=1, hi=99999):
        return str(self.rng.randrange(lo, hi))

    def _city_state(self):
        """A city and a state (abbreviation or name) from a real US row."""
        rng = self.rng
        for _ in range(20):
            comps, _, _ = rng.choice(self.us)
            city, region = comps.get("city"), comps.get("region")
            if not city or not region:
                continue
            ab = region.upper() if region.upper() in STATES else STATE_ABBR.get(region.casefold())
            if not ab:
                continue
            if city.isupper() or city.islower():
                city = city.title()
            r = rng.random()
            st = ab if r < 0.5 else STATES[ab] if r < 0.9 else ab.title() if len(ab) == 2 else ab
            return city, st, ab
        return "Springfield", "MO", "MO"

    def brand(self):
        rng = self.rng
        if self.names and rng.random() < 0.5:
            n = rng.choice(self.names)
            if len(n) < 40 and "\n" not in n:
                return n
        return rng.choice(["Walmart", "CarMax", "AutoNation", "Target", "Kroger", "Lowe's", "Home Depot", "Costco",
                           "Sam's Club", "Amazon", "FedEx", "UPS", "Walgreens", "CVS", "Publix", "Meijer",
                           "Acme", "Northwind", "Contoso", "Summit", "Pinnacle", "Lakeside", "Riverside", "Keystone"]) \
            + (" " + rng.choice(BRAND_WORDS) if rng.random() < 0.5 else "")

    def field_run(self, k=None):
        """'Job Identification 41 Job Category Driver Job Schedule Full time'"""
        rng = self.rng
        k = k or rng.randrange(1, 4)
        parts = []
        if rng.random() < 0.3:
            parts.append(rng.choice(SECTION_HEADS))
        for label, vals in rng.sample(FIELDS, k):
            v = rng.choice(vals) if vals else rng.choice([self._num(1, 999), self._num(10000, 999999),
                                                         f"R{self._num(10000, 999999)}", f"JR-{self._num(1000, 99999)}",
                                                         f"{self._num(2020, 2027)}-{self._num(1000, 99999)}"])
            parts.append(f"{label} {v}")
        return rng.choice([" ", " ", " | ", " * ", "\n"]).join(parts)

    # ------------------------------------------------------------------ addresses
    def address(self, b, style=None):
        """Append one US address (components tagged) to builder b."""
        rng = self.rng
        comps, text, tags = rng.choice(self.us)
        if style is None and rng.random() < 0.35:   # as rendered in the dataset
            return b.raw(text, tags)
        num, street, city = comps.get("house_number"), comps["street"], comps["city"]
        region, pc, unit = comps.get("region"), comps.get("postcode"), comps.get("unit")
        if region:
            ab = region.upper() if region.upper() in STATES else STATE_ABBR.get(region.casefold())
            if ab and rng.random() < 0.3:
                region = STATES[ab] if len(region) == 2 else ab
        upper = rng.random() < 0.12
        U = (lambda s: s.upper()) if upper else (lambda s: s)  # noqa: E731
        if num:
            b.comp(num, "house_number").out(" ")
        b.comp(U(street), "street")
        if unit and rng.random() < 0.5:
            b.out(rng.choice([", ", " "])).comp(U(unit), "unit")
        b.out(", " if rng.random() < 0.85 else " ").comp(U(city), "city")
        if region:
            b.out(", ").comp(U(region), "region")
        if pc:
            b.out(rng.choice([" ", " ", ", "])).comp(pc, "postcode")
        if rng.random() < 0.2:
            b.out(", ").comp(rng.choice(["US", "USA", "United States"]), "country")
        return b

    def store_entry(self, b):
        """'6082 - Bristol - 449 Pinnacle Parkway, Bristol, Tennessee, 37620 CarMax' and the like."""
        rng = self.rng
        city, _, _ = self._city_state()
        r = rng.random()
        if r < 0.3:
            b.out(f"{self._num(1, 9999)} - {city} - ")
        elif r < 0.5:
            b.out(f"{self.brand()} #{self._num(1, 9999)} ")
        elif r < 0.65:
            b.out(f"{rng.choice(['Store', 'Store', 'Location', 'Branch', 'Site', 'Unit', 'Facility'])} "
                  f"#{self._num(1, 9999)}{rng.choice([' - ', ' ', ': ', ', '])}")
        elif r < 0.8:
            b.out(f"Hotel : {city} {rng.choice(HOTEL_WORDS)} " if rng.random() < .5
                  else f"{rng.choice(HOTEL_WORDS)} {city} - ")
        else:
            b.out(self.brand() + " ")
        self.address(b)
        if rng.random() < 0.3:
            b.out(" " + self.brand())
        return b

    def phone(self, b):
        """A recruiter or store phone number, labelled phone."""
        rng = self.rng
        b.out(rng.choice(["", "", "Phone: ", "Call ", "Questions? Call ", "Recruiter: ", "Tel: ", "Contact us at ",
                          "Text ", "Fax: ", "or call ", "Ph: "]))
        b.comp(self._us_phone(), "phone")
        return b

    def _us_phone(self):
        rng = self.rng
        d, e, f = self._num(201, 989), self._num(200, 999), f"{rng.randrange(10000):04d}"
        if rng.random() < 0.25:
            return synthetic_phone(rng)
        return rng.choice([f"{d}-{e}-{f}", f"({d}) {e}-{f}", f"{d}.{e}.{f}", f"{d} {e} {f}", f"1-{d}-{e}-{f}",
                           f"+1 {d}-{e}-{f}", f"({d}) {e}-{f} ext. {rng.randrange(10, 999)}"])

    def coded(self, b):
        """US-CA-GOLETA-H01 ~ 6380 Hollister Ave ~ BLDG H01 / USA-PA-Warrington-1661 S. Easton Rd"""
        rng = self.rng
        comps, _, _ = rng.choice(self.us)
        city, st, ab = self._city_state()
        city = city.upper() if rng.random() < 0.5 else city
        num = comps.get("house_number") or self._num(1, 20000)
        street = comps["street"]
        site = rng.choice([self._num(1, 999), f"{rng.choice('ABCDEFGHJKM')}{self._num(1, 99):0>2}",
                           f"{rng.choice('ABCDEFGHJKM')}{self._num(1, 9)}"])
        b.comp(rng.choice(["US", "USA", "US", "USA", "U.S."]), "country").out("-").comp(ab, "region").out("-")
        b.comp(city, "city").out("-")
        if rng.random() < 0.6:
            sep = rng.choice([" ~ ", " ~ ", " - ", " | "])
            b.out(site + sep).comp(num, "house_number").out(" ").comp(street, "street")
            if rng.random() < 0.8:
                w = rng.choice(SITE_WORDS)
                b.out(sep).comp(w + rng.choice([" ", " ", ""]) + site, "unit")
        else:
            b.comp(num, "house_number").out(" ").comp(street, "street")
        return b

    # ------------------------------------------------------------------ examples
    def positive(self):
        rng = self.rng
        b = Builder()
        k = rng.random()
        if k < 0.3:      # template lead
            self.kind = "lead"
            if rng.random() < 0.3:
                b.out(self.field_run() + rng.choice([" ", " | ", "\n", " * "]))
            b.out(rng.choice(LOCATION_LEADS) + rng.choice([" ", " ", "\n", "  "]))
            self.address(b)
            if rng.random() < 0.3:
                b.out(" " + rng.choice(WORK_MODES))
        elif k < 0.55:   # store numbers, city codes, brands
            self.kind = "store"
            # store locators list several stores, one after another
            sep = rng.choice(["\n", "\n", ", ", " | ", " "])
            for i in range(1 if rng.random() < 0.65 else rng.randrange(2, 4)):
                if i:
                    b.out(sep)
                self.store_entry(b)
        elif k < 0.7:
            self.kind = "coded"
            self.coded(b)
        elif k < 0.85:   # trailing field label
            self.kind = "trailing"
            if rng.random() < 0.3:
                b.out(rng.choice(LOCATION_LEADS) + " ")
            self.address(b)
            r = rng.random()
            if r < 0.5:
                b.out(rng.choice([" ", " ", "  ", " | ", "\n"]) + rng.choice(AFTER_FIELDS))
            else:
                label, vals = rng.choice(FIELDS)
                b.out(rng.choice([" ", " ", " | "]) + label + " " + (rng.choice(vals) if vals else self._num(1, 99999)))
        else:            # city and state in prose
            self.kind = "prose"
            city, st, _ = self._city_state()
            lead = rng.choice(PROSE_LEADS)
            if rng.random() < 0.5:
                lead = rng.choice(["Join", "We are hiring", "Seeking", "Apply for", "Looking for"]) + " " + lead
            b.out(lead + " ").comp(city, "city").out(", ").comp(st, "region").out(rng.choice(PROSE_TAILS))
        if rng.random() < 0.2:
            b.out(rng.choice(["\n", " ", " | ", ", ", ". "]))
            self.phone(b)
        return b.get()

    def negative(self):
        rng = self.rng
        k = rng.random()
        self.kind = ("neg:fields", "neg:list", "neg:counts", "neg:units", "neg:licence")[
            (k >= 0.2) + (k >= 0.45) + (k >= 0.7) + (k >= 0.9)]
        if k < 0.2:
            t = self.field_run(rng.randrange(2, 5))
        elif k < 0.45:
            pool = rng.choice([ROLES, BENEFITS, SKILLS, SETTINGS])
            items = rng.sample(pool, rng.randrange(3, 7))
            sep = rng.choice([", ", ", ", " * ", " • ", "; "])
            if sep == ", " and rng.random() < 0.6:
                t = ", ".join(items[:-1]) + rng.choice([", and ", " and ", ", or "]) + items[-1]
            else:
                t = sep.join(items)
            if rng.random() < 0.3:
                t = rng.choice(["including ", "such as ", "We offer ", "Benefits: ", "Skills: ", "helping ",
                                "Experience with "]) + t
        elif k < 0.7:
            t = self.count_text()
        elif k < 0.9:
            t = self.unit_text()
        else:
            t = f"{rng.choice(['Current', 'Valid', 'Active', 'Must hold a'])} {rng.choice(CERTS)} " \
                f"{rng.choice(['in State of', 'in the State of', 'licensed in', 'license in'])} {self._city_state()[1]}"
        if rng.random() < 0.15:
            b = Builder().out(t + rng.choice(["\n", " ", " | ", ". "]))
            return self.phone(b).get()
        return t, "." * len(t)

    def count_text(self):
        rng = self.rng
        n = lambda: f"{rng.randrange(1, 200)},{rng.randrange(1000):03d}" if rng.random() < .6 else str(rng.randrange(2, 999))  # noqa: E731
        city, _, _ = self._city_state()
        return rng.choice([
            f"With more than {n()} {rng.choice(COUNT_NOUNS)}, {rng.choice(ORGS)}",
            f"Available in more than {n()} {rng.choice(COUNT_NOUNS)} and all 50 states",
            f"approximately {n()} {rng.choice(COUNT_NOUNS)} in {rng.choice(['east', 'west', 'north', 'south', 'downtown', ''])} {city}".replace("  ", " "),
            f"{rng.randrange(1, 999):03d}+ {rng.choice(COUNT_NOUNS)} across {rng.randrange(2, 99)}+ countries",
            f"{n()}+ {rng.choice(COUNT_NOUNS)} across {rng.randrange(2, 50)} states",
            f"Application Deadline {rng.randrange(1, 13)}/{rng.randrange(1, 29)}/{rng.randrange(2025, 2028)} "
            f"Number of Openings {rng.randrange(1, 9)} Salary ${n()}",
            f"serving {n()} {rng.choice(COUNT_NOUNS)} in {rng.randrange(2, 60)} {rng.choice(['states', 'countries', 'markets'])}",
            f"Founded in {rng.randrange(1850, 2020)}, {rng.choice(ORGS)} employs {n()} people",
            f"Up to ${n()} sign-on bonus",
            f"${rng.randrange(14, 60)}.{rng.randrange(100):02d} - ${rng.randrange(14, 90)}.{rng.randrange(100):02d} per hour",
            f"{rng.randrange(1, 40)} years of experience required, {rng.randrange(1, 5)} preferred",
        ])

    def unit_text(self):
        rng = self.rng
        code, full = rng.choice(UNIT_CODES)
        fl = rng.randrange(1, 12)
        ordinal = f"{fl}{'st' if fl == 1 else 'nd' if fl == 2 else 'rd' if fl == 3 else 'th'}"
        return rng.choice([
            f"{rng.randrange(1, 12)} {rng.choice(COMPASS)} {rng.choice(UNITS)} Scheduled Hours {rng.choice([24, 32, 36, 40])}",
            f"{code} - {full} * Discipline: {rng.choice(['RN', 'LPN', 'CNA'])}",
            f"{rng.randrange(1, 12)} {rng.choice(['South', 'North', 'East', 'West'])} {rng.choice(UNITS)} Unit, "
            f"{rng.choice(['Full Time', 'Part Time', 'PRN'])}, {rng.choice(['Night Shift', 'Day Shift', 'Rotating'])}",
            f"{code} {ordinal} Floor, {rng.choice(UNITS)}, {rng.choice([8, 10, 12])}-Hour Shifts",
            f"{rng.choice(UNITS)} {rng.randrange(2, 9)}{rng.choice(COMPASS[:4])}, {rng.randrange(18, 40)} beds",
            f"Unit: {rng.randrange(1, 12)} {rng.choice(COMPASS)} {rng.choice(UNITS)}",
            f"Tower {rng.choice('ABC')}, {ordinal} Floor {rng.choice(UNITS)}",
        ])

    def example(self, p_negative=0.45):
        return self.negative() if self.rng.random() < p_negative else self.positive()

    # ------------------------------------------------------------------ whole postings
    def page_pieces(self, sentences=()):
        """A job posting as [(text, tags)]; joined with newlines by the caller."""
        rng = self.rng
        pieces = []
        title = rng.choice(ROLES).title() if rng.random() < .7 else rng.choice(UNITS) + " " + rng.choice(["RN", "Nurse"])
        pieces.append((title, "." * len(title)))
        order = ["fields", "pos", "neg", "pos", "neg", "neg", "prose", "neg"]
        rng.shuffle(order)
        for o in order[: rng.randrange(3, len(order) + 1)]:
            if o == "pos":
                pieces.append(self.positive())
            elif o == "neg":
                pieces.append(self.negative())
            elif o == "fields":
                t = self.field_run(rng.randrange(1, 5))
                pieces.append((t, "." * len(t)))
            elif sentences:
                t = " ".join(rng.choice(sentences) for _ in range(rng.randrange(1, 4)))
                pieces.append((t, "." * len(t)))
        return pieces


if __name__ == "__main__":
    g = JobText("test", seed=3, n_addresses=3000)
    for _ in range(30):
        t, tags = g.example()
        sp = [(t[a:b], CHAR_LABEL[c]) for a, b, c in spans_of(tags)]
        print(repr(t), sp)
