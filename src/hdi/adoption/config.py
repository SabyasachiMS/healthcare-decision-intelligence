"""Fixed study choices. Written before any Medicare result was seen. Do not change after the first real run."""
SPECIALTIES = ["Hematology/Oncology", "Hematology-Oncology", "Medical Oncology"]   # CMS spelled the first with a slash until 2015
# generic name (lower case, start of the CMS name), FDA approval year, drugs for the same cancer already in use
LAUNCHES = {
    "palbociclib":  (2015, ["letrozole", "anastrozole", "exemestane", "tamoxifen"]),
    "abemaciclib":  (2017, ["letrozole", "anastrozole", "exemestane", "tamoxifen", "palbociclib"]),
    "apalutamide":  (2018, ["bicalutamide", "abiraterone", "enzalutamide"]),
    "darolutamide": (2019, ["bicalutamide", "abiraterone", "enzalutamide", "apalutamide"]),
    "zanubrutinib": (2019, ["ibrutinib"]),
}
TOP_SHARES = [0.01, 0.05, 0.10]      # share of physicians on the list
PRIMARY_SHARE = 0.05
PRIMARY_COMPARATOR = "same_cancer_volume"
SPECIALTY_COST = 1000                # US dollars per claim, for the "specialty drug" feature
MIN_PRESCRIBERS = 10                 # a new or fast-growing drug must have this many prescribers
BOOT = 2000
SEED = 20261226
YEARS = list(range(2013, 2021))
