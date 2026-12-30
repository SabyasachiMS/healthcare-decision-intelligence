"""Launches and same-cancer drug lists for stage 2. Fixed before any stage 2 result (see PLAN_STAGE2.md)."""
import json
from pathlib import Path
GROUPS = {
 "breast": "letrozole anastrozole exemestane tamoxifen toremifene lapatinib palbociclib ribociclib abemaciclib neratinib tucatinib alpelisib elacestrant",
 "prostate": "bicalutamide flutamide nilutamide abiraterone enzalutamide apalutamide darolutamide relugolix",
 "lung": "erlotinib gefitinib afatinib osimertinib crizotinib ceritinib alectinib brigatinib lorlatinib dacomitinib capmatinib tepotinib selpercatinib pralsetinib sotorasib mobocertinib adagrasib entrectinib",
 "lymphoma": "ibrutinib idelalisib venetoclax acalabrutinib zanubrutinib duvelisib umbralisib chlorambucil pirtobrutinib",
 "myeloma": "lenalidomide pomalidomide thalidomide melphalan ixazomib panobinostat selinexor",
 "kidney": "sunitinib pazopanib axitinib cabozantinib sorafenib everolimus tivozanib belzutifan",
 "melanoma": "vemurafenib dabrafenib trametinib cobimetinib encorafenib binimetinib",
 "leukemia": "midostaurin enasidenib ivosidenib gilteritinib glasdegib venetoclax olutasidenib",
 "cml": "imatinib dasatinib nilotinib bosutinib ponatinib asciminib",
 "ovarian": "olaparib rucaparib niraparib",
 "colorectal": "capecitabine regorafenib trifluridine",
 "gist": "imatinib sunitinib regorafenib avapritinib ripretinib",
 "myelofibrosis": "ruxolitinib fedratinib pacritinib",
 "thyroid": "vandetanib cabozantinib sorafenib lenvatinib",
 "bile duct": "pemigatinib infigratinib futibatinib",
 "none": ""}
GROUPS = {k: v.split() for k, v in GROUPS.items()}
# drug: (approval year, cancer)
ALL = {}
for line in """2015 palbociclib breast;2015 lenvatinib thyroid;2015 panobinostat myeloma;2015 sonidegib none;2015 trifluridine colorectal;2015 cobimetinib melanoma;2015 osimertinib lung;2015 ixazomib myeloma;2015 alectinib lung
2016 venetoclax lymphoma;2016 rucaparib ovarian;2017 ribociclib breast;2017 niraparib ovarian;2017 midostaurin leukemia;2017 brigatinib lung;2017 neratinib breast;2017 enasidenib leukemia;2017 abemaciclib breast;2017 acalabrutinib lymphoma
2018 apalutamide prostate;2018 encorafenib melanoma;2018 ivosidenib leukemia;2018 duvelisib lymphoma;2018 dacomitinib lung;2018 talazoparib breast;2018 lorlatinib lung;2018 glasdegib leukemia;2018 larotrectinib none;2018 gilteritinib leukemia
2019 erdafitinib none;2019 alpelisib breast;2019 selinexor myeloma;2019 darolutamide prostate;2019 pexidartinib none;2019 entrectinib lung;2019 fedratinib myelofibrosis;2019 zanubrutinib lymphoma
2020 avapritinib gist;2020 tazemetostat none;2020 selumetinib none;2020 pemigatinib bile duct;2020 tucatinib breast;2020 capmatinib lung;2020 selpercatinib lung;2020 ripretinib gist;2020 decitabine leukemia;2020 pralsetinib lung;2020 relugolix prostate
2021 tepotinib lung;2021 umbralisib lymphoma;2021 tivozanib kidney;2021 sotorasib lung;2021 infigratinib bile duct;2021 belzutifan kidney;2021 mobocertinib lung;2021 asciminib cml
2022 pacritinib myelofibrosis;2022 futibatinib bile duct;2022 olutasidenib leukemia;2022 adagrasib lung;2023 pirtobrutinib lymphoma;2023 elacestrant breast;2023 quizartinib leukemia;2023 momelotinib myelofibrosis;2023 fruquintinib colorectal;2023 repotrectinib lung;2023 capivasertib breast;2023 nirogacestat none""".replace("\n", ";").split(";"):
    y, d, *g = line.split(); ALL[d] = (int(y), " ".join(g))
STAGE1 = ["palbociclib", "abemaciclib", "apalutamide", "darolutamide", "zanubrutinib"]
MIN_SAME, MIN_ADOPTERS, SHARE, BOOT, SEED = 100, 20, 0.05, 2000, 20261227
def withheld():
    """All 68 candidate FDA launches are evaluated in the public benchmark."""
    return []
