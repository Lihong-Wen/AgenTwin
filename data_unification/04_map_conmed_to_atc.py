"""
P1/W1/step-1.3b: Map conmed drug names to ATC level-1 (14 classes).
Strategy Z (chosen by user):
  - Drugs in 2+ trials: by-entity ATC (override BC2/BC3 raw if conflicting)
  - Drugs in 1 trial with existing ATC: keep raw ATC L1 first letter
  - Drugs in 1 trial without ATC: pattern + explicit dict + OTH fallback

ATC L1 codes (14 + OTH):
  A  Alimentary tract and metabolism
  B  Blood and blood forming organs
  C  Cardiovascular system
  D  Dermatologicals
  G  Genito-urinary system and sex hormones
  H  Systemic hormonal preparations (excl sex hormones, insulins)
  J  Antiinfectives for systemic use
  L  Antineoplastic and immunomodulating agents
  M  Musculo-skeletal system
  N  Nervous system
  P  Antiparasitic products
  R  Respiratory system
  S  Sensory organs
  V  Various
  OTH Placeholder / unmappable / free text
"""
import re
import pandas as pd

OUT_DIR = r"data_unification/outputs"

# =============================================================================
# 1. Explicit dict for drugs in 2+ trials (by-entity ATC L1)
# =============================================================================
EXPLICIT = {
    # --- antiemetics & GI (A) ---
    "ONDANSETRON": "A", "ONDANSETRON HYDROCHLORIDE": "A",
    "GRANISETRON": "A", "GRANISETRON HYDROCHLORIDE": "A",
    "TROPISETRON": "A", "TROPISETRON HYDROCHLORIDE": "A",
    "DOLASETRON": "A", "ANZEMET": "A", "PALONOSETRON": "A",
    "PALONOSETRON HYDROCHLORIDE": "A", "METOCLOPRAMIDE": "A",
    "METOCLOPRAMIDE HYDROCHLORIDE": "A", "DOMPERIDONE": "A",
    "ALIZAPRIDE": "A", "ALIZAPRIDE HYDROCHLORIDE": "A",
    "PROCHLORPERAZINE": "N", "PROCHLORPERAZINE MALEATE": "N",
    "THIETHYLPERAZINE MALEATE": "N", "CYCLIZINE": "R",
    "RANITIDINE": "A", "RANITIDINE HYDROCHLORIDE": "A",
    "FAMOTIDINE": "A", "CIMETIDINE": "A",
    "OMEPRAZOLE": "A", "LANSOPRAZOLE": "A", "PANTOPRAZOLE SODIUM": "A",
    "ESOMEPRAZOLE MAGNESIUM": "A",
    "LACTULOSE": "A", "LOPERAMIDE": "A", "LOPERAMIDE HYDROCHLORIDE": "A",
    "DOCUSATE SODIUM": "A", "MOVICOL": "A", "SENNA": "A", "SORBITOL": "A",
    "AGAROL": "A", "LAXADINE": "A",
    "MAALOX": "A", "MYLANTA": "A", "MYLANTA PLUS": "A", "GAVISCON": "A",
    "GELUSIL": "A", "MUCAINE": "A", "BISODOL": "A", "MAGNESIUM HYDROXIDE": "A",
    "SUCRALFATE": "A", "SODIUM BICARBONATE": "A",
    "ATROPINE": "A", "ATROPINE SULFATE": "A",
    "HYOSCINE BUTYLBROMIDE": "A", "PAPAVERINE": "A",
    "MAGIC MOUTHWASH": "A", "ORABASE": "A", "BONJELA": "A",
    "LOMOTIL": "A", "TAMARINE": "A", "MICROLAX": "A",
    "POTASSIUM CHLORIDE": "A", "POTASSIUM": "A", "MAGNESIUM": "A",
    "MAGNESIUM OXIDE": "A", "CALCIUM": "A", "CALCIUM CARBONATE": "A",
    "CALCIUM WITH VITAMIN D": "A", "OS-CAL": "A", "OCAL": "A",
    "LEKOVIT CA": "A", "TROMCARDIN": "A",
    "INSULIN": "A", "METFORMIN": "A", "METFORMIN HYDROCHLORIDE": "A",
    "GLIBENCLAMIDE": "A", "GLIPIZIDE": "A", "GLICLAZIDE": "A",
    "ASCORBIC ACID": "A", "ASCORUTIN": "A", "PYRIDOXINE": "A",
    "ERGOCALCIFEROL": "A", "MULTIVITAMINS": "A", "MULTIBIONTA": "A",
    "B-KOMPLEX": "A", "REVITALOSE C 1000": "A", "EVENING PRIMROSE OIL": "A",
    "LECITHIN": "A", "SELENIUM": "A", "HYLAK": "A", "HEPABENE": "A",
    "ALLOPURINOL": "M",  # gout
    # --- corticosteroids (H) - by entity ---
    "DEXAMETHASONE": "H", "DEXAMETHASONE SODIUM PHOSPHATE": "H",
    "PREDNISOLONE": "H", "PREDNISONE": "H",
    "METHYLPREDNISOLONE": "H", "METHYLPREDNISOLONE SODIUM SUCCINATE": "H",
    "HYDROCORTISONE": "H", "HYDROCORTISONE ACETATE": "H",
    "BETAMETHASONE": "H", "CORTISONE": "H",
    "LEVOTHYROXINE": "H", "NOVOTHYRAL": "H", "JODTHYROX": "H",
    # --- nervous system (N) ---
    "LORAZEPAM": "N", "ALPRAZOLAM": "N", "BROMAZEPAM": "N",
    "DIAZEPAM": "N", "TEMAZEPAM": "N", "OXAZEPAM": "N", "TRIAZOLAM": "N",
    "CLONAZEPAM": "N", "NITRAZEPAM": "N", "MIDAZOLAM": "N",
    "ZOLPIDEM": "N", "ZOLPIDEM TARTRATE": "N", "ZOPICLONE": "N",
    "MORPHINE": "N", "MORPHINE SULFATE": "N", "FENTANYL": "N",
    "OXYCODONE": "N", "OXYCODONE HYDROCHLORIDE": "N",
    "TRAMADOL": "N", "TRAMADOL HYDROCHLORIDE": "N",
    "CODEINE": "N", "CODEINE PHOSPHATE": "N", "HYDROCODONE": "N",
    "PETHIDINE": "N", "BUPRENORPHINE": "N", "METAMIZOLE SODIUM": "N",
    "PARACETAMOL": "N", "ACETYLSALICYLIC ACID": "N",
    "PANADEINE CO": "N", "VICODIN": "N", "TYLOX": "N",
    "MYPRODOL": "N", "SOLPADEINE": "N", "PERDOLAN": "N",
    "NEOSALDINA": "N", "LISADOR": "N", "SYNAP FORTE": "N",
    "VALORON N": "N", "DORFLEX": "M",
    "GABAPENTIN": "N", "PHENYTOIN": "N",
    "AMITRIPTYLINE": "N", "AMITRIPTYLINE HYDROCHLORIDE": "N",
    "CLOMIPRAMINE": "N", "DOXEPIN": "N",
    "FLUOXETINE": "N", "FLUVOXAMINE": "N",
    "VENLAFAXINE": "N", "VENLAFAXINE HYDROCHLORIDE": "N",
    "MIRTAZAPINE": "N", "DEANXIT": "N",
    "HALOPERIDOL": "N", "DROPERIDOL": "N", "PROPOFOL": "N",
    "HYDROXYZINE": "N", "EMLA": "N", "LIDOCAINE": "N",
    # --- musculo-skeletal (M) ---
    "IBUPROFEN": "M", "DICLOFENAC": "M", "DICLOFENAC SODIUM": "M",
    "KETOPROFEN": "M", "KETOROLAC": "M", "NAPROXEN": "M",
    "NAPROXEN SODIUM": "M", "NIMESULIDE": "M", "ARTHROTEC": "M",
    "GLUCOSAMINE": "M", "CARISOPRODOL": "M",
    "ZOLEDRONIC ACID": "M", "PAMIDRONATE DISODIUM": "M",
    # --- cardiovascular (C) ---
    "ATENOLOL": "C", "METOPROLOL": "C", "METOPROLOL SUCCINATE": "C",
    "METOPROLOL TARTRATE": "C", "PROPRANOLOL": "C", "BISOPROLOL": "C",
    "BISOPROLOL FUMARATE": "C", "SOTALOL": "C",
    "AMLODIPINE": "C", "AMLODIPINE BESILATE": "C", "NIFEDIPINE": "C",
    "FELODIPINE": "C", "DILTIAZEM": "C", "VERAPAMIL": "C",
    "ENALAPRIL": "C", "CAPTOPRIL": "C", "LISINOPRIL": "C",
    "RAMIPRIL": "C", "TRANDOLAPRIL": "C", "CILAZAPRIL": "C",
    "VALSARTAN": "C", "METHYLDOPA": "C", "CLONIDINE": "C",
    "CLONIDINE HYDROCHLORIDE": "C", "PRAZOSIN": "C",
    "FUROSEMIDE": "C", "HYDROCHLOROTHIAZIDE": "C", "INDAPAMIDE": "C",
    "SPIRONOLACTONE": "C", "CHLOROTHIAZIDE": "C",
    "MODURETIC": "C", "DYAZIDE": "C", "FRUMIL": "C", "TENORETIC": "C",
    "TARKA": "C", "TRELOC": "C",
    "SIMVASTATIN": "C", "PRAVASTATIN": "C", "DIGOXIN": "C",
    "GLYCERYL TRINITRATE": "C", "ENDOTELON": "C",
    "ANUSOL": "C", "PREPARATION H": "C", "ANUSOL CREAM": "C",
    "ANUSOL OINTMENT": "C", "ANUSOL SUPPOSITORIES": "C",
    "FAKTU": "C", "XYLOPROCT": "C",
    # --- blood (B) ---
    "WARFARIN": "B", "WARFARIN SODIUM": "B",
    "HEPARIN": "B", "HEPARIN SODIUM": "B",
    "ENOXAPARIN": "B", "ENOXAPARIN SODIUM": "B",
    "ALTEPLASE": "B",
    "FERROUS SULFATE": "B", "FERROUS GLUCONATE": "B", "IRON": "B",
    "AKTIFERRIN": "B", "FOLIC ACID": "B", "CYANOCOBALAMIN": "B",
    "ERYTHROPOIETIN": "B", "DARBEPOETIN ALFA": "B",
    "PACKED RED BLOOD CELLS": "B", "RED BLOOD CELLS": "B",
    "SODIUM CHLORIDE": "B", "GLUCOSE": "B", "RINGER": "B",
    # --- antiinfectives (J) ---
    "AMOXICILLIN": "J", "AMPICILLIN": "J", "FLUCLOXACILLIN": "J",
    "CLOXACILLIN": "J", "DICLOXACILLIN": "J", "BENZYLPENICILLIN": "J",
    "AUGMENTIN": "J", "CLAVULIN": "J", "CALVAPEN": "J",
    "CEFACLOR": "J", "CEFAZOLIN": "J", "CEFALEXIN": "J",
    "CEFTAZIDIME": "J", "CEFTRIAXONE": "J", "CEFTIBUTEN": "J",
    "CEFOTAXIME": "J", "CEFEPIME": "J", "CEFUROXIME": "J",
    "CEFUROXIME SODIUM": "J",
    "MEROPENEM": "J", "IMIPENEM": "J", "PRIMAXIN": "J", "TIENAM": "J",
    "PIPERACILLIN": "J", "MEZLOCILLIN": "J", "TICARCILLIN": "J",
    "TIMENTIN": "J", "UNACID": "J", "SULPERAZON": "J",
    "CIPROFLOXACIN": "J", "LEVOFLOXACIN": "J",
    "NORFLOXACIN": "J", "OFLOXACIN": "J",
    "ERYTHROMYCIN": "J", "AZITHROMYCIN": "J", "CLARITHROMYCIN": "J",
    "ROXITHROMYCIN": "J",
    "GENTAMICIN": "J", "GENTAMICIN SULFATE": "J", "TOBRAMYCIN": "J",
    "AMIKACIN": "J", "VANCOMYCIN": "J", "TEICOPLANIN": "J",
    "CLINDAMYCIN": "J", "METRONIDAZOLE": "J", "TRIMETHOPRIM": "J",
    "BACTRIM": "J", "DOXYCYCLINE": "J", "DOXYCYCLINE HYDROCHLORIDE": "J",
    "OXYTETRACYCLINE": "J", "CHLORAMPHENICOL": "J",
    "NITROFURANTOIN": "J",
    "FLUCONAZOLE": "J", "KETOCONAZOLE": "J", "NYSTATIN": "A",
    "ACICLOVIR": "J",
    # --- antineoplastic & immuno (L) ---
    "CYCLOPHOSPHAMIDE": "L", "DOXORUBICIN": "L", "EPIRUBICIN": "L",
    "IDARUBICIN": "L", "PACLITAXEL": "L", "TAXOL": "L",
    "DOCETAXEL": "L", "VINORELBINE": "L", "VINBLASTINE": "L",
    "FLUOROURACIL": "L", "CAPECITABINE": "L", "GEMCITABINE": "L",
    "CARBOPLATIN": "L", "CISPLATIN": "L", "OXALIPLATIN": "L",
    "ETOPOSIDE": "L", "TOPOTECAN": "L", "MITOMYCIN": "L",
    "METHOTREXATE": "L", "BEVACIZUMAB": "L", "TRASTUZUMAB": "L",
    "TAMOXIFEN": "L", "LETROZOLE": "L", "ANASTROZOLE": "L",
    "EXEMESTANE": "L", "TOREMIFENE": "L", "GOSERELIN": "L",
    "LEUPRORELIN": "L", "FILGRASTIM": "L", "PEGFILGRASTIM": "L",
    "LENOGRASTIM": "L", "MEGESTROL ACETATE": "L",
    "ANTINEOPLASTIC AGENTS": "L",
    # --- respiratory (R) ---
    "SALBUTAMOL": "R", "FORMOTEROL": "R", "BUDESONIDE": "R",
    "AMBROXOL": "R", "ACETYLCYSTEINE": "R", "GUAIFENESIN": "R",
    "CETIRIZINE HYDROCHLORIDE": "R", "LORATADINE": "R",
    "DIPHENHYDRAMINE": "R", "DIPHENHYDRAMINE HYDROCHLORIDE": "R",
    "PHENIRAMINE MALEATE": "R", "CHLORPHENAMINE": "R",
    "PROMETHAZINE": "R", "PROMETHAZINE HYDROCHLORIDE": "R",
    "AFRIN": "R", "NASONEX": "R", "ACTIFED": "R", "FRENADOL": "R",
    "SINUTAB": "R", "LEMSIP": "R", "CLARINASE": "R",
    "SERETIDE DISKUS": "R", "DUOVENT": "R", "COMBIVENT": "R",
    "BELACODID": "R", "TRANSPULMIN": "R", "SALVIATHYMOL": "R",
    # --- sensory organs (S) ---
    "ARTIFICIAL TEARS": "S", "TEARS NATURALE": "S", "DURATEARS": "S",
    "CELLUVISC": "S", "LACRILUBE": "S", "TOBRADEX": "S",
    # --- dermatologicals (D) ---
    "CALAMINE LOTION": "D", "DEXPANTHENOL": "D", "PANTHENOL": "D",
    "AQUEOUS CREAM": "D", "ZINC OXIDE": "D", "KAMILLOSAN": "D",
    "CHLORHEXIDINE": "D", "CHLORHEXIDINE GLUCONATE": "D",
    "CLOTRIMAZOLE": "D", "TRAVOCORT": "D",
    "HIRSUTISM": "D",  # safety - shouldn't appear, but pattern
    # --- genito-urinary & sex hormones (G) ---
    "ESTRADIOL": "G", "PROGESTERONE": "G", "KLIOGEST": "G",
    "DIVINA": "G", "OXYBUTYNIN": "G", "CYCLO-PROGYNOVA": "G",
    "DIANE": "G",
    # --- antiparasitic (P) ---
    "QUININE": "P", "QUININE SULFATE": "P",
    # --- various (V) ---
    "MESNA": "V", "FOLINIC ACID": "V", "CALCIUM FOLINATE": "V",
    "CALCIUM LEVOFOLINATE": "V", "OXYGEN": "V",
    "INVESTIGATIONAL DRUG": "V",
}

# =============================================================================
# 2. Pattern rules (substring/regex match - case insensitive on UPPERCASE input)
# =============================================================================
# Rules ordered: more specific first. (pattern -> ATC)
RULES = [
    # placeholders / non-drug
    (r"^\s*(NAN|NIL|UNK|UNKNOWN|PLACEBO|OTHER_MED|OTHER|\.[A-Z]+|[A-Z]|3M|D)\s*$", "OTH"),
    (r"^\"$", "OTH"),
    (r"^V$", "OTH"),
    (r"PLACEBO|VACCINE PLACEBO|STUDY DRUG|B42 STUDY|B42 TRIAL|UNKNOWN.*RECEIVING|LOST TO FU", "OTH"),
    (r"COLD CAP|CRYOTHERAPY|STEAM INHALATION|IRRIGATION|ENEMA$|CHINESE.*MEDICINE|JOHANNISKRAUT", "OTH"),
    (r"FISH OIL|EYE DROP|EYE DROPS|GEL CLEAR|NUTRITIONAL SUPPLEMENT|CENTRUM SILVER", "A"),
    (r"BISPHOSPHA?ONA?[TE]?|BONDRONATE|XGEVA|DEMOSUMAB|DENUSOMAB", "M"),
    # ATC-keyword class names
    (r"AROMATASE INHIBITOR|LH.?RH.?A[GO]ON?I[SC]?T|LHRH ANALOQUER|LH RH AGONIST", "L"),
    (r"CONJUGATE[D]? ESTROGEN|OESTRADIAL|ESTROGEN", "G"),
    (r"THERAPEUTIC RADIOPHARMA", "V"),
    (r"STOMATOLOGICAL", "A"),
    (r"VACCINE", "J"),
    # antineoplastic by name patterns (cancer drugs)
    (r"BEVACI[ZUSCN][AUO]?M?A?B|BEUACI|BEVOCI", "L"),
    (r"CETUX|RIKUXI|RITUX|PANITUMUMAB", "L"),
    (r"DOXOR?R?U?BIC|ADRIAMYCIN|DXR|^4X DOXO", "L"),
    (r"PACLITAX|TAXOL|TAXOTER|ABRAXANE|^4X PACLI", "L"),
    (r"DOCETAX|TAXOTER", "L"),
    (r"CISPLAT|CARBOPLAT|OXALIPLAT", "L"),
    (r"CAPECIT|XELODA|KAPACITABINA|CABECIT", "L"),
    (r"GEMCIT|VINORELB|NAVELBIN|VINBLAST|VINCRIS", "L"),
    (r"MITOMY?C|MITOMICIN|MITOXANT|DHAD", "L"),
    (r"TOPOTEC|ETOPOSID|VP[ \-]?16", "L"),
    (r"EPIRUBI|IDARUBI|METHOTREX|FLUOROURACIL|5[ \-]?FLUOROURAC|FOLFOX|FOLFIR|CTX$", "L"),
    (r"TAMOX|TAMOPLEX|NOLVADEX", "L"),
    (r"LETROZ|FEMARA|LATROZ", "L"),
    (r"ANASTRO|ARIMIDEX|ANAS?TR[OA]Z?[OA]L?", "L"),
    (r"EXEMES|AROMASIN|EXEMASTAN|EXAMESTHETONE|EXEMETHESTONE", "L"),
    (r"FULVES|FASLODEX|FULWES|FESLODEX", "L"),
    (r"GOSEREL|ZOLAD", "L"),
    (r"LEUPROREL", "L"),
    (r"TRIPTORELIN|BICALUT|FLUTAMIDE|CYPROTERONE|DIETHYLSTILBESTROL", "L"),
    (r"SUNIT[IU]N|GW572016|LAPATINIB|IMC1121", "L"),
    (r"^MAB$|MAB$", "L"),  # generic monoclonals
    (r"FILGRAS|PEGFIL|LENOGRASTIM|NEUTROGIN|NEULANTA|NEUTROGEN|GRANO[FU]URIN", "L"),
    (r"ESTRAMUSTINE|MEGESTROL|MEGOSTAT|FARLUTAL|MEDROXYPROG", "L"),
    # zoledronic acid variants (M)
    (r"ZOLEDRON|ZOMETA|ZOMERA|ZOLEDRONICUM", "M"),
    (r"PAMIDRO|PAMIDRA|PAMIDRANAT", "M"),
    # corticosteroid forms (H by entity)
    (r"DEXA(METH|HEX|MED|BAL|OETENE)|DECADRON|DELTISONA|SOLU.?DECORTIN", "H"),
    (r"PRED[NM]I[SZ]?O?[LO]?[NM]?[ED]?$|PREDMILD", "H"),
    (r"CELESTOD|CELESTONE|BETHNASOL|BETAMETHA", "H"),
    (r"HYDROCORTI[SZ]ON|CORTISOL|CORTISIL|CORTISONE", "H"),
    (r"FLUOCINONIDE|FLUOMETHALON|FLUOROMETOLONA|TRIDEXIN|LOTEMAX|TOBRADEX|PRED MILD", "S"),
    (r"BEPANTHEN|FLEPAUTHAN|GINGIVITOL|HEPATHROMBIN", "D"),
    # antiemetic metoclopramide brand/typos
    (r"PASPER|PASPETIN|PASPESTI|PASPESHI|PASPESTIL|PASPOTIN|PASPUTI|PASPATI|PASPUHI|"
     r"PASPERTI|PASPERTIN|PASPERTI[NO]?T?[OP]?J?\.?|POSPERTIN|POSPOTIN|"
     r"MAXOL|MAXAL|MAXOLA?N|MAXER[OA]N|MAXDON|MAYQUEEN|MAXOCON|MAXOLEN|MAXALAN|MAXALCN|MOXOLON|"
     r"REGLAN|CERUCAL|MERROL|METAMYCIN|PAPERTEI|PARPER|"
     r"METOCLOPR|METHOCLOPRAMIDUM|LITICAN|LITICAM|LIFICAN|PLITICAN|PARPERTIN|"
     r"INAPOME|REHYDRAT|PRIMERE", "A"),
    (r"GRAVOL|DIMENHYDRINATE", "A"),
    # benzo / sleep
    (r"BENZO|VALIUM|XANAX|ATIVAN|TEMAZ|OXAZ|TRIAZ|DIAZ|LOPRAZ|MIDAZ|FLURAZ", "N"),
    # fluoroquinolones / cephalosporins covered above; catch generic patterns
    (r"FLOXACIN$", "J"),
    (r"CILLIN", "J"),
    (r"CEPH[A-Z]+|CEFOTRI", "J"),
    (r"CONAZOLE", "J"),
    # opioid generics
    (r"OXYCO|HYDROCO|MORPHINE|METHADON|FENTAN|TRAMAL", "N"),
    # NSAID generics
    (r"ROFECOXI|ROFELOXIB|CELECOX|VALDECOX", "M"),
    # statin generics
    (r"STATIN(\s|$)|ATORVA|ROSUVA", "C"),
    # GI antiemetic apre/serotonin
    (r"APREPITANT|FOSAPREPITANT|EMEND", "A"),
    # eye/ear topical
    (r"EYE DROP|EYE DROPS|COLLYRE|OPHTHRE|VISINE|LEDERVOR", "S"),
    (r"BAIN D OPT|LEDER VORYN", "S"),
    # antacids/laxatives generic
    (r"ENEMA|GLYCERIN(E)? SUPP|GLYCERIN SUPPOSITORY|VEROLAX|MOVICOL|MACROGOL|DUOLAX", "A"),
    # BCG/transfusion etc
    (r"BLOOD CELL|TRANSFUSION", "B"),
    (r"FE\s*S?O?[O0]?4|FEOSOL|HEMOCYTE|FERROUS|IRON GLY|SLOW FE", "B"),
    (r"SODIUM CHLOR|NA?CL|RINGER|SOU\. RINGER|GLUCOSE|DEXTHROSE|FRUCTOSE", "B"),
    (r"FOLIC ACID|FOLINAT|LEUCOVOR|FOLINIC|CA-FOLINAT", "V"),
    # vitamins/minerals
    (r"VITAMIN|ASCORBIC|CALCIUM|MAGNESIUM|POTASSIUM|ZINC|SELENIUM|IODID|IODETO|JODID|TBL\.\s*W", "A"),
    # oral care
    (r"BETADINE GARG|MOUTHWASH|DIFLAM|XYLOCAINA|XYLOCAINE GEL|ORALDENE", "A"),
    # opioids, antidepressants
    (r"VALIUM|XANAX", "N"),
    # antibiotics generics
    (r"AMOX|PENI|TETRACYCL|MACRO|ERYTHRO|GENTAMI|TOBRAMI|VANCOMY|TEICO|CLINDAMY|METRO|TRIMETH", "J"),
    (r"AC[YI]CLOVIR|ANTIVIR", "J"),
    (r"INTERFERON|REAFERON", "L"),
    # bisphosphonate generic
    (r"BIS?PHOSPH|IBANDRO|RISEDRO|ALENDRO", "M"),
    # GU / sex hormones
    (r"ESTRA|ESTROGEN|ESTROFEM|PROGEST|HRT|BICALUT|GOSERELIN|LH-?RH|LHRH", "G"),
    (r"NORETHIST|NONOVLON|STEDIRIL|SYSTEN|OESCLIM|PRIMOLUT|KLIM|PRESOMEN|CYCLO-PROGYNOVA|DIANE", "G"),
    (r"TAMSULO|FINASTERIDE|ALFUZ|DUTASTERIDE", "G"),
    # cold/cough/respiratory
    (r"COUGH|GUAI|MUCO|AMBROX|ACETYLCYSTEINE|ACC ", "R"),
    (r"INHALER|PULMICORT|FORMO|SALBUT|SALMETER|FLUTICAS|MOMETASON", "R"),
    (r"LORATAD|CETIRIZINE|FEXOFENA|DIPHENHYD|CHLORPHEN|CLEMASTIN|HYDROXYZ", "R"),
    # cardiovascular generic
    (r"AMLOD|NIFEDI|FELODIP|VERAPAM|DILTIAZ", "C"),
    (r"ATEN|METO?PROL|BISOPRO|PROPRAN|CARVED", "C"),
    (r"ENALAPR|CAPTOPR|LISIN|RAMIPR|TRANDOL|CILAZA", "C"),
    (r"VALSAR|LOSARTAN|TELMISAR|IRBESAR|CANDESAR", "C"),
    (r"FUROSEM|HYDROCHLOROTH|INDAPAM|SPIRONOL|TRIAMTER|CHLORTHALIDONE", "C"),
    (r"DIGOX|DIGITAL|AMIODARON", "C"),
    (r"NITROGLYC|NITRATE|GLYCERYL TRINI", "C"),
    # local anesthetics / topical
    (r"LIDOCAIN|TETRACAIN|XYLOCAIN", "N"),
    # heparins / anticoagulants
    (r"HEPARIN|ENOXAPAR|FONDAPARIN|WARFARIN|DABIGATRAN|RIVAROX|APIX", "B"),
    # erythropoiesis stimulators
    (r"EPO[E]?TIN|DARBEPO", "B"),
    # antifungal
    (r"NYSTATIN", "A"),
    # bevacizumab dose strings
    (r"BEVACIZUMAB \d", "L"),
    (r"DOCETAXEL \d|DOCETAXELUM", "L"),
    # generic 'cancer agent' free text
    (r"CHEMOTHER|NEOADJUVANT|ADJUVANT", "L"),
]

# =============================================================================
# 3. Apply mapping
# =============================================================================
def map_drug(name: str, raw_atc: str) -> tuple:
    """Return (atc_l1, source) where source ∈ {explicit, pattern, raw, oth}."""
    if not isinstance(name, str) or not name.strip():
        return ("OTH", "oth")
    n = name.strip().upper()
    if n in EXPLICIT:
        return (EXPLICIT[n], "explicit")
    for pat, atc in RULES:
        if re.search(pat, n):
            return (atc, "pattern")
    if isinstance(raw_atc, str) and raw_atc.strip():
        return (raw_atc.strip()[:1].upper(), "raw")
    return ("OTH", "oth")


def main():
    df = pd.read_csv(f"{OUT_DIR}/conmed_master_wide.csv")

    rows = []
    for _, r in df.iterrows():
        drug = r["drug"]
        n_trials = int(r["n_trials"])
        raw_atc = r.get("atc_known")
        # Strategy Z: drugs in 2+ trials use by-entity (explicit/pattern),
        # drugs in 1 trial fall back to raw if available
        atc, src = map_drug(drug, raw_atc if n_trials == 1 else None)
        rows.append({"drug": drug, "n_trials": n_trials, "total_freq": int(r["total_freq"]),
                     "BC2": int(r["BC2"]), "BC3": int(r["BC3"]), "COLO": int(r["COLO"]),
                     "PROSTATE": int(r["PROSTATE"]), "atc_l1": atc, "source": src,
                     "raw_atc_l1": str(raw_atc)[:1] if isinstance(raw_atc, str) and raw_atc else ""})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/conmed_to_atc.csv", index=False, encoding="utf-8-sig")

    print("=== Conmed → ATC L1 mapping summary ===")
    print(f"Total drugs: {len(out)}")
    print()
    print("Distribution by source:")
    print(out["source"].value_counts().to_string())
    print()
    print("Distribution by ATC L1:")
    print(out["atc_l1"].value_counts().to_string())
    print()
    print("OTH (unmappable) drugs - flagged for review:")
    oth = out[out["atc_l1"] == "OTH"]
    print(f"  count: {len(oth)}")
    print(f"  in 2+ trials (HIGH PRIORITY): {(oth['n_trials']>=2).sum()}")
    if (oth['n_trials']>=2).sum() > 0:
        print(oth[oth['n_trials']>=2][["drug","n_trials","total_freq"]].to_string(index=False))
    print()
    print("=== PRIORITY REVIEW: drugs in 4 trials (32 drugs) ===")
    pri = out[out["n_trials"] == 4].sort_values("total_freq", ascending=False)
    print(pri[["drug", "total_freq", "atc_l1", "source", "raw_atc_l1"]].to_string(index=False))


if __name__ == "__main__":
    main()
