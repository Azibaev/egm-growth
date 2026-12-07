"""O'zgaruvchilar reestri ("ma'lumotlar pasporti").

Har bir yozuv: WDI kodi -> (qisqa nom, o'zbekcha ta'rif, birlik, dissertatsiyadagi roli).
Reestr dissertatsiya ilovasidagi ma'lumotlar pasporti jadvali uchun ham manba bo'ladi.
"""
VARIABLES = {
    # --- II bob: model ---
    "NY.GDP.MKTP.KN":    ("Y",        "YaIM, doimiy narxlarda", "so'm (doimiy)", "model"),
    "NY.GDP.MKTP.KD":    ("Y_usd",    "YaIM, doimiy narxlarda", "2015-yil AQSh dollari", "model"),
    "NY.GDP.MKTP.KD.ZG": ("gY",       "YaIM real o'sish sur'ati", "%", "model, prognoz"),
    "NY.GDP.PCAP.KD":    ("y_pc",     "Aholi jon boshiga YaIM", "2015-yil AQSh dollari", "prognoz"),
    "SL.GDP.PCAP.EM.KD": ("y_emp",    "Bir band xodimga YaIM", "2021-yil XQT dollari", "tekshiruv"),
    "NE.GDI.TOTL.ZS":    ("sK_gcf",   "Yalpi kapital jamg'arish", "% YaIM", "model (s_K)"),
    "NE.GDI.FTOT.ZS":    ("sK_gfcf",  "Asosiy kapitalga yalpi investitsiyalar", "% YaIM", "model (s_K muqobil)"),
    "SL.TLF.TOTL.IN":    ("L",        "Ishchi kuchi", "kishi", "model (L, n)"),
    "SL.EMP.TOTL.SP.ZS": ("emp_rate", "Bandlik darajasi (15+ yosh)", "%", "tekshiruv"),
    "SP.POP.TOTL":       ("pop",      "Aholi soni", "kishi", "model, prognoz"),
    "SP.POP.1564.TO":    ("pop1564",  "15–64 yoshli aholi", "kishi", "model (s_H proksi)"),
    "SE.XPD.TOTL.GD.ZS": ("edu_exp",  "Ta'limga davlat xarajatlari", "% YaIM", "model (s_H)"),
    "SE.SEC.ENRR":       ("enr_sec",  "O'rta ta'limga yalpi qamrov", "%", "model (s_H proksi)"),
    "SE.TER.ENRR":       ("enr_ter",  "Oliy ta'limga yalpi qamrov", "%", "model (s_H proksi)"),
    "NY.ADJ.DKAP.GN.ZS": ("dep_gni",  "Asosiy kapital iste'moli", "% YMD", "model (δ tekshiruvi)"),
    # --- III bob: prognoz omillari ---
    "FP.CPI.TOTL.ZG":    ("infl_cpi", "Inflyatsiya (iste'mol narxlari)", "%", "prognoz"),
    "NY.GDP.DEFL.KD.ZG": ("infl_def", "YaIM deflyatori o'zgarishi", "%", "prognoz"),
    "BX.KLT.DINV.WD.GD.ZS": ("fdi",   "To'g'ridan-to'g'ri xorijiy investitsiyalar", "% YaIM", "prognoz"),
    "NE.EXP.GNFS.ZS":    ("exp",      "Tovar va xizmatlar eksporti", "% YaIM", "prognoz"),
    "NE.IMP.GNFS.ZS":    ("imp",      "Tovar va xizmatlar importi", "% YaIM", "prognoz"),
    "BX.TRF.PWKR.DT.GD.ZS": ("remit", "Pul o'tkazmalari (olingan)", "% YaIM", "prognoz"),
    "SL.UEM.TOTL.ZS":    ("unemp",    "Ishsizlik darajasi (XMT bahosi)", "%", "prognoz"),
    "NV.AGR.TOTL.ZS":    ("agr",      "Qishloq xo'jaligi ulushi", "% YaIM", "prognoz"),
    "NV.IND.TOTL.ZS":    ("ind",      "Sanoat (qurilish bilan) ulushi", "% YaIM", "prognoz"),
    "NV.SRV.TOTL.ZS":    ("srv",      "Xizmatlar ulushi", "% YaIM", "prognoz"),
    "NY.GDS.TOTL.ZS":    ("sav",      "Yalpi ichki jamg'arma", "% YaIM", "prognoz"),
}
COUNTRIES = {"UZB": "O'zbekiston", "KAZ": "Qozog'iston", "KGZ": "Qirg'iz Respublikasi",
             "TJK": "Tojikiston", "TKM": "Turkmaniston"}
