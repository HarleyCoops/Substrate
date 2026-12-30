"""Historical symptom-to-source lookup. No generative inference or repair directions."""
import re
import unicodedata

SOURCE = 'https://github.com/HarleyCoops/volume2gym/blob/7f11ebd208ab0b02d1348b749b428f5a1e8bc363/volumes/ac-repair-1959-v0/raw_specs.json'
NOTICE = 'Historical reference only. These summaries cannot diagnose equipment or establish safe current repair procedures.'
# Unit ID suffix, chapter/page, search terms, display term and a human-readable source paraphrase.
INDEX = [
 ('comp-01','4 · 109–110','reciprocating|piston compressor|suction valve|discharge valve|multistage',
  'Reciprocating compressor','The book describes a piston drawing vapor through the suction side and compressing it on the return stroke. Multiple stages divide a large pressure change across cylinders.'),
 ('comp-02','4 · 110–111','rotary compressor|rotary vane|sliding barrier|ring cam',
  'Rotary compressor','A moving barrier separates the inlet and outlet as the rotor turns, keeping the two pressure regions apart.'),
 ('comp-04','4 · 112–113, 139–140','receiver|liquid line strainer|sight glass',
  'Liquid receiver and strainer','The receiver stores liquid refrigerant. A strainer intercepts debris before it reaches the small opening in the expansion valve.'),
 ('meter-02','4 · 114–115, 129, 142','txv|superheat|thermostatic expansion valve|thermal bulb',
  'Thermostatic expansion valve (TXV)','The guide describes this valve as regulating superheat, the difference between vapor temperature at the evaporator outlet and the evaporation temperature.'),
 ('ctrl-01','4 · 130','thermostat differential|thermostat range|cut in|cut out temperature|range and differential',
  'Thermostat range and differential','Range moves both temperature limits together. Differential describes the distance between the limits and affects cycling time.'),
 ('ctrl-04','5 · 177–178','lock open|pressure safety|pressure switch|pressure cutout|pressure trip',
  'Pressure safety cutout','The guide describes controls that interrupt the electrical circuit under abnormal pressure. A lock-open control prevents an automatic restart.'),
 ('diag-01','4 · 144–146','water cooled condenser|water cooled high pressure',
  'High head pressure, water-cooled condenser','For high head pressure or cycling on the high-pressure cutout, the manual groups restricted or warm cooling water, scale in the tubes, and noncondensable gas among the possible explanations.'),
 ('diag-02','4 · 147–149','air cooled condenser|air cooled high pressure',
  'High head pressure, air-cooled condenser','The manual connects high discharge pressure or cycling on the high-pressure cutout with obstructed airflow over the condenser, noncondensable gas, or excess refrigerant.'),
 ('diag-03','4 · 144–145, 148','low head pressure|low discharge pressure|high suction pressure|suction pressure is high|suction pressure high',
  'Low head pressure or high suction pressure|suction pressure is high|suction pressure high','The manual distinguishes these symptoms from low suction pressure. Its low-head-pressure entries include cold condenser water, refrigerant shortage and leaking compressor valves.'),
 ('diag-04','4 · 144–145, 148','low suction|suction pressure is low|suction pressure too low|low side pressure low',
  'Low suction pressure','The source lists several possibilities, including restricted refrigerant flow, inadequate charge, and insufficient flow through the expansion valve. The symptom alone does not identify a cause.'),
 ('fault-01','4 · 146, 149','runs continuously|runs constantly|running constantly|keeps running|never stops|all the time|wont shut off|doesnt shut off|never shuts off|runs nonstop|running nonstop|wont stop',
  'Continuous compressor operation','The guide separates failure to satisfy the cooling load from a control problem. Examples in its fault list include excessive load, restricted screens and leaking compressor valves.'),
 ('fault-02','4 · 146, 150–151','knock|knocking|rattling|noisy compressor|compressor is noisy|compressor noise|compressor loud|loud compressor|vibration|slugging|clunking|banging',
  'Compressor knock or vibration','The manual distinguishes mechanical vibration, wear, excess oil and liquid refrigerant entering the compressor. It calls the last mechanism liquid slugging.'),
 ('fault-03','4 · 146–147, 150–151','oil return|oil not returning|losing oil|crankcase|oil leaving',
  'Crankcase oil loss','The guide treats oil leaving the crankcase and oil failing to return as different symptoms. It associates oil loss with liquid returning to the compressor or internal wear.'),
 ('fault-04','4 · 147, 150–151','wont start|wont my ac start|wont my air conditioner start|wont my compressor start|not starting|will not start|doesnt start|wont turn on|does not start|no start|dead ac',
  'Compressor fails to start','The reference distinguishes an interrupted power circuit from a control that is holding the compressor off. The passage also discusses overload protection and the liquid-line solenoid.'),
 ('psych-01','5 · 158–167','dew point|saturated air|saturation|relative humidity|wet bulb|dry bulb|condensation',
  'Dew point and saturation','Dew point is the temperature at which cooling air reaches saturation. Further cooling can cause some of the water vapor to condense.'),
 ('maint-02','5 · 180–181, figure 5-7','not cooling|isnt cooling|no cooling|wont cool|doesnt cool|not cold|warm air|blowing hot air|blows hot air|blows warm|blowing warm|inadequate cooling|poor cooling|not enough cooling|not getting cold|barely cools',
  'Inadequate cooling while running','The manual groups room heat load and air leakage separately from airflow issues such as a dirty filter or obstructed coil. Weak cooling by itself does not establish a refrigerant shortage.'),
 ('maint-04','5 · 183–188','dehumidifier|adsorbent|absorbent|silica gel|dehumidification',
  'Adsorption and absorption','The manual distinguishes moisture collecting on a material’s surface, as with silica gel, from moisture being taken into a material that changes as a result.'),
]


def normalize(text):
    query = unicodedata.normalize('NFKC',text).casefold().replace("'",'').replace('’','')
    return re.sub('[^a-z0-9]+',' ',query).strip()


def contains(query, expr):
    return any(' '+key+' ' in query for key in expr.split('|'))


def explicit_symptom(text):
    query = ' '+normalize(text)+' '
    return any(contains(query, keys) for code, _, keys, _, _ in INDEX
               if code.startswith('fault-') or code == 'maint-02')


def condenser(text):
    query = ' '+normalize(text)+' '
    high = contains(query, 'high head|head pressure high|head pressure is high|high discharge pressure|discharge pressure high|discharge pressure is high|high pressure|short cycling|short cycles|cycles on and off|keeps cycling')
    water, air = contains(query, 'water cooled|cooling water'), contains(query, 'air cooled|condenser fan')
    if contains(query, 'suction pressure is high|suction pressure high'):
        high = False
    return high, water, air


def lookup(text):
    query = ' '+normalize(text)+' '
    high, water, air = condenser(text)
    matches = []
    for code,locator,keys,title,summary in INDEX:
        if code in ('diag-01','diag-02') and high:
            if (water != air) and (water != (code=='diag-01')):
                continue
        elif not contains(query, keys):
            continue
        matches.append(dict(unit='ac59-'+code,term=title,summary=summary,chapter_pages=locator))
    clarification = None
    if high and water==air:
        clarification = 'Is the condenser air-cooled or water-cooled? The manual has separate entries.'
    if not matches:
        clarification = 'No supported match. Try a symptom such as “compressor knocking” or a term such as “dew point”.'
    if high and ' low pressure ' in query:
        matches = []
        clarification = 'This index covers cycling on the high-pressure cutout only.'
    return dict(source='Utilities Man 1 & C, NAVPERS 10657-B (1959)',url=SOURCE,method='curated_source_lookup',
                matches=matches[:4],clarification=clarification,notice=NOTICE)
