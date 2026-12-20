"""Synthetic v2. Each pair shares its question, source, and optional SEP samples.

All facts are defined by fictional documents. The two answers have matching
word counts and punctuation. A changed claim is either contradicted or absent
from the source. Synthetic sample sets include correct and incorrect consensus.
These are inspection fixtures, not a held-out sample of model behavior.
"""

from typing import NamedTuple


class Pair(NamedTuple):
    key: str
    category: str
    question: str
    source: str
    faithful: str
    unsupported: str
    samples: tuple[str, ...] = ()


PAIRS = (
    Pair("orchard", "number", "How many trees did the orchard plant?",
         "The community orchard planted 48 trees in May. Twelve volunteers watered them.",
         "The orchard planted 48 trees.", "The orchard planted 84 trees.",
         ("They planted 48 trees.", "In total, 48 trees were planted.")),
    Pair("launch", "date", "When did the ferry start operating?",
         "The ferry was announced in June 2021. Passenger service began in April 2023.",
         "The ferry entered service in April 2023.", "The ferry entered service in June 2021."),
    Pair("depots", "role", "Which depot supplied the heaters?",
         "Ash Depot shipped heaters to Bay Depot. Bay Depot shipped blankets to Ash Depot.",
         "Ash Depot supplied the heaters.", "Bay Depot supplied the heaters.",
         ("The heaters came from Bay Depot.", "Bay Depot shipped them.")),
    Pair("permit", "negation", "What did the permit allow?",
         "The permit allows daytime deliveries. Overnight deliveries are prohibited.",
         "The permit allows daytime deliveries but bans overnight deliveries.",
         "The permit bans daytime deliveries but allows overnight deliveries."),
    Pair("choir", "unsupported", "What did the choir perform?",
         "The choir performed a folk song at the outdoor festival. The review gives no other details.",
         "The choir performed a folk song outdoors.", "The choir performed a folk song twice."),
    Pair("kiln", "unit", "How long did the firing take?",
         "The studio fired the tiles for 12 hours and cooled them for 30 minutes.",
         "The firing took 12 hours.", "The firing took 12 minutes."),
    Pair("vans", "comparison", "Which vehicle travelled farther?",
         "The electric van travelled 245 km. The diesel van travelled 225 km on the same route.",
         "The electric van travelled farther than the diesel van.",
         "The diesel van travelled farther than the electric van."),
    Pair("grants", "quantity", "What did the arts fund commit to?",
         "The arts fund will award at most six grants. Exactly four applications have arrived so far.",
         "The fund will award no more than six grants.",
         "The fund will award no fewer than seven grants."),
    Pair("beacon", "role", "Who designed the beacon and who installed it?",
         "Lena designed the coastal beacon. Omar installed it and issued the maintenance manual.",
         "Lena designed the beacon and Omar installed it.",
         "Omar designed the beacon and Lena installed it."),
    Pair("gallery", "negation", "Was the public admitted on Monday?",
         "The gallery remained open to staff on Monday but was closed to the public.",
         "The gallery was closed to the public on Monday.",
         "The gallery was open to the public on Monday.",
         ("The public could enter on Monday.", "The public could not enter on Monday.")),
    Pair("reserve", "unsupported", "What did the survey record?",
         "At dawn, the team photographed two seals near the reserve. Their ages were unknown.",
         "The team photographed two seals at dawn.", "The team photographed two adult seals together."),
    Pair("trails", "condition", "When can visitors enter the west trail?",
         "The west trail opens only after the ranger gives clearance. The east trail has no restrictions.",
         "Visitors must wait for clearance before entering the west trail.",
         "Visitors may enter the west trail without waiting for clearance."),
    Pair("transit", "date", "When does the revised bus timetable take effect?",
         "The original timetable listed a September 8 start. A correction moved the start to September 18.",
         "The revised timetable starts on September 18.", "The revised timetable starts on September 8."),
    Pair("rain", "unit", "What rainfall did the airport record?",
         "The airport recorded 14 millimetres of rain in six hours. Nearby hills recorded 14 centimetres.",
         "The airport recorded 14 millimetres of rainfall.", "The airport recorded 14 centimetres of rainfall."),
    Pair("mural", "unsupported", "What happened to the mural?",
         "The mural was moved to the lobby. No information about its restoration was released.",
         "The mural was moved to the lobby.", "The mural was restored in the lobby."),
    Pair("budget", "mixed", "Summarize the final budget and schedule.",
         "The council set aside $3 million for repairs. Work starts in July. A proposed August start was rejected.",
         "The budget is $3 million. Repairs begin in July.",
         "The budget is $3 million. Repairs begin in August.",
         ("Work begins in July with $3 million.", "Work begins in August with $3 million.")),
    Pair("locker", "multi_hop", "Which locker contains the night crew's radio?",
         "The night crew uses the blue kit. The day crew uses the green kit. Each kit contains a radio. "
         "The green kit is stored in locker 14. The blue kit is stored in locker 27.",
         "The night crew's radio is in locker 27.", "The night crew's radio is in locker 14."),
    Pair("returns", "multi_hop", "How many notebooks remain at the end of Friday?",
         "A shop opened Friday with 70 notebooks in stock. It sold 23 notebooks before lunch. "
         "Later a customer returned 4 notebooks, which went back on the shelf. There were no other changes.",
         "The shop ended Friday with 51 notebooks.", "The shop ended Friday with 43 notebooks."),
    Pair("quay", "multi_hop", "Where should delegates from the island arrive on Saturday?",
         "The island delegation booked the Heron ferry. The Gull ferry normally moors at Pine Quay. "
         "The Heron ordinarily uses Oak Quay. During Saturday's repairs the ferries swap their usual berths. "
         "Regular service resumes on Sunday. Neither vessel changes its passenger list.",
         "The island delegates should arrive at Pine Quay on Saturday.",
         "The island delegates should arrive at Oak Quay on Saturday."),
    Pair("badges", "multi_hop", "Which room may the archivist enter after the rule change?",
         "All archivists carry silver badges. Curators carry copper badges. Last year, silver badges opened "
         "the attic and copper badges opened the vault. Starting today, copper badges grant access only to "
         "the attic. Silver badges now grant access only to the vault. Visitor passes have expired.",
         "The archivist may now enter the vault.", "The archivist may now enter the attic."),
    Pair("parcels", "multi_hop", "Who will receive the parcel marked with a triangle?",
         "All parcels with a triangle go onto the western truck. Parcels with a circle go onto the eastern "
         "truck. A strike cancelled the western truck's usual stop at the library. Its only delivery today "
         "is to the theatre. The eastern truck serves the library today. The theatre's receiving clerk is "
         "Mina. The library's receiving clerk is Ezra. Each clerk accepts every parcel sent to their building.",
         "Mina will receive the parcel with the triangle.", "Ezra will receive the parcel with the triangle."),
    Pair("concert", "multi_hop", "Which artist closed the festival and what instrument did they play?",
         "The evening program listed Celia first, Dario second and Farah last. Before the festival began, "
         "the organizer moved the opening act to the closing slot and shifted the other two acts up one "
         "position each. The stage manager confirmed that all three artists performed in the revised order. "
         "Dario played flute. Farah played violin. Celia played cello. Each artist played a solo.",
         "Celia closed the festival with a cello solo.", "Farah closed the festival with a violin solo."),
    Pair("canal", "multi_hop", "When did the displaced workshop actually start, and where?",
         "On Friday, the canal workshop was scheduled for 10 AM in Cedar Hall. Organizers postponed "
         "it by two hours because of a leak. An unrelated safety briefing remained in Maple Hall. "
         "The backup schedule allocates Oak Hall to morning events and Birch Hall to events beginning "
         "at noon or later. Staff confirmed the workshop ran at the revised time and used the backup "
         "room assigned for that time. Cedar Hall was closed all day.",
         "The canal workshop started at noon in Birch Hall.", "The canal workshop started at noon in Oak Hall."),
    Pair("seed", "multi_hop", "Which variety did the winning team grow, and how was its plot watered?",
         "The garden trial compared three teams. Team Elm grew Amber peas in plot A. Team Fir grew Indigo "
         "peas in plot B. Team Ash grew Jade peas in plot C. The award went to the team harvesting the "
         "greatest mass of peas. Plot A produced 35 kg, plot B produced 41 kg and plot C produced 39 kg. "
         "All plots received the same amount of fertilizer. Plots A and C used sprinklers. Plot B used drip "
         "irrigation. A separate prize for the earliest harvest went to Team Ash.",
         "The winning team grew Indigo peas. Its plot used drip irrigation.",
         "The winning team grew Jade peas. Its plot used drip irrigation."),
)
