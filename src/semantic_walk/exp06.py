"""Experiment 06: Semantic Arithmetic in 384-dim MiniLM Wikipedia Space (100% local, zero LLM)."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from semantic_walk.clients import (
    LM_STUDIO_EMBEDDING_MODEL,
    embed_texts,
    make_lm_studio_client,
)
from semantic_walk.corpus import Corpus
from semantic_walk.walk import EXCERPT_LENGTH, parse_title_and_excerpt

EXP06_DIR = Path("experiments/06")
EXP06_SEED = 2026121706
EXP06_BOOTSTRAP_RESAMPLES = 10_000

ALPHA_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
SWEEP_ALPHAS: tuple[float, ...] = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
BETA_GRID: tuple[float, ...] = (0.3, 0.5, 0.7, 1.0)
REPRESENTATIONS: tuple[str, ...] = ("article", "title", "phrase")

CONCEPTUAL_AXES: tuple[str, ...] = ("D1", "D2", "D3", "D4", "D5", "D6")
CONTROL_AXES: tuple[str, ...] = ("D7", "D8")
ALL_AXES: tuple[str, ...] = (*CONCEPTUAL_AXES, *CONTROL_AXES)

AXIS_METADATA: dict[str, dict[str, str]] = {
    "D1": {"name": "Individual -> Collective", "short": "collective", "role": "conceptual"},
    "D2": {"name": "Static -> Dynamic", "short": "dynamic", "role": "conceptual"},
    "D3": {"name": "Centralized -> Distributed", "short": "distributed", "role": "conceptual"},
    "D4": {"name": "Natural -> Artificial", "short": "artificial", "role": "conceptual"},
    "D5": {"name": "Concrete -> Abstract", "short": "abstract", "role": "conceptual"},
    "D6": {"name": "Competition -> Cooperation", "short": "cooperation", "role": "conceptual"},
    "D7": {"name": "Country -> Capital", "short": "capital", "role": "positive_control"},
    "D8": {"name": "Field -> Practitioner", "short": "practitioner", "role": "positive_control"},
}


@dataclass(frozen=True, slots=True)
class PairSpec:
    pair_id: str
    axis: str
    domain: str
    a_corpus_id: str
    a_title: str
    a_phrase: str
    b_corpus_id: str
    b_title: str
    b_phrase: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AnchorSpec:
    anchor_id: str
    corpus_id: str
    title: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CompositionSpec:
    recipe_id: str
    label: str
    anchor_corpus_id: str
    anchor_title: str
    weights: dict[str, float]  # axis -> signed weight (e.g. {"D1": 0.7, "D3": 0.4, "D2": 0.3})
    target_corpus_id: str
    target_title: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Frozen-ready Dataset: 8 Axes x 4 Domains x 3 Pairs = 96 Verified Pairs
# ---------------------------------------------------------------------------
EXP06_PAIRS: tuple[PairSpec, ...] = (
    # D1: Individual -> Collective
    PairSpec("D1_01", "D1", "nature_cosmos", "72992", "Tree", "a single tree", "22374", "Forest", "a dense forest of many trees"),
    PairSpec("D1_02", "D1", "nature_cosmos", "192256", "Star", "a single star in space", "7548", "Galaxy", "a galaxy containing billions of stars"),
    PairSpec("D1_03", "D1", "nature_cosmos", "120058", "Island", "a single isolated island", "49069", "Archipelago", "an archipelago chain of many islands"),
    PairSpec("D1_04", "D1", "biology", "57666", "Cell", "a single living biological cell", "166782", "Organism", "a multicellular living organism"),
    PairSpec("D1_05", "D1", "biology", "202107", "Bee", "a single individual honeybee", "197281", "Swarm", "a large collective swarm of insects"),
    PairSpec("D1_06", "D1", "biology", "136078", "Neuron", "a single individual nerve cell", "74674", "Brain", "a whole brain network of neurons"),
    PairSpec("D1_07", "D1", "music_arts", "138179", "Musician", "a solo individual musician", "199816", "Orchestra", "a full collective symphony orchestra"),
    PairSpec("D1_08", "D1", "music_arts", "44832", "Singer", "a solo individual singer", "176640", "Choir (music)", "a collective choir singing together"),
    PairSpec("D1_09", "D1", "music_arts", "124765", "Musical note", "a single musical note", "22496", "Chord", "a musical chord of notes played together"),
    PairSpec("D1_10", "D1", "objects_built", "40413", "Book", "a single printed book", "94088", "Library", "a library housing a collection of books"),
    PairSpec("D1_11", "D1", "objects_built", "125266", "House", "a single individual house", "117810", "Village", "a village settlement of many houses"),
    PairSpec("D1_12", "D1", "objects_built", "54002", "Brick", "a single clay building brick", "160416", "Wall", "a solid wall built from many bricks"),

    # D2: Static -> Dynamic
    PairSpec("D2_01", "D2", "visual_arts", "31024", "Photography", "still photography capturing a frozen image", "22112", "Movie", "a motion picture movie with moving images"),
    PairSpec("D2_02", "D2", "visual_arts", "12811", "Painting", "a static still painting on canvas", "68257", "Animation", "dynamic animation bringing drawings into motion"),
    PairSpec("D2_03", "D2", "visual_arts", "149396", "Sculpture", "a stationary carved stone sculpture", "83964", "Dance", "a human body moving expressively in dance"),
    PairSpec("D2_04", "D2", "earth_physics", "9175", "Lake", "still standing water held in a lake", "123483", "Stream", "flowing water continuously moving in a stream"),
    PairSpec("D2_05", "D2", "earth_physics", "64462", "Glacier", "a frozen motionless mountain glacier", "32373", "Avalanche", "a fast rushing snow avalanche in motion"),
    PairSpec("D2_06", "D2", "earth_physics", "209017", "Potential energy", "stored static potential energy at rest", "113209", "Kinetic energy", "active kinetic energy of physical motion"),
    PairSpec("D2_07", "D2", "human_life", "117692", "Sleep", "resting motionless in quiet sleep", "145443", "Running", "active rapid physical running in motion"),
    PairSpec("D2_08", "D2", "human_life", "35989", "Human settlement", "a fixed permanent stationary human settlement", "166471", "Nomad", "nomadic people continuously moving between places"),
    PairSpec("D2_09", "D2", "human_life", "60775", "Monument", "a fixed permanent stationary stone monument", "206200", "Parade", "a lively moving parade marching through streets"),
    PairSpec("D2_10", "D2", "plans_execution", "151201", "Blueprint", "a static architectural blueprint on paper", "37618", "Construction", "active ongoing building construction"),
    PairSpec("D2_11", "D2", "plans_execution", "89347", "Recipe", "a written static cooking recipe", "137665", "Cooking", "the active dynamic process of cooking food"),
    PairSpec("D2_12", "D2", "plans_execution", "4463", "Sheet music", "static printed sheet music on a page", "91766", "Concert", "a live unfolding musical concert performance"),

    # D3: Centralized -> Distributed (structural centralization vs. decentralization)
    PairSpec("D3_01", "D3", "computing_info", "128506", "Mainframe computer", "a single centralized mainframe computer", "18969", "Distributed computing", "distributed computing spread across many computers"),
    PairSpec("D3_02", "D3", "computing_info", "86081", "Star network", "a centralized star network with one central hub", "110432", "Mesh networking", "a decentralized mesh network connecting nodes directly"),
    PairSpec("D3_03", "D3", "computing_info", "22094", "Database", "a centrally controlled single database", "40824", "Blockchain", "a distributed blockchain ledger across many nodes"),
    PairSpec("D3_04", "D3", "media_knowledge", "87088", "Encyclopedia", "a centrally edited authoritative encyclopedia", "213451", "Wiki", "a distributed wiki edited collaboratively by many users"),
    PairSpec("D3_05", "D3", "media_knowledge", "42138", "Broadcasting", "one-to-many centralized broadcasting from a single station", "35245", "Internet", "a decentralized global packet-switched internet"),
    PairSpec("D3_06", "D3", "media_knowledge", "214283", "Newspaper", "a centrally published print newspaper", "137671", "Blog", "independent distributed personal blogs published anywhere"),
    PairSpec("D3_07", "D3", "governance_structure", "170599", "Unitary state", "a unitary state governed from one central authority", "87684", "Federation", "a federation dividing authority across self-governing regions"),
    PairSpec("D3_08", "D3", "governance_structure", "91313", "Empire", "a centralized empire ruled from one imperial center", "115275", "Confederation", "a decentralized confederation of autonomous member states"),
    PairSpec("D3_09", "D3", "governance_structure", "195956", "Capital city", "national administration concentrated in a capital city", "211492", "Local government", "decentralized local government in towns and municipalities"),
    PairSpec("D3_10", "D3", "economy_infrastructure", "131827", "Command economy", "a centrally planned state command economy", "10204", "Market economy", "a decentralized market economy of distributed buyers and sellers"),
    PairSpec("D3_11", "D3", "economy_infrastructure", "90198", "Central bank", "money controlled by a single central bank", "100656", "Cryptocurrency", "a decentralized digital cryptocurrency without a central bank"),
    PairSpec("D3_12", "D3", "economy_infrastructure", "199509", "Power station", "electricity generated at one centralized power station", "104675", "Smart grid", "a distributed two-way smart electrical grid"),

    # D4: Natural -> Artificial
    PairSpec("D4_01", "D4", "locomotion_machines", "47567", "Eagle", "a natural flying eagle bird", "179905", "Airplane", "a human-built artificial fixed-wing airplane"),
    PairSpec("D4_02", "D4", "locomotion_machines", "53876", "Fish", "a natural swimming underwater fish", "164725", "Submarine", "an artificial engineered underwater submarine"),
    PairSpec("D4_03", "D4", "locomotion_machines", "43376", "Horse", "a natural living horse for travel", "105600", "Automobile", "an artificial motorized wheeled automobile"),
    PairSpec("D4_04", "D4", "materials", "78698", "Silk", "natural biological silk fiber from silkworms", "157742", "Nylon", "synthetic artificial manufactured nylon fiber"),
    PairSpec("D4_05", "D4", "materials", "135573", "Cotton", "natural plant cotton textile fiber", "190676", "Polyester", "synthetic artificial manufactured polyester fiber"),
    PairSpec("D4_06", "D4", "materials", "99111", "Wood", "natural biological wood grown in trees", "81208", "Plastic", "synthetic artificial manufactured plastic polymer"),
    PairSpec("D4_07", "D4", "landscape_environment", "62501", "Cave", "a natural rock cave shelter in earth", "199736", "Building", "an artificial human-constructed enclosed building"),
    PairSpec("D4_08", "D4", "landscape_environment", "151042", "Sunlight", "natural daytime sunlight from the sun", "41013", "Light bulb", "artificial electric illumination from a light bulb"),
    PairSpec("D4_09", "D4", "landscape_environment", "115113", "Rain", "natural rainfall watering the ground", "141245", "Irrigation", "artificial engineered irrigation supplying water to crops"),
    PairSpec("D4_10", "D4", "anatomy_sensing", "204649", "Eye", "a natural biological visual eye", "180517", "Camera", "an artificial optical camera device"),
    PairSpec("D4_11", "D4", "anatomy_sensing", "74674", "Brain", "a natural biological thinking brain", "96666", "Computer", "an artificial electronic computing machine"),
    PairSpec("D4_12", "D4", "anatomy_sensing", "61690", "Hand", "a natural biological human hand", "42611", "Prosthesis", "an artificial engineered prosthetic limb"),

    # D5: Concrete -> Abstract
    PairSpec("D5_01", "D5", "economics_finance", "26848", "Coin", "a tangible physical metal coin", "99209", "Currency", "the abstract monetary system of currency"),
    PairSpec("D5_02", "D5", "economics_finance", "212348", "Gold", "a physical bar of tangible gold metal", "52411", "Wealth", "the abstract economic concept of wealth"),
    PairSpec("D5_03", "D5", "economics_finance", "85659", "Receipt", "a physical printed paper receipt", "197588", "Accounting", "the abstract discipline of financial accounting"),
    PairSpec("D5_04", "D5", "science_measurement", "118458", "Ruler", "a tangible physical measuring ruler", "38270", "Length", "the abstract geometric quantity of length"),
    PairSpec("D5_05", "D5", "science_measurement", "106813", "Clock", "a physical ticking mechanical clock", "45422", "Time", "the abstract dimension of time"),
    PairSpec("D5_06", "D5", "science_measurement", "148861", "Thermometer", "a physical glass thermometer instrument", "23608", "Temperature", "the abstract physical quantity of temperature"),
    PairSpec("D5_07", "D5", "knowledge_language", "40413", "Book", "a physical paper book object", "28887", "Literature", "the abstract artistic field of literature"),
    PairSpec("D5_08", "D5", "knowledge_language", "214850", "Word", "a concrete written or spoken word", "50188", "Meaning", "the abstract semantic concept of meaning"),
    PairSpec("D5_09", "D5", "knowledge_language", "189721", "Experiment", "a concrete physical laboratory experiment", "151419", "Science", "the abstract systematic enterprise of science"),
    PairSpec("D5_10", "D5", "society_institutions", "68060", "Flag", "a physical cloth national flag", "142109", "Patriotism", "the abstract feeling of patriotism"),
    PairSpec("D5_11", "D5", "society_institutions", "168649", "Crown", "a physical jeweled royal crown", "35392", "Authority", "the abstract political concept of authority"),
    PairSpec("D5_12", "D5", "society_institutions", "46722", "Border", "a physical geographic boundary line", "164675", "Sovereignty", "the abstract political principle of sovereignty"),

    # D6: Competition -> Cooperation
    PairSpec("D6_01", "D6", "interpersonal_social", "129931", "Rival", "a competing rival trying to beat another", "46373", "Partnership", "a cooperative partnership working together"),
    PairSpec("D6_02", "D6", "interpersonal_social", "20408", "Debate", "an adversarial debate competing to win", "74647", "Consensus", "cooperative consensus built through mutual agreement"),
    PairSpec("D6_03", "D6", "interpersonal_social", "99620", "Selfishness", "self-interested competitive selfishness", "9307", "Altruism", "cooperative altruism helping others"),
    PairSpec("D6_04", "D6", "geopolitics_diplomacy", "92206", "War", "hostile armed war between opposing sides", "114835", "Peace", "cooperative peace without conflict"),
    PairSpec("D6_05", "D6", "geopolitics_diplomacy", "138970", "Invasion", "aggressive military invasion of another country", "132786", "Diplomacy", "cooperative international diplomacy between nations"),
    PairSpec("D6_06", "D6", "geopolitics_diplomacy", "83265", "Embargo", "a hostile economic trade embargo", "168183", "Treaty", "a cooperative formal treaty agreement"),
    PairSpec("D6_07", "D6", "economy_law", "70524", "Lawsuit", "an adversarial court lawsuit battle", "52773", "Negotiation", "cooperative mutual negotiation to reach agreement"),
    PairSpec("D6_08", "D6", "economy_law", "147976", "Monopoly", "a competitive monopoly excluding all rivals", "64599", "Cooperative", "a member-owned cooperative sharing benefits"),
    PairSpec("D6_09", "D6", "economy_law", "125128", "Boycott", "an adversarial boycott refusing commerce", "50196", "Trade", "mutually beneficial voluntary economic trade"),
    PairSpec("D6_10", "D6", "biology_games", "161375", "Predation", "ecological predation where one animal hunts another", "105873", "Mutualism", "ecological mutualism where both species help each other"),
    PairSpec("D6_11", "D6", "biology_games", "16482", "Parasitism", "exploitative one-sided biological parasitism", "154401", "Symbiosis", "close mutually beneficial biological symbiosis"),
    PairSpec("D6_12", "D6", "biology_games", "48080", "Duel", "a one-on-one competitive duel between opponents", "58373", "Teamwork", "collaborative teamwork toward a shared goal"),

    # D7 (Positive Control 1): Country -> Capital
    PairSpec("D7_01", "D7", "europe", "214653", "France", "the country of France", "78956", "Paris", "Paris, the capital city of France"),
    PairSpec("D7_02", "D7", "europe", "87998", "Germany", "the country of Germany", "212821", "Berlin", "Berlin, the capital city of Germany"),
    PairSpec("D7_03", "D7", "europe", "20427", "Italy", "the country of Italy", "94450", "Rome", "Rome, the capital city of Italy"),
    PairSpec("D7_04", "D7", "asia", "205527", "China", "the country of China", "86355", "Beijing", "Beijing, the capital city of China"),
    PairSpec("D7_05", "D7", "asia", "179270", "South Korea", "the country of South Korea", "96569", "Seoul", "Seoul, the capital city of South Korea"),
    PairSpec("D7_06", "D7", "asia", "165142", "Thailand", "the country of Thailand", "213924", "Bangkok", "Bangkok, the capital city of Thailand"),
    PairSpec("D7_07", "D7", "americas", "25173", "Canada", "the country of Canada", "67309", "Ottawa", "Ottawa, the capital city of Canada"),
    PairSpec("D7_08", "D7", "americas", "137214", "Mexico", "the country of Mexico", "37940", "Mexico City", "Mexico City, the capital city of Mexico"),
    PairSpec("D7_09", "D7", "americas", "202795", "Argentina", "the country of Argentina", "167294", "Buenos Aires", "Buenos Aires, the capital city of Argentina"),
    PairSpec("D7_10", "D7", "africa_oceania", "210241", "Egypt", "the country of Egypt", "100600", "Cairo", "Cairo, the capital city of Egypt"),
    PairSpec("D7_11", "D7", "africa_oceania", "158280", "Kenya", "the country of Kenya", "147303", "Nairobi", "Nairobi, the capital city of Kenya"),
    PairSpec("D7_12", "D7", "africa_oceania", "89970", "Australia", "the country of Australia", "65547", "Canberra", "Canberra, the capital city of Australia"),

    # D8 (Positive Control 2): Field -> Practitioner
    PairSpec("D8_01", "D8", "natural_science", "45440", "Physics", "the scientific field of physics", "147302", "Physicist", "a physicist who practices physics"),
    PairSpec("D8_02", "D8", "natural_science", "106366", "Chemistry", "the scientific field of chemistry", "103335", "Chemist", "a chemist who practices chemistry"),
    PairSpec("D8_03", "D8", "natural_science", "176341", "Biology", "the scientific field of biology", "22915", "Biologist", "a biologist who studies living things"),
    PairSpec("D8_04", "D8", "formal_social", "63476", "Mathematics", "the discipline of mathematics", "197506", "Mathematician", "a mathematician who works in mathematics"),
    PairSpec("D8_05", "D8", "formal_social", "59192", "History", "the academic discipline of history", "66853", "Historian", "a historian who studies and writes history"),
    PairSpec("D8_06", "D8", "formal_social", "43328", "Economics", "the social science of economics", "122473", "Economist", "an economist who studies economics"),
    PairSpec("D8_07", "D8", "applied_profession", "59195", "Medicine", "the medical profession of medicine", "89294", "Doctor", "a medical doctor who treats patients"),
    PairSpec("D8_08", "D8", "applied_profession", "66949", "Law", "the legal profession of law", "175418", "Lawyer", "a lawyer who practices law"),
    PairSpec("D8_09", "D8", "applied_profession", "137665", "Cooking", "the culinary craft of cooking", "89371", "Chef", "a professional chef who cooks food"),
    PairSpec("D8_10", "D8", "arts_media", "26258", "Poetry", "the literary art of poetry", "41184", "Poet", "a poet who writes poetry"),
    PairSpec("D8_11", "D8", "arts_media", "60939", "Journalism", "the profession of journalism", "127434", "Journalist", "a journalist who reports news"),
    PairSpec("D8_12", "D8", "arts_media", "29607", "Piano", "the musical instrument piano", "67765", "Pianist", "a pianist who plays the piano"),
)

# 13 Neutral Steering Anchors (12 Exp 01 anchors + Game)
EXP06_STEERING_ANCHORS: tuple[AnchorSpec, ...] = (
    AnchorSpec("A01", "27404", "Gravity"),
    AnchorSpec("A02", "63568", "Democracy"),
    AnchorSpec("A03", "194461", "Fermentation"),
    AnchorSpec("A04", "64803", "Loneliness"),
    AnchorSpec("A05", "144798", "Recursion"),
    AnchorSpec("A06", "154401", "Symbiosis"),
    AnchorSpec("A07", "99209", "Currency"),
    AnchorSpec("A08", "178379", "Camouflage"),
    AnchorSpec("A09", "112390", "Entropy"),
    AnchorSpec("A10", "208048", "Memory"),
    AnchorSpec("A11", "77740", "Coral reef"),
    AnchorSpec("A12", "61590", "Clockwork"),
    AnchorSpec("A13", "162326", "Game"),
)

# 16 Pre-registered Blind Compositional Recipes (ZERO targets overlap with any D1-D8 B-pole)
EXP06_COMPOSITIONS: tuple[CompositionSpec, ...] = (
    CompositionSpec(
        "C01", "Game + 0.7*collective + 0.4*distributed + 0.3*dynamic",
        "162326", "Game", {"D1": 0.7, "D3": 0.4, "D2": 0.3},
        "132726", "Massively multiplayer online game",
        "Canonical motivating recipe: collective, distributed, dynamic game",
    ),
    CompositionSpec(
        "C02", "Book + 0.6*distributed + 0.5*cooperation + 0.4*collective",
        "40413", "Book", {"D3": 0.6, "D6": 0.5, "D1": 0.4},
        "35567", "Wikipedia",
        "Collaboratively edited, distributed collective knowledge book",
    ),
    CompositionSpec(
        "C03", "Road + 0.6*collective + 0.5*cooperation",
        "17503", "Road", {"D1": 0.6, "D6": 0.5},
        "181523", "Public transport",
        "Shared collective transit along roads",
    ),
    CompositionSpec(
        "C04", "Science + 0.6*collective + 0.5*distributed + 0.4*cooperation",
        "151419", "Science", {"D1": 0.6, "D3": 0.5, "D6": 0.4},
        "200900", "Citizen science",
        "Public, distributed cooperative scientific inquiry",
    ),
    CompositionSpec(
        "C05", "Bank + 0.6*collective + 0.6*cooperation",
        "201629", "Bank", {"D1": 0.6, "D6": 0.6},
        "122779", "Credit union",
        "Member-owned cooperative banking institution",
    ),
    CompositionSpec(
        "C06", "Currency + 0.7*distributed + 0.4*artificial",
        "99209", "Currency", {"D3": 0.7, "D4": 0.4},
        "93127", "Bitcoin",
        "Decentralized engineered digital currency",
    ),
    CompositionSpec(
        "C07", "Music + 0.6*dynamic + 0.5*cooperation + 0.3*distributed",
        "167665", "Music", {"D2": 0.6, "D6": 0.5, "D3": 0.3},
        "105675", "Jazz",
        "Improvisational, dynamically interacting decentralized ensemble music",
    ),
    CompositionSpec(
        "C08", "Shop + 0.6*collective + 0.5*distributed",
        "217231", "Shop", {"D1": 0.6, "D3": 0.5},
        "107261", "Bazaar",
        "Collective decentralized marketplace of many small stalls",
    ),
    CompositionSpec(
        "C09", "City + 0.6*artificial + 0.4*distributed + 0.4*dynamic",
        "73048", "City", {"D4": 0.6, "D3": 0.4, "D2": 0.4},
        "89803", "Smart city",
        "Sensor-networked, artificially instrumented adaptive city",
    ),
    CompositionSpec(
        "C10", "Ant + 0.6*collective + 0.6*artificial + 0.4*distributed",
        "34783", "Ant", {"D1": 0.6, "D4": 0.6, "D3": 0.4},
        "153941", "Swarm intelligence",
        "Artificial distributed collective intelligence inspired by social insects",
    ),
    CompositionSpec(
        "C11", "Theatre + 0.6*collective + 0.5*dynamic",
        "197089", "Theatre", {"D1": 0.6, "D2": 0.5},
        "138330", "Carnival",
        "Participatory collective street festival in motion",
    ),
    CompositionSpec(
        "C12", "Meal + 0.6*collective + 0.6*cooperation",
        "107569", "Meal", {"D1": 0.6, "D6": 0.6},
        "216330", "Potluck",
        "Collective cooperative meal where everyone brings a shared dish",
    ),
    CompositionSpec(
        "C13", "Software + 0.6*distributed + 0.6*cooperation",
        "196179", "Software", {"D3": 0.6, "D6": 0.6},
        "136507", "Open source",
        "Distributed collaborative software development",
    ),
    CompositionSpec(
        "C14", "Dance + 0.6*collective + 0.5*distributed + 0.4*dynamic",
        "83964", "Dance", {"D1": 0.6, "D3": 0.5, "D2": 0.4},
        "2297", "Flash mob",
        "Spontaneous decentralized collective public performance",
    ),
    CompositionSpec(
        "C15", "Airplane + 0.6*collective - 0.5*distributed + 0.4*dynamic",
        "179905", "Airplane", {"D1": 0.6, "D3": -0.5, "D2": 0.4},
        "117697", "Air traffic control",
        "Centralized (-D3) dynamic coordination of collective aircraft",
    ),
    CompositionSpec(
        "C16", "Computer + 0.6*abstract + 0.5*artificial",
        "96666", "Computer", {"D5": 0.6, "D4": 0.5},
        "126780", "Artificial intelligence",
        "Abstract artificial cognition implemented on computers",
    ),
)


# ---------------------------------------------------------------------------
# Pure Vector & Statistical Math Helpers
# ---------------------------------------------------------------------------
def l2_normalize(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / n if n > 0.0 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return arr / norms


def estimate_direction(
    a_vecs: np.ndarray,
    b_vecs: np.ndarray,
    *,
    method: str = "mean_unit_diff",
) -> np.ndarray:
    """Estimate a unit direction vector from paired (a, b) matrices of shape (K, D)."""
    diffs = np.asarray(b_vecs, dtype=np.float64) - np.asarray(a_vecs, dtype=np.float64)
    if method == "mean_unit_diff":
        unit_diffs = l2_normalize(diffs)
        return l2_normalize(unit_diffs.mean(axis=0))
    if method == "raw_centroid":
        return l2_normalize(diffs.mean(axis=0))
    if method == "pca1":
        # Top right singular vector of uncentered diffs; orient so v^T mean_diff >= 0
        # (if exact 0, orient so first nonzero coordinate is positive).
        _, _, vt = np.linalg.svd(diffs, full_matrices=False)
        v = vt[0].copy()
        dot = float(np.dot(v, diffs.mean(axis=0)))
        if dot < 0.0:
            v = -v
        elif dot == 0.0:
            nz = np.flatnonzero(np.abs(v) > 1e-12)
            if len(nz) > 0 and v[nz[0]] < 0.0:
                v = -v
        return l2_normalize(v)
    if method == "target_pole_only":
        return l2_normalize(np.asarray(b_vecs, dtype=np.float64).mean(axis=0))
    if method == "source_pole_only":
        return l2_normalize(np.asarray(a_vecs, dtype=np.float64).mean(axis=0))
    raise ValueError(f"Unknown direction estimator: {method!r}")


def compose_query(
    anchor: np.ndarray,
    directions: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    mode: str = "normalized",
    beta: float = 0.5,
) -> np.ndarray:
    """Construct a unit query vector from anchor + weighted directions.

    Modes:
      - 'raw': normalize(a + sum_j w_j v_j)
      - 'normalized': s = sum_j w_j v_j; normalize(a + beta * s / ||s||)
      - 'orthogonalized': Gram-Schmidt orthogonalize v_j (in input order), form weighted sum,
        then normalize(a + beta * s_orth / ||s_orth||).
    """
    a = l2_normalize(anchor)
    dirs = [l2_normalize(d) for d in directions]
    w = [float(x) for x in weights]
    if mode == "raw":
        s = np.sum([wi * di for wi, di in zip(w, dirs, strict=True)], axis=0)
        return l2_normalize(a + s)
    if mode == "normalized":
        s = np.sum([wi * di for wi, di in zip(w, dirs, strict=True)], axis=0)
        return l2_normalize(a + float(beta) * l2_normalize(s))
    if mode == "orthogonalized":
        orth_dirs: list[np.ndarray] = []
        for d in dirs:
            u = d.copy()
            for prev in orth_dirs:
                u = u - float(np.dot(u, prev)) * prev
            orth_dirs.append(l2_normalize(u))
        s = np.sum([wi * di for wi, di in zip(w, orth_dirs, strict=True)], axis=0)
        return l2_normalize(a + float(beta) * l2_normalize(s))
    raise ValueError(f"Unknown composition mode: {mode!r}")


def exact_sign_flip_consistency(a_vecs: np.ndarray, b_vecs: np.ndarray) -> dict[str, Any]:
    """Compute LOPO directional consistency and exact 2^K sign-flip permutation p-value.

    Using u_i = normalize(b_i - a_i), the LOPO alignment statistic is:
        T(s) = (1/K) sum_i cos(s_i u_i, normalize(sum_{j != i} s_j u_j))
    Enumerating all 2^K sign vectors s in {-1, +1}^K yields an exact null distribution
    that avoids the raw-centroid target-permutation invariance trap sum(b_pi(i) - a_i) == sum(b_i - a_i).
    """
    u = l2_normalize(np.asarray(b_vecs, dtype=np.float64) - np.asarray(a_vecs, dtype=np.float64))
    k = u.shape[0]
    if k > 14:
        raise ValueError(f"Exact 2^K enumeration intended for K<=14, got {k}")

    # Precompute Gram matrix G = U @ U.T (K x K)
    g = u @ u.T
    # All 2^K sign vectors (+1 / -1)
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=k)), dtype=np.float64)  # (2^K, K)
    # Because T(-s) == T(s), enumerating all 2^K gives identical proportions to half-space
    # For each s: dot_i = s_i * sum_{j!=i} s_j g_{ij} = (s_i * (G s)_i - g_{ii})
    # And ||sum_{j!=i} s_j u_j||^2 = s^T G s - 2 s_i (G s)_i + g_{ii}
    gs = signs @ g  # (M, K)
    total_norm2 = np.sum(signs * gs, axis=1, keepdims=True)  # (M, 1)
    s_gs = signs * gs  # (M, K)
    diag_g = np.diag(g)[None, :]  # (1, K), all 1.0 for unit vectors
    num = s_gs - diag_g
    denom2 = np.maximum(total_norm2 - 2.0 * s_gs + diag_g, 1e-18)
    lopo_cos_all = num / np.sqrt(denom2)  # (M, K)
    stats_all = lopo_cos_all.mean(axis=1)  # (M,)

    # Observed vector is all +1s (last entry of product((-1, 1), repeat=k))
    obs_cos_per_pair = lopo_cos_all[-1]
    obs_stat = float(stats_all[-1])
    p_exact_one_sided = float(np.mean(stats_all >= obs_stat - 1e-12))
    return {
        "n_pairs": int(k),
        "n_exact_flips": int(len(stats_all)),
        "lopo_mean_cos": obs_stat,
        "lopo_per_pair_cos": [float(x) for x in obs_cos_per_pair],
        "null_mean": float(stats_all.mean()),
        "null_std": float(stats_all.std(ddof=0)),
        "null_p95": float(np.quantile(stats_all, 0.95)),
        "exact_sign_flip_p": p_exact_one_sided,
    }


def compute_compositional_novelty_n10(
    top10_composite: Sequence[int],
    top50_anchor: Sequence[int],
    top50_constituents: Sequence[Sequence[int]],
) -> float:
    """Compute N_10 = |R_10(q) \\ (R_50(a) U Union_i R_50(q_i))| / 10."""
    known: set[int] = set(int(x) for x in top50_anchor)
    for lst in top50_constituents:
        known.update(int(x) for x in lst)
    novel = [int(x) for x in top10_composite[:10] if int(x) not in known]
    return float(len(novel) / max(len(top10_composite[:10]), 1))


def paired_bootstrap_mean(
    values: Sequence[float] | np.ndarray,
    *,
    seed: int = EXP06_SEED,
    n_resamples: int = EXP06_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "median": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "ci95": [float(lo), float(hi)],
        "n": int(len(arr)),
        "prop_positive": float(np.mean(arr > 0.0)),
    }


def cluster_bootstrap_mean(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[str],
    *,
    seed: int = EXP06_SEED,
    n_resamples: int = EXP06_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Paired bootstrap resampling whole clusters (e.g., domains) with replacement."""
    arr = np.asarray(values, dtype=np.float64)
    cl = np.asarray(clusters)
    uniq = sorted(set(cl.tolist()))
    groups = [arr[cl == c] for c in uniq]
    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    idx = rng.integers(0, len(groups), size=(n_resamples, len(groups)))
    bmeans = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        sample = np.concatenate([groups[i] for i in idx[b]])
        bmeans[b] = float(sample.mean())
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "ci95": [float(lo), float(hi)],
        "n": int(len(arr)),
        "n_clusters": int(len(uniq)),
        "prop_positive": float(np.mean(arr > 0.0)),
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Retrieval Against 224,482-Article Corpus
# ---------------------------------------------------------------------------
def rank_target_for_queries(
    corpus_emb: np.ndarray,
    queries: np.ndarray,
    target_indices: Sequence[int],
    exclude_indices: Sequence[Sequence[int]],
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute exact 1-based cosine-similarity rank of target_indices[i] for queries[i].

    Ties are broken conservatively by counting strictly greater similarities + 1.
    Batched to keep memory bounded even for thousands of nested-CV queries.
    """
    q32 = np.asarray(l2_normalize(queries), dtype=np.float32)
    q_count = len(target_indices)
    ranks = np.empty(q_count, dtype=np.int64)
    for start in range(0, q_count, batch_size):
        end = min(start + batch_size, q_count)
        sims = corpus_emb @ q32[start:end].T  # (N, B)
        for offset in range(end - start):
            i = start + offset
            t_idx = target_indices[i]
            excl = exclude_indices[i]
            col = sims[:, offset]
            t_sim = col[t_idx]
            greater = int(np.sum(col > t_sim))
            for e in excl:
                if e != t_idx and col[e] > t_sim:
                    greater -= 1
            ranks[i] = greater + 1
    return ranks


def rank_targets_across_alphas(
    base_sims: np.ndarray,
    dir_sims: np.ndarray,
    alphas: Sequence[float],
    target_indices: Sequence[int],
    exclude_indices: Sequence[Sequence[int]],
) -> np.ndarray:
    """Rank target_indices[i] for normalize(a_i + alpha * d_i) across all alphas simultaneously.

    Uses linearity: corpus @ (a + alpha * d) = (corpus @ a) + alpha * (corpus @ d), since dividing
    by positive norm ||a + alpha * d|| preserves exact rank order.
    Returns integer array of shape (len(alphas), len(target_indices)).
    """
    n_q = len(target_indices)
    out = np.empty((len(alphas), n_q), dtype=np.int64)
    for a_i, alpha in enumerate(alphas):
        a_f32 = np.float32(alpha)
        for q_i in range(n_q):
            col = base_sims[:, q_i] + a_f32 * dir_sims[:, q_i]
            t_idx = target_indices[q_i]
            t_sim = col[t_idx]
            greater = int(np.sum(col > t_sim))
            for e in exclude_indices[q_i]:
                if e != t_idx and col[e] > t_sim:
                    greater -= 1
            out[a_i, q_i] = greater + 1
    return out


def filter_pair_indices_excluding_anchor(
    indices: Sequence[int],
    pairs: Sequence[PairSpec],
    anchor_corpus_id: str,
) -> list[int]:
    """Exclude any training pair containing anchor_corpus_id as either source (A) or target (B)."""
    return [
        i
        for i in indices
        if pairs[i].a_corpus_id != anchor_corpus_id and pairs[i].b_corpus_id != anchor_corpus_id
    ]


def topk_indices_for_queries(
    corpus_emb: np.ndarray,
    queries: np.ndarray,
    *,
    k: int = 50,
    exclude_indices: Sequence[Sequence[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact sorted top-k corpus indices and cosine similarities for each query row."""
    q32 = np.asarray(l2_normalize(queries), dtype=np.float32)
    sims = corpus_emb @ q32.T  # (N, Q)
    q_count = q32.shape[0]
    out_idx = np.empty((q_count, k), dtype=np.int64)
    out_sim = np.empty((q_count, k), dtype=np.float32)
    for i in range(q_count):
        col = sims[:, i].copy()
        if exclude_indices is not None:
            for e in exclude_indices[i]:
                col[e] = -2.0
        part = np.argpartition(col, -k)[-k:]
        order = part[np.argsort(-col[part])]
        out_idx[i] = order
        out_sim[i] = col[order]
    return out_idx, out_sim


# ---------------------------------------------------------------------------
# Pre-Freeze Verification & Representation Vector Construction
# ---------------------------------------------------------------------------
def verify_exp06_specs_against_corpus(
    corpus: Corpus,
    *,
    pairs: Sequence[PairSpec] = EXP06_PAIRS,
    anchors: Sequence[AnchorSpec] = EXP06_STEERING_ANCHORS,
    compositions: Sequence[CompositionSpec] = EXP06_COMPOSITIONS,
) -> dict[str, Any]:
    """Strictly metadata-only verification of all pairs, anchors, and compositions (zero embedding math)."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    disambig_markers = ("may refer to:", "may mean:", "can refer to:", "might refer to:", "has the following meanings:")

    def _check_article(cid: str, expected_title: str) -> dict[str, Any]:
        if cid not in id_to_idx:
            raise KeyError(f"Corpus ID not found: {cid} ({expected_title})")
        idx = id_to_idx[cid]
        body = corpus.bodies[idx]
        title, excerpt = parse_title_and_excerpt(body, max_chars=EXCERPT_LENGTH)
        if title.lower() != expected_title.lower():
            raise ValueError(f"Title mismatch for {cid}: corpus={title!r} vs spec={expected_title!r}")
        if any(m in excerpt.lower() for m in disambig_markers):
            raise ValueError(f"Article looks like disambiguation page: {cid} ({title}): {excerpt}")
        if len(body) < 150:
            raise ValueError(f"Article body too short (<150 chars): {cid} ({title}), len={len(body)}")
        return {"corpus_id": cid, "corpus_index": idx, "title": title, "body_len": len(body), "excerpt": excerpt}

    axis_counts = Counter(p.axis for p in pairs)
    if dict(axis_counts) != {ax: 12 for ax in ALL_AXES}:
        raise ValueError(f"Expected 12 pairs per axis across {ALL_AXES}, got {dict(axis_counts)}")

    for ax in ALL_AXES:
        ax_pairs = [p for p in pairs if p.axis == ax]
        dom_counts = Counter(p.domain for p in ax_pairs)
        if len(dom_counts) != 4 or any(v != 3 for v in dom_counts.values()):
            raise ValueError(f"Axis {ax} must have 4 domains x 3 pairs, got {dict(dom_counts)}")
        seen_ids = set()
        for p in ax_pairs:
            _check_article(p.a_corpus_id, p.a_title)
            _check_article(p.b_corpus_id, p.b_title)
            if p.a_corpus_id == p.b_corpus_id:
                raise ValueError(f"Identical A and B in {p.pair_id}")
            if p.a_corpus_id in seen_ids or p.b_corpus_id in seen_ids:
                raise ValueError(f"Duplicate article within axis {ax}: {p.pair_id}")
            seen_ids.add(p.a_corpus_id)
            seen_ids.add(p.b_corpus_id)

    for a in anchors:
        _check_article(a.corpus_id, a.title)

    a_pole_ids = {p.a_corpus_id for p in pairs}
    b_pole_ids = {p.b_corpus_id for p in pairs}
    all_train_ids = a_pole_ids | b_pole_ids
    for comp in compositions:
        _check_article(comp.anchor_corpus_id, comp.anchor_title)
        _check_article(comp.target_corpus_id, comp.target_title)
        if comp.target_corpus_id in all_train_ids:
            raise ValueError(
                f"Compositional target {comp.target_title} ({comp.target_corpus_id}) leaks a training pair article!"
            )
        if comp.anchor_corpus_id == comp.target_corpus_id:
            raise ValueError(f"Compositional anchor equals target in {comp.recipe_id}")
        for ax in comp.weights:
            if ax not in CONCEPTUAL_AXES:
                raise ValueError(f"Composition {comp.recipe_id} uses non-conceptual axis {ax}")

    stage_6c_exclusions = {
        f"{a.anchor_id}:{a.title}": [
            p.pair_id for p in pairs if p.a_corpus_id == a.corpus_id or p.b_corpus_id == a.corpus_id
        ]
        for a in anchors
    }
    stage_6c_exclusions = {k: v for k, v in stage_6c_exclusions.items() if v}

    stage_6d_exclusions = {
        f"{c.recipe_id}:{c.anchor_title}": [
            p.pair_id for p in pairs if p.a_corpus_id == c.anchor_corpus_id or p.b_corpus_id == c.anchor_corpus_id
        ]
        for c in compositions
    }
    stage_6d_exclusions = {k: v for k, v in stage_6d_exclusions.items() if v}

    return {
        "n_axes": len(ALL_AXES),
        "n_pairs": len(pairs),
        "n_steering_anchors": len(anchors),
        "n_compositions": len(compositions),
        "domains_by_axis": {ax: sorted({p.domain for p in pairs if p.axis == ax}) for ax in ALL_AXES},
        "zero_target_training_overlap": True,
        "stage_6c_anchor_pair_exclusions": stage_6c_exclusions,
        "stage_6d_anchor_pair_exclusions": stage_6d_exclusions,
    }


def build_representation_pair_vectors(
    corpus: Corpus,
    pairs: Sequence[PairSpec] = EXP06_PAIRS,
    *,
    cache_path: Path | None = None,
    embed_fn: Any | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Build normalized (a_vecs, b_vecs) matrices for 'article', 'title', and 'phrase' representations."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    a_idx = [id_to_idx[p.a_corpus_id] for p in pairs]
    b_idx = [id_to_idx[p.b_corpus_id] for p in pairs]

    out: dict[str, dict[str, np.ndarray]] = {
        "article": {
            "a": l2_normalize(corpus.embeddings[a_idx].astype(np.float64)),
            "b": l2_normalize(corpus.embeddings[b_idx].astype(np.float64)),
        }
    }

    if cache_path is not None and cache_path.is_file():
        npz = np.load(cache_path)
        if npz["title_a"].shape[0] == len(pairs) and npz["phrase_a"].shape[0] == len(pairs):
            out["title"] = {"a": l2_normalize(npz["title_a"]), "b": l2_normalize(npz["title_b"])}
            out["phrase"] = {"a": l2_normalize(npz["phrase_a"]), "b": l2_normalize(npz["phrase_b"])}
            return out

    if embed_fn is None:
        client = make_lm_studio_client()

        def embed_fn(texts: list[str]) -> np.ndarray:
            batches = [
                embed_texts(texts[i : i + 32], model=LM_STUDIO_EMBEDDING_MODEL, client=client)
                for i in range(0, len(texts), 32)
            ]
            return np.vstack(batches).astype(np.float64)

    title_texts = [p.a_title for p in pairs] + [p.b_title for p in pairs]
    phrase_texts = [p.a_phrase for p in pairs] + [p.b_phrase for p in pairs]
    n = len(pairs)
    t_all = l2_normalize(embed_fn(title_texts))
    p_all = l2_normalize(embed_fn(phrase_texts))
    out["title"] = {"a": t_all[:n], "b": t_all[n:]}
    out["phrase"] = {"a": p_all[:n], "b": p_all[n:]}

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            title_a=out["title"]["a"].astype(np.float32),
            title_b=out["title"]["b"].astype(np.float32),
            phrase_a=out["phrase"]["a"].astype(np.float32),
            phrase_b=out["phrase"]["b"].astype(np.float32),
        )
    return out


# ---------------------------------------------------------------------------
# Stage 6A: Geometry, Consistency & Exact Sign-Flip Null
# ---------------------------------------------------------------------------
def run_stage_6a(
    corpus: Corpus,
    rep_vecs: dict[str, dict[str, np.ndarray]],
    pairs: Sequence[PairSpec] = EXP06_PAIRS,
    *,
    seed: int = EXP06_SEED,
) -> dict[str, Any]:
    """Evaluate within-axis consistency (LOPO + LODO + exact sign-flip null) and cross-axis geometry."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 61]))
    # Random corpus-pair baseline (2,000 sets of 12 random article pairs -> LOPO consistency distribution)
    n_corp = len(corpus.embeddings)
    rand_lopo_means = []
    for _ in range(500):
        idx_a = rng.integers(0, n_corp, size=12)
        idx_b = rng.integers(0, n_corp, size=12)
        u = l2_normalize(corpus.embeddings[idx_b].astype(np.float64) - corpus.embeddings[idx_a].astype(np.float64))
        total = u.sum(axis=0)
        loo = l2_normalize(total[None, :] - u)
        rand_lopo_means.append(float(np.sum(u * loo, axis=1).mean()))
    corpus_random_baseline = {
        "mean": float(np.mean(rand_lopo_means)),
        "std": float(np.std(rand_lopo_means)),
        "p95": float(np.quantile(rand_lopo_means, 0.95)),
    }

    by_rep: dict[str, Any] = {}
    full_dirs: dict[str, dict[str, np.ndarray]] = {}
    for rep in REPRESENTATIONS:
        a_all = rep_vecs[rep]["a"]
        b_all = rep_vecs[rep]["b"]
        per_axis: dict[str, Any] = {}
        full_dirs[rep] = {}

        for ax in ALL_AXES:
            idxs = [i for i, p in enumerate(pairs) if p.axis == ax]
            a_ax = a_all[idxs]
            b_ax = b_all[idxs]
            doms = [pairs[i].domain for i in idxs]

            sf = exact_sign_flip_consistency(a_ax, b_ax)
            # LODO consistency: each pair's unit diff vs direction trained on the other 3 domains
            u_ax = l2_normalize(b_ax - a_ax)
            lodo_cos = []
            for i_loc, dom in enumerate(doms):
                tr_mask = [j for j, d in enumerate(doms) if d != dom]
                v_tr = estimate_direction(a_ax[tr_mask], b_ax[tr_mask], method="mean_unit_diff")
                lodo_cos.append(float(np.dot(u_ax[i_loc], v_tr)))

            v_full = estimate_direction(a_ax, b_ax, method="mean_unit_diff")
            v_raw = estimate_direction(a_ax, b_ax, method="raw_centroid")
            v_pca1 = estimate_direction(a_ax, b_ax, method="pca1")
            full_dirs[rep][ax] = v_full

            per_axis[ax] = {
                **AXIS_METADATA[ax],
                **sf,
                "lodo_mean_cos": float(np.mean(lodo_cos)),
                "lodo_per_pair_cos": lodo_cos,
                "cos_unit_vs_raw_centroid": float(np.dot(v_full, v_raw)),
                "cos_unit_vs_pca1": float(np.dot(v_full, v_pca1)),
            }

        # 8x8 cosine similarity matrix + effective rank of conceptual axes D1-D6
        mat_all = np.vstack([full_dirs[rep][ax] for ax in ALL_AXES])
        cos_mat = (mat_all @ mat_all.T).tolist()
        mat_c = np.vstack([full_dirs[rep][ax] for ax in CONCEPTUAL_AXES])
        sv = np.linalg.svd(mat_c, compute_uv=False)
        p_sv = (sv**2) / np.sum(sv**2)
        eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-18)))))

        by_rep[rep] = {
            "per_axis": per_axis,
            "axes_order": list(ALL_AXES),
            "cosine_matrix": cos_mat,
            "conceptual_singular_values": [float(x) for x in sv],
            "conceptual_effective_rank": eff_rank,
            "n_conceptual_axes_p_lt_005": int(
                sum(1 for ax in CONCEPTUAL_AXES if per_axis[ax]["exact_sign_flip_p"] < 0.05)
            ),
        }

    # Cross-representation alignment for each axis (article vs title, article vs phrase, title vs phrase)
    cross_rep = {}
    for ax in ALL_AXES:
        cross_rep[ax] = {
            "article_vs_title": float(np.dot(full_dirs["article"][ax], full_dirs["title"][ax])),
            "article_vs_phrase": float(np.dot(full_dirs["article"][ax], full_dirs["phrase"][ax])),
            "title_vs_phrase": float(np.dot(full_dirs["title"][ax], full_dirs["phrase"][ax])),
        }

    return {
        "corpus_random_pair_baseline": corpus_random_baseline,
        "by_representation": by_rep,
        "cross_representation_direction_cosines": cross_rep,
    }


# ---------------------------------------------------------------------------
# Stage 6B: Held-Out Relational Retrieval (LOPO & LODO, Forward & Reverse)
# ---------------------------------------------------------------------------
def _rank_summary(ranks: np.ndarray, base_ranks: np.ndarray) -> dict[str, Any]:
    log_gain = np.log2(base_ranks.astype(np.float64)) - np.log2(ranks.astype(np.float64))
    return {
        "n": int(len(ranks)),
        "mrr": float(np.mean(1.0 / ranks.astype(np.float64))),
        "median_rank": float(np.median(ranks)),
        "hits_at_1": float(np.mean(ranks <= 1)),
        "hits_at_5": float(np.mean(ranks <= 5)),
        "hits_at_10": float(np.mean(ranks <= 10)),
        "hits_at_50": float(np.mean(ranks <= 50)),
        "mean_log2_rank_gain_vs_base": float(np.mean(log_gain)),
    }


def run_stage_6b(
    corpus: Corpus,
    rep_vecs: dict[str, dict[str, np.ndarray]],
    pairs: Sequence[PairSpec] = EXP06_PAIRS,
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    n_random_draws: int = 10,
    seed: int = EXP06_SEED,
    n_resamples: int = EXP06_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Run LOPO and LODO held-out retrieval across all 3 representations and 5 baselines."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    a_cidx = np.array([id_to_idx[p.a_corpus_id] for p in pairs], dtype=np.int64)
    b_cidx = np.array([id_to_idx[p.b_corpus_id] for p in pairs], dtype=np.int64)
    a_art = l2_normalize(corpus.embeddings[a_cidx].astype(np.float64))
    b_art = l2_normalize(corpus.embeddings[b_cidx].astype(np.float64))

    n_pairs = len(pairs)
    # 1. Precompute corpus similarities to all 96 A- and B-articles once (exact rank linearity)
    base_sim_a = corpus.embeddings @ a_art.astype(np.float32).T  # (N, n_pairs)
    base_sim_b = corpus.embeddings @ b_art.astype(np.float32).T  # (N, n_pairs)
    base_fwd = rank_target_for_queries(corpus.embeddings, a_art, b_cidx, [[int(x)] for x in a_cidx])
    base_rev = rank_target_for_queries(corpus.embeddings, b_art, a_cidx, [[int(x)] for x in b_cidx])
    base_both = np.concatenate([base_fwd, base_rev])

    # Pre-generate deterministic corpus-diff & isotropic random unit directions (n_random_draws x 384)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 62]))
    n_corp = len(corpus.embeddings)
    rand_corp_dirs = np.empty((n_pairs, n_random_draws, corpus.embeddings.shape[1]), dtype=np.float64)
    rand_iso_dirs = np.empty((n_pairs, n_random_draws, corpus.embeddings.shape[1]), dtype=np.float64)
    for i in range(n_pairs):
        ra = rng.integers(0, n_corp, size=n_random_draws)
        rb = rng.integers(0, n_corp, size=n_random_draws)
        rand_corp_dirs[i] = l2_normalize(
            corpus.embeddings[rb].astype(np.float64) - corpus.embeddings[ra].astype(np.float64)
        )
        rand_iso_dirs[i] = l2_normalize(rng.standard_normal((n_random_draws, corpus.embeddings.shape[1])))

    results_by_rep: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        ra_all = rep_vecs[rep]["a"]
        rb_all = rep_vecs[rep]["b"]

        # Full directions per axis for wrong-axis control
        full_axis_dirs = {
            ax: estimate_direction(
                ra_all[[i for i, p in enumerate(pairs) if p.axis == ax]],
                rb_all[[i for i, p in enumerate(pairs) if p.axis == ax]],
                method="mean_unit_diff",
            )
            for ax in ALL_AXES
        }

        rep_out: dict[str, Any] = {}
        for cv_mode in ("lopo", "lodo"):
            # Precompute held-out direction vectors for each pair i
            v_unit = np.empty((n_pairs, corpus.embeddings.shape[1]), dtype=np.float64)
            v_raw = np.empty_like(v_unit)
            v_pca1 = np.empty_like(v_unit)
            v_bpole = np.empty_like(v_unit)
            v_apole = np.empty_like(v_unit)
            train_excl_fwd: list[list[int]] = []
            train_excl_rev: list[list[int]] = []

            for i, p in enumerate(pairs):
                if cv_mode == "lopo":
                    tr = [j for j, q in enumerate(pairs) if q.axis == p.axis and j != i]
                else:
                    tr = [j for j, q in enumerate(pairs) if q.axis == p.axis and q.domain != p.domain]
                v_unit[i] = estimate_direction(ra_all[tr], rb_all[tr], method="mean_unit_diff")
                v_raw[i] = estimate_direction(ra_all[tr], rb_all[tr], method="raw_centroid")
                v_pca1[i] = estimate_direction(ra_all[tr], rb_all[tr], method="pca1")
                v_bpole[i] = estimate_direction(ra_all[tr], rb_all[tr], method="target_pole_only")
                v_apole[i] = estimate_direction(ra_all[tr], rb_all[tr], method="source_pole_only")
                tr_cids = [int(a_cidx[j]) for j in tr] + [int(b_cidx[j]) for j in tr]
                train_excl_fwd.append([int(a_cidx[i]), *tr_cids])
                train_excl_rev.append([int(b_cidx[i]), *tr_cids])

            # Evaluate across alpha_grid for each estimator
            alpha_ranks: dict[str, dict[float, np.ndarray]] = {
                m: {} for m in ("mean_unit_diff", "raw_centroid", "pca1", "target_pole_only", "mean_unit_diff_excl_train")
            }
            wrong_axis_loggain_by_alpha: dict[float, np.ndarray] = {}
            corp_diff_loggain_by_alpha: dict[float, np.ndarray] = {}
            iso_rand_loggain_by_alpha: dict[float, np.ndarray] = {}

            excl_fwd = [[int(x)] for x in a_cidx]
            excl_rev = [[int(x)] for x in b_cidx]

            for alpha in alpha_grid:
                for m_name, d_fwd, d_rev, ex_f, ex_r in (
                    ("mean_unit_diff", v_unit, -v_unit, excl_fwd, excl_rev),
                    ("mean_unit_diff_excl_train", v_unit, -v_unit, train_excl_fwd, train_excl_rev),
                    ("raw_centroid", v_raw, -v_raw, excl_fwd, excl_rev),
                    ("pca1", v_pca1, -v_pca1, excl_fwd, excl_rev),
                    ("target_pole_only", v_bpole, v_apole, excl_fwd, excl_rev),
                ):
                    qf = l2_normalize(a_art + alpha * d_fwd)
                    qr = l2_normalize(b_art + alpha * d_rev)
                    rf = rank_target_for_queries(corpus.embeddings, qf, b_cidx, ex_f)
                    rr = rank_target_for_queries(corpus.embeddings, qr, a_cidx, ex_r)
                    alpha_ranks[m_name][alpha] = np.concatenate([rf, rr])

                # Wrong-axis control: average log2 rank gain over the other conceptual axes (for D7/D8 over D1-D6)
                wrong_gains = np.zeros(2 * n_pairs, dtype=np.float64)
                for i, p in enumerate(pairs):
                    other_axes = [ax for ax in CONCEPTUAL_AXES if ax != p.axis]
                    q_list_f = np.vstack([l2_normalize(a_art[i] + alpha * full_axis_dirs[ax]) for ax in other_axes])
                    q_list_r = np.vstack([l2_normalize(b_art[i] - alpha * full_axis_dirs[ax]) for ax in other_axes])
                    rf_w = rank_target_for_queries(corpus.embeddings, q_list_f, [int(b_cidx[i])] * len(other_axes), [[int(a_cidx[i])]] * len(other_axes))
                    rr_w = rank_target_for_queries(corpus.embeddings, q_list_r, [int(a_cidx[i])] * len(other_axes), [[int(b_cidx[i])]] * len(other_axes))
                    wrong_gains[i] = float(np.mean(np.log2(base_fwd[i]) - np.log2(rf_w)))
                    wrong_gains[n_pairs + i] = float(np.mean(np.log2(base_rev[i]) - np.log2(rr_w)))
                wrong_axis_loggain_by_alpha[alpha] = wrong_gains

                # Random corpus-diff & isotropic controls (only need to compute once per alpha across reps, fast anyway)
                if rep == "article" and cv_mode == "lopo":
                    cd_gains = np.zeros(2 * n_pairs, dtype=np.float64)
                    iso_gains = np.zeros(2 * n_pairs, dtype=np.float64)
                    for d_idx in range(n_random_draws):
                        qf_c = l2_normalize(a_art + alpha * rand_corp_dirs[:, d_idx, :])
                        qr_c = l2_normalize(b_art - alpha * rand_corp_dirs[:, d_idx, :])
                        rf_c = rank_target_for_queries(corpus.embeddings, qf_c, b_cidx, excl_fwd)
                        rr_c = rank_target_for_queries(corpus.embeddings, qr_c, a_cidx, excl_rev)
                        cd_gains += (np.log2(base_both) - np.log2(np.concatenate([rf_c, rr_c]))) / n_random_draws

                        qf_i = l2_normalize(a_art + alpha * rand_iso_dirs[:, d_idx, :])
                        qr_i = l2_normalize(b_art - alpha * rand_iso_dirs[:, d_idx, :])
                        rf_i = rank_target_for_queries(corpus.embeddings, qf_i, b_cidx, excl_fwd)
                        rr_i = rank_target_for_queries(corpus.embeddings, qr_i, a_cidx, excl_rev)
                        iso_gains += (np.log2(base_both) - np.log2(np.concatenate([rf_i, rr_i]))) / n_random_draws
                    corp_diff_loggain_by_alpha[alpha] = cd_gains
                    iso_rand_loggain_by_alpha[alpha] = iso_gains

            if rep == "article" and cv_mode == "lopo":
                shared_corp_diff = corp_diff_loggain_by_alpha
                shared_iso_rand = iso_rand_loggain_by_alpha

            # Strictly leak-free nested alpha selection: for each unique outer training fold T,
            # compute inner LOO directions using ONLY pairs in T (never touching outer held-out pairs),
            # evaluate every alpha in alpha_grid (sorted ascending; ties broken by smallest alpha).
            outer_tr_by_pair: list[tuple[int, ...]] = []
            for i, p in enumerate(pairs):
                if cv_mode == "lopo":
                    tr = tuple(j for j, q in enumerate(pairs) if q.axis == p.axis and j != i)
                else:
                    tr = tuple(j for j, q in enumerate(pairs) if q.axis == p.axis and q.domain != p.domain)
                outer_tr_by_pair.append(tr)
            unique_outer_trs = sorted(set(outer_tr_by_pair))
            sorted_alphas = tuple(sorted(float(a) for a in alpha_grid))

            def _nested_select_inner_cv(method_name: str) -> tuple[np.ndarray, dict[str, list[float]]]:
                fold_best_alpha: dict[tuple[int, ...], float] = {}
                est_method = "mean_unit_diff" if method_name == "mean_unit_diff_excl_train" else method_name
                is_pole = est_method == "target_pole_only"

                for tr in unique_outer_trs:
                    tr_list = list(tr)
                    m = len(tr_list)
                    d_fwd_mat = np.empty((m, corpus.embeddings.shape[1]), dtype=np.float32)
                    d_rev_mat = np.empty_like(d_fwd_mat) if is_pole else None
                    for loc_j, j in enumerate(tr_list):
                        inner_tr = [k for k in tr_list if k != j]
                        df = estimate_direction(ra_all[inner_tr], rb_all[inner_tr], method=est_method)
                        d_fwd_mat[loc_j] = df.astype(np.float32)
                        if is_pole and d_rev_mat is not None:
                            dr = estimate_direction(ra_all[inner_tr], rb_all[inner_tr], method="source_pole_only")
                            d_rev_mat[loc_j] = dr.astype(np.float32)

                    dir_sims_fwd = corpus.embeddings @ d_fwd_mat.T  # (N, m)
                    dir_sims_rev = (corpus.embeddings @ d_rev_mat.T) if (is_pole and d_rev_mat is not None) else (-dir_sims_fwd)

                    rf_inner = rank_targets_across_alphas(
                        base_sim_a[:, tr_list],
                        dir_sims_fwd,
                        sorted_alphas,
                        [int(b_cidx[j]) for j in tr_list],
                        [[int(a_cidx[j])] for j in tr_list],
                    )
                    rr_inner = rank_targets_across_alphas(
                        base_sim_b[:, tr_list],
                        dir_sims_rev,
                        sorted_alphas,
                        [int(a_cidx[j]) for j in tr_list],
                        [[int(b_cidx[j])] for j in tr_list],
                    )
                    bf = np.log2(base_fwd[tr_list].astype(np.float64))[None, :]
                    br = np.log2(base_rev[tr_list].astype(np.float64))[None, :]
                    mean_gains = 0.5 * (
                        np.mean(bf - np.log2(rf_inner.astype(np.float64)), axis=1)
                        + np.mean(br - np.log2(rr_inner.astype(np.float64)), axis=1)
                    )
                    # argmax returns first index on exact ties -> smallest alpha
                    best_idx = int(np.argmax(mean_gains))
                    fold_best_alpha[tr] = sorted_alphas[best_idx]

                sel_ranks = np.empty(2 * n_pairs, dtype=np.int64)
                chosen_alphas: dict[str, list[float]] = {ax: [] for ax in ALL_AXES}
                for i, p in enumerate(pairs):
                    best_a = fold_best_alpha[outer_tr_by_pair[i]]
                    chosen_alphas[p.axis].append(best_a)
                    sel_ranks[i] = alpha_ranks[method_name][best_a][i]
                    sel_ranks[n_pairs + i] = alpha_ranks[method_name][best_a][n_pairs + i]
                return sel_ranks, chosen_alphas

            nested_unit, chosen_alphas = _nested_select_inner_cv("mean_unit_diff")
            # Reuse mean_unit_diff's leak-free chosen alphas for the excl_train retrieval sensitivity check
            nested_excl = np.empty(2 * n_pairs, dtype=np.int64)
            for ax in ALL_AXES:
                ax_idxs = [i for i, p in enumerate(pairs) if p.axis == ax]
                for loc_k, i in enumerate(ax_idxs):
                    a_sel = chosen_alphas[ax][loc_k]
                    nested_excl[i] = alpha_ranks["mean_unit_diff_excl_train"][a_sel][i]
                    nested_excl[n_pairs + i] = alpha_ranks["mean_unit_diff_excl_train"][a_sel][n_pairs + i]
            nested_raw, _ = _nested_select_inner_cv("raw_centroid")
            nested_pca1, _ = _nested_select_inner_cv("pca1")
            nested_pole, _ = _nested_select_inner_cv("target_pole_only")

            # Compute matched control log2 gains at each pair's nested chosen alpha
            matched_wrong = np.empty(2 * n_pairs, dtype=np.float64)
            matched_corp = np.empty(2 * n_pairs, dtype=np.float64)
            matched_iso = np.empty(2 * n_pairs, dtype=np.float64)
            for ax in ALL_AXES:
                ax_idxs = [i for i, p in enumerate(pairs) if p.axis == ax]
                for loc_k, i in enumerate(ax_idxs):
                    a_sel = chosen_alphas[ax][loc_k]
                    matched_wrong[i] = wrong_axis_loggain_by_alpha[a_sel][i]
                    matched_wrong[n_pairs + i] = wrong_axis_loggain_by_alpha[a_sel][n_pairs + i]
                    matched_corp[i] = shared_corp_diff[a_sel][i]
                    matched_corp[n_pairs + i] = shared_corp_diff[a_sel][n_pairs + i]
                    matched_iso[i] = shared_iso_rand[a_sel][i]
                    matched_iso[n_pairs + i] = shared_iso_rand[a_sel][n_pairs + i]

            unit_gain = np.log2(base_both) - np.log2(nested_unit)
            pole_gain = np.log2(base_both) - np.log2(nested_pole)

            # Pair-level average of forward+reverse for paired bootstrapping (1 row per pair, clustered by axis:domain)
            pair_unit_gain = 0.5 * (unit_gain[:n_pairs] + unit_gain[n_pairs:])
            pair_pole_gain = 0.5 * (pole_gain[:n_pairs] + pole_gain[n_pairs:])
            pair_wrong_gain = 0.5 * (matched_wrong[:n_pairs] + matched_wrong[n_pairs:])
            pair_corp_gain = 0.5 * (matched_corp[:n_pairs] + matched_corp[n_pairs:])
            pair_iso_gain = 0.5 * (matched_iso[:n_pairs] + matched_iso[n_pairs:])

            def _group_metrics(axes_subset: Sequence[str]) -> dict[str, Any]:
                idxs = [i for i, p in enumerate(pairs) if p.axis in axes_subset]
                idxs_both = idxs + [n_pairs + i for i in idxs]
                clusters = [f"{pairs[i].axis}:{pairs[i].domain}" for i in idxs]
                return {
                    "base_alpha0": _rank_summary(base_both[idxs_both], base_both[idxs_both]),
                    "mean_unit_diff": _rank_summary(nested_unit[idxs_both], base_both[idxs_both]),
                    "mean_unit_diff_fwd": _rank_summary(nested_unit[idxs], base_fwd[idxs]),
                    "mean_unit_diff_rev": _rank_summary(nested_unit[[n_pairs + i for i in idxs]], base_rev[idxs]),
                    "mean_unit_diff_excl_train": _rank_summary(nested_excl[idxs_both], base_both[idxs_both]),
                    "raw_centroid": _rank_summary(nested_raw[idxs_both], base_both[idxs_both]),
                    "pca1": _rank_summary(nested_pca1[idxs_both], base_both[idxs_both]),
                    "target_pole_only": _rank_summary(nested_pole[idxs_both], base_both[idxs_both]),
                    "paired_log2_gain_vs_base": cluster_bootstrap_mean(
                        pair_unit_gain[idxs], clusters, seed=seed + 1, n_resamples=n_resamples
                    ),
                    "paired_log2_gain_vs_target_pole": cluster_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_pole_gain[idxs], clusters, seed=seed + 2, n_resamples=n_resamples
                    ),
                    "paired_log2_gain_vs_wrong_axis": cluster_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_wrong_gain[idxs], clusters, seed=seed + 3, n_resamples=n_resamples
                    ),
                    "paired_log2_gain_vs_corpus_diff": cluster_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_corp_gain[idxs], clusters, seed=seed + 4, n_resamples=n_resamples
                    ),
                    "paired_log2_gain_vs_iso_random": cluster_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_iso_gain[idxs], clusters, seed=seed + 5, n_resamples=n_resamples
                    ),
                }

            per_axis_summary = {}
            for ax in ALL_AXES:
                idxs = [i for i, p in enumerate(pairs) if p.axis == ax]
                idxs_both = idxs + [n_pairs + i for i in idxs]
                per_axis_summary[ax] = {
                    "mean_chosen_alpha": float(np.mean(chosen_alphas[ax])),
                    "base": _rank_summary(base_both[idxs_both], base_both[idxs_both]),
                    "mean_unit_diff": _rank_summary(nested_unit[idxs_both], base_both[idxs_both]),
                    "target_pole_only": _rank_summary(nested_pole[idxs_both], base_both[idxs_both]),
                    "vs_base_pair_boot": paired_bootstrap_mean(pair_unit_gain[idxs], seed=seed + 10, n_resamples=n_resamples),
                    "vs_target_pole_pair_boot": paired_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_pole_gain[idxs], seed=seed + 11, n_resamples=n_resamples
                    ),
                    "vs_wrong_axis_pair_boot": paired_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_wrong_gain[idxs], seed=seed + 12, n_resamples=n_resamples
                    ),
                    "vs_corpus_diff_pair_boot": paired_bootstrap_mean(
                        pair_unit_gain[idxs] - pair_corp_gain[idxs], seed=seed + 13, n_resamples=n_resamples
                    ),
                }

            # Alpha curve summary for conceptual axes pooled
            c_idxs = [i for i, p in enumerate(pairs) if p.axis in CONCEPTUAL_AXES]
            c_both = c_idxs + [n_pairs + i for i in c_idxs]
            alpha_curve = {
                str(a): {
                    "mean_unit_diff_log2_gain": float(np.mean(np.log2(base_both[c_both]) - np.log2(alpha_ranks["mean_unit_diff"][a][c_both]))),
                    "target_pole_log2_gain": float(np.mean(np.log2(base_both[c_both]) - np.log2(alpha_ranks["target_pole_only"][a][c_both]))),
                    "wrong_axis_log2_gain": float(np.mean(wrong_axis_loggain_by_alpha[a][c_both])),
                    "corpus_diff_log2_gain": float(np.mean(shared_corp_diff[a][c_both])),
                    "iso_random_log2_gain": float(np.mean(shared_iso_rand[a][c_both])),
                    "hits_at_10": float(np.mean(alpha_ranks["mean_unit_diff"][a][c_both] <= 10)),
                }
                for a in alpha_grid
            }

            rep_out[cv_mode] = {
                "conceptual_D1_D6": _group_metrics(CONCEPTUAL_AXES),
                "positive_controls_D7_D8": _group_metrics(CONTROL_AXES),
                "per_axis": per_axis_summary,
                "conceptual_alpha_curve": alpha_curve,
            }
        results_by_rep[rep] = rep_out

    return results_by_rep


# ---------------------------------------------------------------------------
# Stage 6C: Signed Coefficient Sweep & Non-Circular Split-Half Monotonicity
# ---------------------------------------------------------------------------
def _split_halves_for_axis(pairs: Sequence[PairSpec], ax: str) -> tuple[list[int], list[int]]:
    """Deterministic disjoint 2-domain split halves (6 pairs vs 6 pairs) per axis."""
    doms = sorted({p.domain for p in pairs if p.axis == ax})
    half_a_doms = set(doms[:2])
    idx_a = [i for i, p in enumerate(pairs) if p.axis == ax and p.domain in half_a_doms]
    idx_b = [i for i, p in enumerate(pairs) if p.axis == ax and p.domain not in half_a_doms]
    return idx_a, idx_b


def run_stage_6c(
    corpus: Corpus,
    rep_vecs: dict[str, dict[str, np.ndarray]],
    pairs: Sequence[PairSpec] = EXP06_PAIRS,
    anchors: Sequence[AnchorSpec] = EXP06_STEERING_ANCHORS,
    *,
    sweep_alphas: Sequence[float] = SWEEP_ALPHAS,
    seed: int = EXP06_SEED,
    n_resamples: int = EXP06_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Signed coefficient sweep on 13 anchors with disjoint split-half held-out probe monotonicity & hub collapse."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    a_cidx = [id_to_idx[a.corpus_id] for a in anchors]
    a_vecs = l2_normalize(corpus.embeddings[a_cidx].astype(np.float64))
    n_anc = len(anchors)
    alphas_arr = np.asarray(sweep_alphas, dtype=np.float64)

    # Corpus random anchor-distance baseline
    rng = np.random.default_rng(np.random.SeedSequence([seed, 63]))
    rand_sample = corpus.embeddings[rng.integers(0, len(corpus.embeddings), size=1000)].astype(np.float64)
    rand_anchor_dist = float(np.mean(1.0 - np.clip(a_vecs @ rand_sample.T, -1.0, 1.0)))

    by_rep: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        ra_all = rep_vecs[rep]["a"]
        rb_all = rep_vecs[rep]["b"]
        per_axis: dict[str, Any] = {}

        # Track per-anchor mean rho across conceptual axes for 13-anchor bootstrap
        anchor_rhos_conceptual = np.zeros((n_anc, len(CONCEPTUAL_AXES)), dtype=np.float64)

        for ax_idx, ax in enumerate(ALL_AXES):
            ha, hb = _split_halves_for_axis(pairs, ax)
            va_global = estimate_direction(ra_all[ha], rb_all[ha], method="mean_unit_diff")
            vb_global = estimate_direction(ra_all[hb], rb_all[hb], method="mean_unit_diff")

            # Per-anchor leak-free directions: exclude any training pair containing anchor i
            va_by_anc = np.empty((n_anc, corpus.embeddings.shape[1]), dtype=np.float64)
            vb_by_anc = np.empty_like(va_by_anc)
            vfull_by_anc = np.empty_like(va_by_anc)
            excluded_anchors = []
            for i, anc in enumerate(anchors):
                ha_i = filter_pair_indices_excluding_anchor(ha, pairs, anc.corpus_id)
                hb_i = filter_pair_indices_excluding_anchor(hb, pairs, anc.corpus_id)
                if len(ha_i) < len(ha) or len(hb_i) < len(hb):
                    excluded_anchors.append(anc.title)
                va_by_anc[i] = estimate_direction(ra_all[ha_i], rb_all[ha_i], method="mean_unit_diff")
                vb_by_anc[i] = estimate_direction(ra_all[hb_i], rb_all[hb_i], method="mean_unit_diff")
                vfull_by_anc[i] = estimate_direction(ra_all[ha_i + hb_i], rb_all[ha_i + hb_i], method="mean_unit_diff")

            # Non-circular split-half monotonicity (average A->B and B->A, anchor-excluded!)
            anchor_rhos = np.zeros(n_anc, dtype=np.float64)
            probe_curve = np.zeros(len(sweep_alphas), dtype=np.float64)
            for steer_mat, probe_mat in ((va_by_anc, vb_by_anc), (vb_by_anc, va_by_anc)):
                proj_mat = np.empty((n_anc, len(sweep_alphas)), dtype=np.float64)
                for a_pos, alpha in enumerate(sweep_alphas):
                    qs = l2_normalize(a_vecs + alpha * steer_mat)
                    top10, _ = topk_indices_for_queries(
                        corpus.embeddings, qs, k=10, exclude_indices=[[c] for c in a_cidx]
                    )
                    for i in range(n_anc):
                        retrieved = corpus.embeddings[top10[i]].astype(np.float64)
                        proj_mat[i, a_pos] = float(np.mean(retrieved @ probe_mat[i]))
                probe_curve += proj_mat.mean(axis=0) / 2.0
                for i in range(n_anc):
                    rho, _ = stats.spearmanr(alphas_arr, proj_mat[i])
                    anchor_rhos[i] += (0.0 if np.isnan(rho) else float(rho)) / 2.0

            if ax in CONCEPTUAL_AXES:
                anchor_rhos_conceptual[:, ax_idx] = anchor_rhos

            # Hub collapse & anchor retention using anchor-excluded full directions
            collapse_by_alpha: dict[str, Any] = {}
            for alpha in sweep_alphas:
                qs = l2_normalize(a_vecs + alpha * vfull_by_anc)
                top10, _ = topk_indices_for_queries(
                    corpus.embeddings, qs, k=10, exclude_indices=[[c] for c in a_cidx]
                )
                sets = [set(top10[i].tolist()) for i in range(n_anc)]
                uniq_frac = float(len(set().union(*sets)) / float(n_anc * 10))
                jacc = [
                    len(sets[i] & sets[j]) / max(len(sets[i] | sets[j]), 1)
                    for i in range(n_anc)
                    for j in range(i + 1, n_anc)
                ]
                anc_dists = [
                    float(np.mean(1.0 - np.clip(corpus.embeddings[top10[i]].astype(np.float64) @ a_vecs[i], -1.0, 1.0)))
                    for i in range(n_anc)
                ]
                collapse_by_alpha[str(alpha)] = {
                    "unique_article_fraction": uniq_frac,
                    "mean_cross_anchor_jaccard": float(np.mean(jacc)),
                    "mean_anchor_cosine_dist": float(np.mean(anc_dists)),
                }

            per_axis[ax] = {
                **AXIS_METADATA[ax],
                "anchors_with_excluded_training_pair": excluded_anchors,
                "split_half_direction_cos": float(np.dot(va_global, vb_global)),
                "probe_monotonicity_rho": paired_bootstrap_mean(anchor_rhos, seed=seed + 30 + ax_idx, n_resamples=n_resamples),
                "mean_heldout_probe_curve": {str(a): float(v) for a, v in zip(sweep_alphas, probe_curve, strict=True)},
                "collapse_by_alpha": collapse_by_alpha,
            }

        pooled_anchor_rhos = anchor_rhos_conceptual.mean(axis=1)
        uniq_at_pm05 = float(
            np.mean(
                [
                    0.5
                    * (
                        per_axis[ax]["collapse_by_alpha"]["-0.5"]["unique_article_fraction"]
                        + per_axis[ax]["collapse_by_alpha"]["0.5"]["unique_article_fraction"]
                    )
                    for ax in CONCEPTUAL_AXES
                ]
            )
        )
        jacc_at_pm05 = float(
            np.mean(
                [
                    0.5
                    * (
                        per_axis[ax]["collapse_by_alpha"]["-0.5"]["mean_cross_anchor_jaccard"]
                        + per_axis[ax]["collapse_by_alpha"]["0.5"]["mean_cross_anchor_jaccard"]
                    )
                    for ax in CONCEPTUAL_AXES
                ]
            )
        )
        by_rep[rep] = {
            "random_corpus_anchor_dist": rand_anchor_dist,
            "conceptual_pooled_probe_rho": paired_bootstrap_mean(pooled_anchor_rhos, seed=seed + 50, n_resamples=n_resamples),
            "n_conceptual_axes_rho_ge_050": int(
                sum(1 for ax in CONCEPTUAL_AXES if per_axis[ax]["probe_monotonicity_rho"]["mean"] >= 0.50)
            ),
            "conceptual_mean_unique_frac_at_pm05": uniq_at_pm05,
            "conceptual_mean_jaccard_at_pm05": jacc_at_pm05,
            "per_axis": per_axis,
        }
    return by_rep


# ---------------------------------------------------------------------------
# Stage 6D: Multi-Axis Composition, Novelty (N_10) & Blind Dream Retrieval
# ---------------------------------------------------------------------------
def run_stage_6d(
    corpus: Corpus,
    rep_vecs: dict[str, dict[str, np.ndarray]],
    pairs: Sequence[PairSpec] = EXP06_PAIRS,
    compositions: Sequence[CompositionSpec] = EXP06_COMPOSITIONS,
    *,
    beta_grid: Sequence[float] = BETA_GRID,
    n_random_compositions: int = 20,
    seed: int = EXP06_SEED,
    n_resamples: int = EXP06_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Evaluate raw, normalized (beta grid), and orthogonalized multi-axis composition."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    n_comp = len(compositions)
    anc_cidx = [id_to_idx[c.anchor_corpus_id] for c in compositions]
    tgt_cidx = [id_to_idx[c.target_corpus_id] for c in compositions]
    anc_vecs = l2_normalize(corpus.embeddings[anc_cidx].astype(np.float64))

    # Anchor-only baseline (top-50 + target rank)
    base_top50, _ = topk_indices_for_queries(
        corpus.embeddings, anc_vecs, k=50, exclude_indices=[[c] for c in anc_cidx]
    )
    base_tgt_ranks = rank_target_for_queries(
        corpus.embeddings, anc_vecs, tgt_cidx, [[c] for c in anc_cidx]
    )

    # Pre-generate matched random corpus-difference directions for random compositions
    rng = np.random.default_rng(np.random.SeedSequence([seed, 64]))
    n_corp = len(corpus.embeddings)
    # 20 random draws x 6 conceptual axes
    rand_axis_pools = np.empty((n_random_compositions, len(CONCEPTUAL_AXES), corpus.embeddings.shape[1]), dtype=np.float64)
    for r_i in range(n_random_compositions):
        ra = rng.integers(0, n_corp, size=len(CONCEPTUAL_AXES))
        rb = rng.integers(0, n_corp, size=len(CONCEPTUAL_AXES))
        rand_axis_pools[r_i] = l2_normalize(
            corpus.embeddings[rb].astype(np.float64) - corpus.embeddings[ra].astype(np.float64)
        )
    ax_to_slot = {ax: idx for idx, ax in enumerate(CONCEPTUAL_AXES)}

    by_rep: dict[str, Any] = {}
    qualitative_article: list[dict[str, Any]] = []

    for rep in REPRESENTATIONS:
        ra_all = rep_vecs[rep]["a"]
        rb_all = rep_vecs[rep]["b"]

        # Precompute anchor-excluded full & split-half directions for EVERY recipe (zero training leakage!)
        axis_split_base = {ax: _split_halves_for_axis(pairs, ax) for ax in CONCEPTUAL_AXES}
        full_dirs_by_recipe: list[dict[str, np.ndarray]] = []
        split_dirs_by_recipe: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        base_proj: dict[tuple[int, str], float] = {}

        for i, spec in enumerate(compositions):
            fd_i: dict[str, np.ndarray] = {}
            sd_i: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            retr_base = corpus.embeddings[base_top50[i, :10]].astype(np.float64)
            for ax in CONCEPTUAL_AXES:
                ha, hb = axis_split_base[ax]
                ha_i = filter_pair_indices_excluding_anchor(ha, pairs, spec.anchor_corpus_id)
                hb_i = filter_pair_indices_excluding_anchor(hb, pairs, spec.anchor_corpus_id)
                fd_i[ax] = estimate_direction(ra_all[ha_i + hb_i], rb_all[ha_i + hb_i], method="mean_unit_diff")
                va_i = estimate_direction(ra_all[ha_i], rb_all[ha_i], method="mean_unit_diff")
                vb_i = estimate_direction(ra_all[hb_i], rb_all[hb_i], method="mean_unit_diff")
                sd_i[ax] = (va_i, vb_i)
                base_proj[(i, ax)] = 0.5 * (float(np.mean(retr_base @ vb_i)) + float(np.mean(retr_base @ va_i)))
            full_dirs_by_recipe.append(fd_i)
            split_dirs_by_recipe.append(sd_i)

        configs: list[tuple[str, str, float | None]] = [("raw", "raw", None)]
        for b in beta_grid:
            configs.append((f"norm_beta_{b}", "normalized", float(b)))
        for b in (0.5, 0.7):
            configs.append((f"orth_beta_{b}", "orthogonalized", float(b)))

        cfg_results: dict[str, Any] = {}
        prereg_arrays: dict[str, dict[str, np.ndarray]] = {}
        for cfg_name, mode, beta in configs:
            q_comp = np.empty_like(anc_vecs)
            n10_comp = np.empty(n_comp, dtype=np.float64)
            n10_fullstep = np.empty(n_comp, dtype=np.float64)
            n10_rand = np.empty(n_comp, dtype=np.float64)
            best_single_ranks = np.empty(n_comp, dtype=np.int64)
            mean_single_loggain = np.empty(n_comp, dtype=np.float64)
            rand_comp_loggain = np.empty(n_comp, dtype=np.float64)
            active_shift_arr = np.empty(n_comp, dtype=np.float64)
            inactive_shift_arr = np.empty(n_comp, dtype=np.float64)
            all_active_aligned = np.empty(n_comp, dtype=bool)
            rand_active_gap = np.empty(n_comp, dtype=np.float64)
            steering_norms = []
            per_recipe_records = []

            for i, spec in enumerate(compositions):
                full_dirs_i = full_dirs_by_recipe[i]
                split_dirs_i = split_dirs_by_recipe[i]
                axes_active = list(spec.weights.keys())
                axes_inactive = [ax for ax in CONCEPTUAL_AXES if ax not in spec.weights]
                w_list = [spec.weights[ax] for ax in axes_active]
                d_list = [full_dirs_i[ax] for ax in axes_active]
                raw_s = np.sum([wi * di for wi, di in zip(w_list, d_list, strict=True)], axis=0)
                s_norm = float(np.linalg.norm(raw_s))
                steering_norms.append(s_norm)

                q = compose_query(anc_vecs[i], d_list, w_list, mode=mode, beta=beta if beta is not None else 1.0)
                q_comp[i] = q

                # Composite top-10
                c_top10, c_sim10 = topk_indices_for_queries(
                    corpus.embeddings, q[None, :], k=10, exclude_indices=[[anc_cidx[i]]]
                )
                c_top10_list = c_top10[0].tolist()

                # Constituent signed single-axis queries (component weight AND signed full-step weight)
                comp_single_qs = []
                full_single_qs = []
                for wi, di in zip(w_list, d_list, strict=True):
                    sgn = 1.0 if wi >= 0.0 else -1.0
                    eff_w = wi if mode == "raw" else float(beta) * (wi / max(s_norm, 1e-12))
                    full_w = sgn * (abs(wi) if mode == "raw" else float(beta))
                    comp_single_qs.append(l2_normalize(anc_vecs[i] + eff_w * di))
                    full_single_qs.append(l2_normalize(anc_vecs[i] + full_w * di))
                comp_single_qs_arr = np.vstack(comp_single_qs)
                full_single_qs_arr = np.vstack(full_single_qs)

                s_top50_comp, _ = topk_indices_for_queries(
                    corpus.embeddings, comp_single_qs_arr, k=50, exclude_indices=[[anc_cidx[i]]] * len(w_list)
                )
                s_top50_full, _ = topk_indices_for_queries(
                    corpus.embeddings, full_single_qs_arr, k=50, exclude_indices=[[anc_cidx[i]]] * len(w_list)
                )
                n10_comp[i] = compute_compositional_novelty_n10(c_top10_list, base_top50[i], s_top50_comp)
                n10_fullstep[i] = compute_compositional_novelty_n10(c_top10_list, base_top50[i], s_top50_full)

                # Signed single-axis target ranks (using signed full-step single-axis shift for fair step size)
                s_ranks = rank_target_for_queries(
                    corpus.embeddings, full_single_qs_arr, [tgt_cidx[i]] * len(w_list), [[anc_cidx[i]]] * len(w_list)
                )
                best_single_ranks[i] = int(np.min(s_ranks))
                mean_single_loggain[i] = float(np.mean(np.log2(base_tgt_ranks[i]) - np.log2(s_ranks)))

                # Non-circular, anchor-excluded, sign-adjusted split-half held-out probe alignment
                act_deltas_per_ax = {ax: 0.0 for ax in axes_active}
                inact_deltas = []
                for half_idx in (0, 1):
                    steer_d = [split_dirs_i[ax][half_idx] for ax in axes_active]
                    probe_idx = 1 - half_idx
                    q_sh = compose_query(anc_vecs[i], steer_d, w_list, mode=mode, beta=beta if beta is not None else 1.0)
                    t10_sh, _ = topk_indices_for_queries(
                        corpus.embeddings, q_sh[None, :], k=10, exclude_indices=[[anc_cidx[i]]]
                    )
                    retr_sh = corpus.embeddings[t10_sh[0]].astype(np.float64)
                    for ax in axes_active:
                        sgn = 1.0 if spec.weights[ax] >= 0.0 else -1.0
                        probe_v = split_dirs_i[ax][probe_idx]
                        base_v = float(np.mean(corpus.embeddings[base_top50[i, :10]].astype(np.float64) @ probe_v))
                        act_deltas_per_ax[ax] += 0.5 * sgn * (float(np.mean(retr_sh @ probe_v)) - base_v)
                    for ax in axes_inactive:
                        probe_v = split_dirs_i[ax][probe_idx]
                        base_v = float(np.mean(corpus.embeddings[base_top50[i, :10]].astype(np.float64) @ probe_v))
                        inact_deltas.append(abs(float(np.mean(retr_sh @ probe_v)) - base_v))

                active_shift_arr[i] = float(np.mean(list(act_deltas_per_ax.values())))
                inactive_shift_arr[i] = float(np.mean(inact_deltas))
                all_active_aligned[i] = all(v > 0.0 for v in act_deltas_per_ax.values())

                # Matched random compositions (20 draws for rank + 5 draws for top-50 N10 + sign-adjusted probe gap)
                r_qs = np.empty((n_random_compositions, corpus.embeddings.shape[1]), dtype=np.float64)
                r_n10_vals = []
                r_gap_vals = []
                for r_i in range(n_random_compositions):
                    rd_list = [rand_axis_pools[r_i, ax_to_slot[ax]] for ax in axes_active]
                    r_raw_s = np.sum([wi * di for wi, di in zip(w_list, rd_list, strict=True)], axis=0)
                    r_sn = float(np.linalg.norm(r_raw_s))
                    rq = compose_query(anc_vecs[i], rd_list, w_list, mode=mode, beta=beta if beta is not None else 1.0)
                    r_qs[r_i] = rq
                    if r_i < 5:
                        rt10, _ = topk_indices_for_queries(
                            corpus.embeddings, rq[None, :], k=10, exclude_indices=[[anc_cidx[i]]]
                        )
                        rs_qs = np.vstack(
                            [
                                l2_normalize(anc_vecs[i] + (wi if mode == "raw" else float(beta) * (wi / max(r_sn, 1e-12))) * di)
                                for wi, di in zip(w_list, rd_list, strict=True)
                            ]
                        )
                        rs50, _ = topk_indices_for_queries(
                            corpus.embeddings, rs_qs, k=50, exclude_indices=[[anc_cidx[i]]] * len(w_list)
                        )
                        r_n10_vals.append(compute_compositional_novelty_n10(rt10[0].tolist(), base_top50[i], rs50))
                        retr_r = corpus.embeddings[rt10[0]].astype(np.float64)
                        r_act = np.mean(
                            [
                                (1.0 if spec.weights[ax] >= 0.0 else -1.0)
                                * (0.5 * (float(np.mean(retr_r @ split_dirs_i[ax][0])) + float(np.mean(retr_r @ split_dirs_i[ax][1]))) - base_proj[(i, ax)])
                                for ax in axes_active
                            ]
                        )
                        r_inact = np.mean(
                            [
                                abs(0.5 * (float(np.mean(retr_r @ split_dirs_i[ax][0])) + float(np.mean(retr_r @ split_dirs_i[ax][1]))) - base_proj[(i, ax)])
                                for ax in axes_inactive
                            ]
                        )
                        r_gap_vals.append(float(r_act - r_inact))
                r_ranks = rank_target_for_queries(
                    corpus.embeddings, r_qs, [tgt_cidx[i]] * n_random_compositions, [[anc_cidx[i]]] * n_random_compositions
                )
                rand_comp_loggain[i] = float(np.mean(np.log2(base_tgt_ranks[i]) - np.log2(r_ranks)))
                n10_rand[i] = float(np.mean(r_n10_vals))
                rand_active_gap[i] = float(np.mean(r_gap_vals))

                per_recipe_records.append(
                    {
                        "recipe_id": spec.recipe_id,
                        "label": spec.label,
                        "target_title": spec.target_title,
                        "excluded_training_pairs": [
                            p.pair_id
                            for p in pairs
                            if p.a_corpus_id == spec.anchor_corpus_id or p.b_corpus_id == spec.anchor_corpus_id
                        ],
                        "base_target_rank": int(base_tgt_ranks[i]),
                        "best_single_target_rank": int(best_single_ranks[i]),
                        "steering_raw_norm": s_norm,
                        "n10_component_union": float(n10_comp[i]),
                        "n10_fullstep_union": float(n10_fullstep[i]),
                        "n10_random_matched": float(n10_rand[i]),
                        "sign_adjusted_active_probe_shifts": {k: float(v) for k, v in act_deltas_per_ax.items()},
                        "inactive_abs_probe_shift": float(inactive_shift_arr[i]),
                        "all_active_sign_aligned": bool(all_active_aligned[i]),
                        "top5_articles": [
                            {
                                "corpus_id": corpus.ids[idx],
                                "title": parse_title_and_excerpt(corpus.bodies[idx], max_chars=EXCERPT_LENGTH)[0],
                                "excerpt": parse_title_and_excerpt(corpus.bodies[idx], max_chars=EXCERPT_LENGTH)[1],
                                "query_cosine_sim": float(c_sim10[0, slot]),
                                "anchor_cosine_dist": float(
                                    1.0 - np.clip(float(corpus.embeddings[idx].astype(np.float64) @ anc_vecs[i]), -1.0, 1.0)
                                ),
                                "is_novel_vs_union50": bool(
                                    idx not in set(base_top50[i].tolist()).union(*(set(row.tolist()) for row in s_top50_comp))
                                ),
                            }
                            for slot, idx in enumerate(c_top10_list[:5])
                        ],
                    }
                )

            comp_tgt_ranks = rank_target_for_queries(
                corpus.embeddings, q_comp, tgt_cidx, [[c] for c in anc_cidx]
            )
            for i, rec in enumerate(per_recipe_records):
                rec["composite_target_rank"] = int(comp_tgt_ranks[i])
                rec["log2_gain_vs_anchor"] = float(np.log2(base_tgt_ranks[i]) - np.log2(comp_tgt_ranks[i]))
                rec["log2_gain_vs_best_single"] = float(np.log2(best_single_ranks[i]) - np.log2(comp_tgt_ranks[i]))

            comp_gain = np.log2(base_tgt_ranks) - np.log2(comp_tgt_ranks)
            best_single_gain = np.log2(base_tgt_ranks) - np.log2(best_single_ranks)
            active_gap = active_shift_arr - inactive_shift_arr

            if cfg_name in ("norm_beta_0.5", "norm_beta_0.7"):
                prereg_arrays[cfg_name] = {
                    "active_shift": active_shift_arr.copy(),
                    "inactive_shift": inactive_shift_arr.copy(),
                    "active_gap": active_gap.copy(),
                    "rand_active_gap": rand_active_gap.copy(),
                    "all_active_aligned": all_active_aligned.astype(np.float64),
                    "n10_comp": n10_comp.copy(),
                    "n10_fullstep": n10_fullstep.copy(),
                    "n10_rand": n10_rand.copy(),
                    "comp_gain": comp_gain.copy(),
                    "gain_vs_mean_single": (comp_gain - mean_single_loggain).copy(),
                    "gain_vs_best_single": (comp_gain - best_single_gain).copy(),
                    "gain_vs_rand": (comp_gain - rand_comp_loggain).copy(),
                }

            cfg_results[cfg_name] = {
                "mode": mode,
                "beta": beta,
                "mean_raw_steering_norm": float(np.mean(steering_norms)),
                "active_probe_shift": paired_bootstrap_mean(active_shift_arr, seed=seed + 70, n_resamples=n_resamples),
                "inactive_abs_probe_shift": paired_bootstrap_mean(inactive_shift_arr, seed=seed + 71, n_resamples=n_resamples),
                "active_minus_inactive_gap": paired_bootstrap_mean(active_gap, seed=seed + 72, n_resamples=n_resamples),
                "active_gap_vs_random_comp": paired_bootstrap_mean(active_gap - rand_active_gap, seed=seed + 73, n_resamples=n_resamples),
                "frac_all_active_sign_aligned": float(np.mean(all_active_aligned)),
                "n_all_active_sign_aligned": int(np.sum(all_active_aligned)),
                "novelty_n10_component_union": paired_bootstrap_mean(n10_comp, seed=seed + 74, n_resamples=n_resamples),
                "novelty_n10_fullstep_union": paired_bootstrap_mean(n10_fullstep, seed=seed + 75, n_resamples=n_resamples),
                "novelty_n10_matched_random": paired_bootstrap_mean(n10_rand, seed=seed + 76, n_resamples=n_resamples),
                "target_retrieval": _rank_summary(comp_tgt_ranks, base_tgt_ranks),
                "target_log2_gain_vs_anchor": paired_bootstrap_mean(comp_gain, seed=seed + 77, n_resamples=n_resamples),
                "target_log2_gain_vs_mean_single": paired_bootstrap_mean(
                    comp_gain - mean_single_loggain, seed=seed + 78, n_resamples=n_resamples
                ),
                "target_log2_gain_vs_best_single": paired_bootstrap_mean(
                    comp_gain - best_single_gain, seed=seed + 79, n_resamples=n_resamples
                ),
                "target_log2_gain_vs_random_comp": paired_bootstrap_mean(
                    comp_gain - rand_comp_loggain, seed=seed + 80, n_resamples=n_resamples
                ),
                "per_recipe": per_recipe_records,
            }
            if rep == "article" and cfg_name in ("raw", "norm_beta_0.5", "norm_beta_0.7"):
                qualitative_article.append({"config": cfg_name, "recipes": per_recipe_records})

        # Primary preregistered H3 summary: per-recipe average across beta in {0.5, 0.7} (no OR multiplicity!)
        a05, a07 = prereg_arrays["norm_beta_0.5"], prereg_arrays["norm_beta_0.7"]
        avg_gap = 0.5 * (a05["active_gap"] + a07["active_gap"])
        avg_rand_gap = 0.5 * (a05["rand_active_gap"] + a07["rand_active_gap"])
        avg_n10_comp = 0.5 * (a05["n10_comp"] + a07["n10_comp"])
        avg_n10_full = 0.5 * (a05["n10_fullstep"] + a07["n10_fullstep"])
        avg_n10_rand = 0.5 * (a05["n10_rand"] + a07["n10_rand"])
        avg_aligned = 0.5 * (a05["all_active_aligned"] + a07["all_active_aligned"])
        cfg_results["prereg_beta_05_07_avg"] = {
            "mode": "normalized_avg_0.5_0.7",
            "betas": [0.5, 0.7],
            "active_probe_shift": paired_bootstrap_mean(0.5 * (a05["active_shift"] + a07["active_shift"]), seed=seed + 90, n_resamples=n_resamples),
            "inactive_abs_probe_shift": paired_bootstrap_mean(0.5 * (a05["inactive_shift"] + a07["inactive_shift"]), seed=seed + 91, n_resamples=n_resamples),
            "active_minus_inactive_gap": paired_bootstrap_mean(avg_gap, seed=seed + 92, n_resamples=n_resamples),
            "active_gap_vs_random_comp": paired_bootstrap_mean(avg_gap - avg_rand_gap, seed=seed + 93, n_resamples=n_resamples),
            "frac_all_active_sign_aligned": float(np.mean(avg_aligned)),
            "novelty_n10_component_union": paired_bootstrap_mean(avg_n10_comp, seed=seed + 94, n_resamples=n_resamples),
            "novelty_n10_fullstep_union": paired_bootstrap_mean(avg_n10_full, seed=seed + 95, n_resamples=n_resamples),
            "novelty_n10_matched_random": paired_bootstrap_mean(avg_n10_rand, seed=seed + 96, n_resamples=n_resamples),
            "target_log2_gain_vs_anchor": paired_bootstrap_mean(0.5 * (a05["comp_gain"] + a07["comp_gain"]), seed=seed + 97, n_resamples=n_resamples),
            "target_log2_gain_vs_mean_single": paired_bootstrap_mean(0.5 * (a05["gain_vs_mean_single"] + a07["gain_vs_mean_single"]), seed=seed + 98, n_resamples=n_resamples),
            "target_log2_gain_vs_best_single": paired_bootstrap_mean(0.5 * (a05["gain_vs_best_single"] + a07["gain_vs_best_single"]), seed=seed + 99, n_resamples=n_resamples),
            "target_log2_gain_vs_random_comp": paired_bootstrap_mean(0.5 * (a05["gain_vs_rand"] + a07["gain_vs_rand"]), seed=seed + 100, n_resamples=n_resamples),
        }

        by_rep[rep] = cfg_results

    return {"by_representation": by_rep, "qualitative_article": qualitative_article}


# ---------------------------------------------------------------------------
# Frozen H1 / H2 / H3a / H3b Hypothesis Verdict Evaluator
# ---------------------------------------------------------------------------
def evaluate_exp06_hypotheses(
    stage_6a: dict[str, Any],
    stage_6b: dict[str, Any],
    stage_6c: dict[str, Any],
    stage_6d: dict[str, Any],
    *,
    representation: str = "article",
) -> dict[str, Any]:
    """Evaluate Positive Controls, H1 (Transfer), H2 (Steering), H3a (Composition), and H3b (Synergy)."""
    s6a = stage_6a["by_representation"][representation]
    s6b_lodo = stage_6b[representation]["lodo"]
    s6b_lopo = stage_6b[representation]["lopo"]
    s6c = stage_6c[representation]
    s6d = stage_6d["by_representation"][representation]

    # Positive controls (D7-D8)
    pc_lodo = s6b_lodo["positive_controls_D7_D8"]
    pc_lopo = s6b_lopo["positive_controls_D7_D8"]
    pc_pass = bool(
        pc_lopo["mean_unit_diff"]["hits_at_10"] >= 0.30
        and pc_lodo["paired_log2_gain_vs_base"]["mean"] >= 1.0
        and pc_lodo["paired_log2_gain_vs_base"]["ci95"][0] > 0.0
        and pc_lodo["paired_log2_gain_vs_wrong_axis"]["ci95"][0] > 0.0
        and pc_lodo["paired_log2_gain_vs_corpus_diff"]["ci95"][0] > 0.0
    )

    # H1 — Transfer (LODO D1-D6)
    c_lodo = s6b_lodo["conceptual_D1_D6"]
    h1_beats_base = c_lodo["paired_log2_gain_vs_base"]["mean"] >= 0.50 and c_lodo["paired_log2_gain_vs_base"]["ci95"][0] > 0.0
    h1_beats_wrong = c_lodo["paired_log2_gain_vs_wrong_axis"]["mean"] >= 0.50 and c_lodo["paired_log2_gain_vs_wrong_axis"]["ci95"][0] > 0.0
    h1_beats_corp = c_lodo["paired_log2_gain_vs_corpus_diff"]["mean"] >= 0.50 and c_lodo["paired_log2_gain_vs_corpus_diff"]["ci95"][0] > 0.0
    h1_signflip = s6a["n_conceptual_axes_p_lt_005"] >= 4
    h1_beats_pole = c_lodo["paired_log2_gain_vs_target_pole"]["mean"] >= 0.25 and c_lodo["paired_log2_gain_vs_target_pole"]["ci95"][0] > 0.0

    # H2 — Steering (anchor-excluded non-circular split-half probe monotonicity + anti-collapse)
    h2_rho = s6c["conceptual_pooled_probe_rho"]
    h2_pass = bool(
        h2_rho["mean"] >= 0.60
        and h2_rho["ci95"][0] > 0.30
        and s6c["n_conceptual_axes_rho_ge_050"] >= 4
        and s6c["conceptual_mean_unique_frac_at_pm05"] >= 0.70
    )

    # H3a (Successful Composition) & H3b (Compositional Synergy) on preregistered beta in {0.5, 0.7} average
    def _eval_h3_block(d: dict[str, Any]) -> dict[str, Any]:
        h3a = bool(
            d["active_minus_inactive_gap"]["ci95"][0] > 0.0
            and d["frac_all_active_sign_aligned"] >= 0.60
            and d["novelty_n10_component_union"]["mean"] >= 0.20
            and d["target_log2_gain_vs_anchor"]["ci95"][0] > 0.0
            and d["target_log2_gain_vs_random_comp"]["ci95"][0] > 0.0
        )
        h3b = bool(h3a and d["target_log2_gain_vs_best_single"]["ci95"][0] > 0.0)
        h3b_strong = bool(h3b and d["target_log2_gain_vs_best_single"]["mean"] >= 0.50)
        return {
            "H3a_composition_passed": h3a,
            "H3b_synergy_passed": h3b,
            "H3b_strong_synergy_ge_050": h3b_strong,
            "active_minus_inactive_gap": d["active_minus_inactive_gap"],
            "frac_all_active_sign_aligned": d["frac_all_active_sign_aligned"],
            "n10_component": d["novelty_n10_component_union"]["mean"],
            "n10_fullstep": d["novelty_n10_fullstep_union"]["mean"],
            "n10_random": d["novelty_n10_matched_random"]["mean"],
            "target_gain_vs_anchor": d["target_log2_gain_vs_anchor"],
            "target_gain_vs_best_single": d["target_log2_gain_vs_best_single"],
            "target_gain_vs_random": d["target_log2_gain_vs_random_comp"],
        }

    h3_primary = _eval_h3_block(s6d["prereg_beta_05_07_avg"])
    h3_by_config = {k: _eval_h3_block(s6d[k]) for k in ("norm_beta_0.5", "norm_beta_0.7", "raw")}

    return {
        "representation": representation,
        "positive_controls_D7_D8": {
            "passed": pc_pass,
            "lopo_hits_at_10": pc_lopo["mean_unit_diff"]["hits_at_10"],
            "lodo_hits_at_10": pc_lodo["mean_unit_diff"]["hits_at_10"],
            "lodo_gain_vs_base": pc_lodo["paired_log2_gain_vs_base"],
        },
        "H1_transfer": {
            "passed": bool(h1_beats_base and h1_beats_wrong and h1_beats_corp and h1_signflip),
            "exceeds_target_pole_blending": bool(h1_beats_pole),
            "lodo_gain_vs_base": c_lodo["paired_log2_gain_vs_base"],
            "lodo_gain_vs_target_pole": c_lodo["paired_log2_gain_vs_target_pole"],
            "lodo_gain_vs_wrong_axis": c_lodo["paired_log2_gain_vs_wrong_axis"],
            "lodo_gain_vs_corpus_diff": c_lodo["paired_log2_gain_vs_corpus_diff"],
            "n_axes_signflip_p_lt_005": s6a["n_conceptual_axes_p_lt_005"],
        },
        "H2_steering": {
            "passed": h2_pass,
            "pooled_probe_rho": h2_rho,
            "n_axes_rho_ge_050": s6c["n_conceptual_axes_rho_ge_050"],
            "unique_frac_at_pm05": s6c["conceptual_mean_unique_frac_at_pm05"],
            "jaccard_at_pm05": s6c["conceptual_mean_jaccard_at_pm05"],
        },
        "H3a_composition": {
            "passed": h3_primary["H3a_composition_passed"],
            "primary_beta_05_07_avg": h3_primary,
            "by_config": h3_by_config,
        },
        "H3b_synergy": {
            "passed": h3_primary["H3b_synergy_passed"],
            "strong_ge_050": h3_primary["H3b_strong_synergy_ge_050"],
            "primary_gain_vs_best_single": h3_primary["target_gain_vs_best_single"],
        },
    }


# ---------------------------------------------------------------------------
# Research Figures & Report Generation
# ---------------------------------------------------------------------------
def plot_exp06_figures(
    stage_6a: dict[str, Any],
    stage_6b: dict[str, Any],
    stage_6c: dict[str, Any],
    stage_6d: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Generate two 2-panel summary figures: (1) Geometry & Transfer, (2) Steering & Composition."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: 8x8 cosine heatmap + LODO log2 rank gain by axis (article vs title vs phrase)
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    cos_mat = np.asarray(stage_6a["by_representation"]["article"]["cosine_matrix"])
    im = ax1.imshow(cos_mat, cmap="coolwarm", vmin=-0.6, vmax=1.0)
    ax1.set_xticks(range(len(ALL_AXES)))
    ax1.set_yticks(range(len(ALL_AXES)))
    labels = [f"{ax} ({AXIS_METADATA[ax]['short']})" for ax in ALL_AXES]
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax1.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(ALL_AXES)):
        for j in range(len(ALL_AXES)):
            ax1.text(j, i, f"{cos_mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="#111")
    ax1.set_title("Stage 6A: Pairwise Direction Cosines (Article Rep)", fontweight="bold")
    fig1.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    x = np.arange(len(ALL_AXES))
    w = 0.25
    colors = {"article": "#1f77b4", "title": "#ff7f0e", "phrase": "#2ca02c"}
    for idx, rep in enumerate(REPRESENTATIONS):
        vals = [stage_6b[rep]["lodo"]["per_axis"][ax]["vs_base_pair_boot"]["mean"] for ax in ALL_AXES]
        ax2.bar(x + (idx - 1) * w, vals, width=w, label=rep, color=colors[rep], alpha=0.88)
    pole_vals = [stage_6b["article"]["lodo"]["per_axis"][ax]["target_pole_only"]["mean_log2_rank_gain_vs_base"] for ax in ALL_AXES]
    ax2.plot(x, pole_vals, "ko--", markersize=5, linewidth=1.2, label="article target-pole-only")
    ax2.axhline(0.0, color="#444", linewidth=0.9)
    ax2.axhline(0.5, color="#888", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{ax}\n{AXIS_METADATA[ax]['short']}" for ax in ALL_AXES], fontsize=8)
    ax2.set_ylabel("LODO Mean Δ log2(rank) vs α=0 (higher = better)")
    ax2.set_title("Stage 6B: Cross-Domain Transfer (LODO) Across 3 Representations", fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig1.tight_layout()
    p1 = output_dir / "exp06_geometry_and_transfer.png"
    fig1.savefig(p1, dpi=200)
    plt.close(fig1)

    # Figure 2: Stage 6C Sweep (monotonicity & hub collapse) + Stage 6D Composition Pareto (Alignment vs N10)
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    alphas = list(SWEEP_ALPHAS)
    for ax_code in CONCEPTUAL_AXES:
        curve = [stage_6c["article"]["per_axis"][ax_code]["mean_heldout_probe_curve"][str(a)] for a in alphas]
        ax3.plot(alphas, curve, marker="o", linewidth=1.7, label=f"{ax_code} ({AXIS_METADATA[ax_code]['short']})")
    ax3.axvline(0.0, color="#666", linestyle="--", linewidth=0.9)
    ax3.set_xlabel("Steering Coefficient α")
    ax3.set_ylabel("Mean Top-10 Projection on Held-Out Split-Half Probe")
    ax3.set_title("Stage 6C: Non-Circular Steering Sweep (13 Anchors, Article Rep)", fontweight="bold")
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(linestyle="--", alpha=0.35)

    cfgs = ["norm_beta_0.3", "norm_beta_0.5", "norm_beta_0.7", "norm_beta_1.0", "raw", "orth_beta_0.5", "orth_beta_0.7"]
    s6d_art = stage_6d["by_representation"]["article"]
    for cname in cfgs:
        d = s6d_art[cname]
        n10 = d["novelty_n10_component_union"]["mean"]
        gap = d["active_minus_inactive_gap"]["mean"]
        gain = d["target_log2_gain_vs_anchor"]["mean"]
        marker = "s" if cname.startswith("orth") else ("D" if cname == "raw" else "o")
        ax4.scatter(n10, gap, s=85, marker=marker, zorder=3)
        ax4.annotate(f"{cname}\n(Δlog2={gain:+.2f})", (n10, gap), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax4.axhline(0.0, color="#666", linestyle="--", linewidth=0.9)
    ax4.axvline(0.20, color="#888", linestyle=":", linewidth=1.0)
    ax4.set_xlabel("Compositional Novelty N_10 (fraction absent from constituent top-50s)")
    ax4.set_ylabel("Held-Out Probe Gap (Active − Inactive)")
    ax4.set_title("Stage 6D: Composition Alignment vs. Novelty Trade-Off (16 Recipes)", fontweight="bold")
    ax4.grid(linestyle="--", alpha=0.35)
    fig2.tight_layout()
    p2 = output_dir / "exp06_steering_and_composition.png"
    fig2.savefig(p2, dpi=200)
    plt.close(fig2)
    return p1, p2
