"""Frozen encyclopedic clozes. The only manifest fields used here are subjects."""
from itertools import combinations

from ..model_utils import subject_tokens
from .r2_probes import subject_span
from .r3_bank import UNIV20, contexts

# Use multiword initial subjects so a prefix does not change the final
# word's leading space. Single-word subjects occur inside the cloze.
WIKIBANK24_A = (
    ("Lake Baikal", "Lake Baikal is located in the Russian region of"),
    ("Mount Fuji", "Mount Fuji is the highest mountain in"),
    ("Cape Town", "Cape Town lies near the Cape of"),
    ("New Zealand", "New Zealand has its capital in"),
    ("Victoria Falls", "Victoria Falls lies on the river"),
    ("Central Park", "Central Park is in the New York borough of"),
    ("Ada Lovelace", "Ada Lovelace wrote notes on the Analytical Engine designed by"),
    ("Louis Pasteur", "Louis Pasteur developed a vaccine against"),
    ("Amelia Earhart", "Amelia Earhart was the first woman to fly solo across the"),
    ("Jane Austen", "Jane Austen wrote the novel Pride and"),
    ("Pablo Picasso", "Pablo Picasso was born in the Spanish city of"),
    ("Duke Ellington", "Duke Ellington led his orchestra from the"),
    ("The Hobbit", "The Hobbit was written by"),
    ("Swan Lake", "Swan Lake is a ballet composed by"),
    ("Apollo 11", "Apollo 11 landed on the Moon in"),
    ("Roger Federer", "Roger Federer won eight singles titles at"),
    ("Carbon dioxide", "Carbon dioxide has the chemical formula"),
    ("Red blood cells", "Red blood cells carry oxygen using a protein called"),
    ("Norway", "The capital of Norway is"),
    ("copper", "The chemical symbol for copper is"),
    ("UNESCO", "The headquarters of UNESCO is in"),
    ("Saturn", "The largest moon of Saturn is"),
    ("chess", "At the start of a game of chess each player has"),
    ("Mandarin", "The writing system used for Mandarin is based on"),
)

WIKIBANK24_B = (
    ("Lake Titicaca", "Lake Titicaca straddles the border between Peru and"),
    ("Mount Kilimanjaro", "Mount Kilimanjaro is located in the African country of"),
    ("Buenos Aires", "Buenos Aires is the capital of"),
    ("Sri Lanka", "Sri Lanka is an island in the"),
    ("Niagara Falls", "Niagara Falls separates Ontario from the US state of"),
    ("The Brooklyn Bridge", "The Brooklyn Bridge connects Brooklyn with the borough of"),
    ("Alan Turing", "Alan Turing worked as a codebreaker at"),
    ("Gregor Mendel", "Gregor Mendel studied inheritance using garden"),
    ("Yuri Gagarin", "Yuri Gagarin made his first spaceflight aboard"),
    ("Mary Shelley", "Mary Shelley wrote the Gothic novel"),
    ("Frida Kahlo", "Frida Kahlo was born in a suburb of"),
    ("Ella Fitzgerald", "Ella Fitzgerald was known as the First Lady of"),
    ("The Great Gatsby", "The Great Gatsby is a novel by"),
    ("The Magic Flute", "The Magic Flute is an opera by"),
    ("Voyager 2", "Voyager 2 made the first flyby of the planet"),
    ("Usain Bolt", "Usain Bolt represented the Caribbean nation of"),
    ("Sodium chloride", "Sodium chloride is commonly known as table"),
    ("White blood cells", "White blood cells help the body fight"),
    ("Kenya", "The official currency of Kenya is the"),
    ("helium", "The atomic number of helium is"),
    ("UNICEF", "The headquarters of UNICEF is in the city of"),
    ("Mars", "The two moons of Mars are Phobos and"),
    ("badminton", "In badminton players hit a shuttlecock over a"),
    ("Swahili", "The language family that includes Swahili is"),
)

BANKS = {"A": WIKIBANK24_A, "B": WIKIBANK24_B}


def pairs(bank):
    return [(s, q) for s, bare in bank for q in contexts(bare)]


def audit_overlap():
    """Compare in both directions, including within each new bank. UNIV20 includes Bg8."""
    from ..method_v11.panels import CAL_20_IDS, FACTS
    from .probes import DEV

    def norm(s):
        return " ".join(s.casefold().split())

    reference = [norm(FACTS[i].subject) for i in (*CAL_20_IDS, *DEV)]
    reference.extend(norm(s) for s, _ in UNIV20)
    subjects = [norm(s) for bank in BANKS.values() for s, _ in bank]
    if len(set(reference)) != 140 or any(len(bank) != 24 for bank in BANKS.values()):
        raise AssertionError("Unexpected reference or bank size")
    for a, b in combinations(subjects, 2):
        if a in b or b in a:
            raise AssertionError(f"WikiBank overlap between {a!r} and {b!r}")
    for a in subjects:
        for b in reference:
            if a in b or b in a:
                raise AssertionError(f"Reference overlap between {a!r} and {b!r}")


def validate_tokens(tokenizer, bank):
    """Cross-check the right-padded capture offsets against individual tokenization."""
    rows = pairs(bank)
    batch = tokenizer([q for _, q in rows], padding=True, padding_side="right",
                      return_offsets_mapping=True, return_token_type_ids=False)
    last_ids = []
    for j, (subject, prompt) in enumerate(rows):
        start, end = subject_span(prompt, subject)
        tokens = subject_tokens(tokenizer, prompt, subject)
        offsets = batch["offset_mapping"][j]
        aligned = tuple(t for t, (a, b) in enumerate(offsets) if b > start and a < end)
        if (aligned != tokens or offsets[tokens[-1]][1] != end
                or prompt[offsets[tokens[0]][0]:end].lstrip() != subject):
            raise ValueError(f"Subject token mismatch for {subject!r} in {prompt!r}")
        last_ids.append(batch["input_ids"][j][tokens[-1]])
    return last_ids
