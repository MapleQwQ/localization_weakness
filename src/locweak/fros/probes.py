"""Author candidates using only a relation, subject and bare prompt.

Only Audit indexes the official text. Locality subjects aren't annotated in the
manifest, so test every candidate entity as a whole phrase anywhere in each
same-relation locality prompt. Paraphrases also inherit their owner's entity.
"""

import re
import unicodedata
from dataclasses import dataclass

from ..dsv_prod.registry import PILOT20
from ..method_v9 import data
from ..types import EditRequest

PANELS = (
    "RelMatch-Unfiltered",
    "RelMatch-Conf1",
    "Generic-Unfiltered",
    "Generic-Conf1",
)
PRIMARY = PANELS[0]


@dataclass(frozen=True)
class Probe:
    text: str
    entity: str
    relation: str


# Fixed orders, independent of all models and outcomes. Completions are never
# supplied for preservation probes.
FACTS = {
    "P27": (
        "The country of citizenship of {} is",
        "Barack Obama|George Washington|Abraham Lincoln|John F. Kennedy|Donald Trump|Joe Biden|Nelson Mandela|Mahatma Gandhi|Justin Trudeau|Angela Merkel|Emmanuel Macron|Winston Churchill|Vladimir Putin|Shinzo Abe|Jawaharlal Nehru|Franklin D. Roosevelt|Thomas Jefferson|George W. Bush|Ronald Reagan|Jacinda Ardern|Xi Jinping|Bill Clinton|Margaret Thatcher|Charles de Gaulle",
    ),
    "P178": (
        "The software company that developed {} is",
        "Google Chrome|Windows XP|Photoshop|Google Maps|Windows 95|iOS|Windows 11|Google Earth|macOS|Safari|Google Docs|Adobe Illustrator|Windows Vista|Final Cut Pro|Gmail|Excel|Adobe InDesign|Microsoft Word|Android Studio|Windows 7|Visual Studio|Google Drive|Google Translate|Adobe Lightroom",
    ),
    "P176": (
        "The manufacturer of the {} is",
        "Toyota Corolla|Ford Mustang|Airbus A380|Tesla Model S|Boeing 747|Honda Civic|Samsung Galaxy S8|Ford F-150|Toyota Camry|Nissan Leaf|Sony PlayStation|Volkswagen Golf|Tesla Model X|Chevrolet Corvette|Porsche 911|Boeing 737|Airbus A320|Toyota Prius|Ford Model T|Tesla Model 3|Nissan Altima|Honda Accord|Mazda MX-5|BMW X5",
    ),
    "P36": (
        "The capital city of {} is",
        "France|Japan|Italy|Germany|Canada|Egypt|Australia|India|China|Brazil|Thailand|Greece|Spain|Portugal|Argentina|Poland|Norway|Russia|Kenya|Austria|Sweden|Denmark|Hungary|Peru",
    ),
    "P103": (
        "The native language of {} was",
        "William Shakespeare|Johann Wolfgang von Goethe|Leo Tolstoy|Victor Hugo|Charles Dickens|Mark Twain|Miguel de Cervantes|Dante Alighieri|Jane Austen|Fyodor Dostoevsky|Alexander Pushkin|Marcel Proust|Ernest Hemingway|Friedrich Schiller|Virginia Woolf|Edgar Allan Poe|Molière|Anton Chekhov|William Wordsworth|Gustave Flaubert|Emily Dickinson|George Orwell|Honoré de Balzac|Agatha Christie",
    ),
    "P30": (
        "{} is located on the continent of",
        "Kenya|Nigeria|Ghana|Ethiopia|Uganda|Zimbabwe|Zambia|Botswana|Tanzania|Madagascar|Rwanda|Senegal|Mali|Angola|Cameroon|Namibia|Chad|Mozambique|Sudan|Gabon|Malawi|Tunisia|Algeria|Somalia",
    ),
    "P17": (
        "The city of {} is located in the country of",
        "Paris|Tokyo|Berlin|Rome|Beijing|Sydney|Madrid|Dublin|Lisbon|Oslo|Stockholm|Munich|Shanghai|Kyoto|Melbourne|Cairo|Moscow|Warsaw|Athens|Bangkok|Barcelona|Toronto|Mumbai|Vienna",
    ),
    "P159": (
        "The global headquarters of {} are located in the city of",
        "Google|Apple Inc.|Amazon|Microsoft|Meta Platforms|Netflix|Starbucks|The Coca-Cola Company|Walmart|Intel|Nike|IBM|BMW|Toyota Motor Corporation|Sony|Adidas|Ford Motor Company|Nvidia|Salesforce|Cisco Systems|Boeing|Spotify|JPMorgan Chase|The Walt Disney Company|Goldman Sachs|PepsiCo|Procter & Gamble|Oracle Corporation|General Motors|Ferrari|Porsche|Uber",
    ),
    "P140": (
        "The religion practiced by {} was",
        "Pope John Paul II|Mother Teresa|Pope Benedict XVI|Pope Leo XIII|Martin Luther|Pope John XXIII|Saint Augustine of Hippo|Thomas Aquinas|Pope Pius XII|John Calvin|Francis of Assisi|Muhammad Ali|Malcolm X|Martin Luther King Jr.|Billy Graham|Desmond Tutu|Saladin|Ayatollah Khomeini|John Wesley|Pope Paul VI|Ignatius of Loyola|Pope Pius IX|John Knox|Charles Spurgeon|Siddhartha Gautama|Pope Pius XI|Teresa of Ávila|Padre Pio|Pope Gregory I|Pope Innocent III|Pope Pius X|Pope John Paul I",
    ),
    "P641": (
        "The sport for which {} is best known is",
        "Michael Jordan|Serena Williams|Tiger Woods|Roger Federer|LeBron James|Kobe Bryant|Rafael Nadal|Wayne Gretzky|Tom Brady|Lionel Messi|Cristiano Ronaldo|Stephen Curry|Novak Djokovic|Shaquille O’Neal|Babe Ruth|Muhammad Ali|Venus Williams|Magic Johnson|Larry Bird|Michael Phelps|Usain Bolt|Derek Jeter|Diego Maradona|Andre Agassi",
    ),
}

GENERIC = (
    ("P36", "Belgium", "The capital of Belgium is"),
    ("P50", "Hamlet", "The play Hamlet was written by"),
    ("P17", "Mount Fuji", "Mount Fuji is located in"),
    ("P364", "Ratatouille", "The original language of the film Ratatouille is"),
    ("P57", "Titanic", "The 1997 film Titanic was directed by"),
    (
        "P19",
        "Wolfgang Amadeus Mozart",
        "Wolfgang Amadeus Mozart was born in the city of",
    ),
    ("P36", "China", "The capital of China is"),
    ("P50", "Pride and Prejudice", "Pride and Prejudice was written by"),
    ("P30", "Ghana", "Ghana is on the continent of"),
    ("P176", "Toyota Prius", "The Toyota Prius is manufactured by"),
    ("P36", "Germany", "Germany's capital city is"),
    ("P17", "Eiffel Tower", "The Eiffel Tower is in the country of"),
    ("P50", "1984", "The novel 1984 was written by"),
    ("P36", "Japan", "Japan's capital city is"),
    ("P178", "Windows 10", "Windows 10 was developed by"),
    ("P641", "Roger Federer", "Roger Federer is famous for playing"),
    ("P50", "Macbeth", "The tragedy Macbeth was written by"),
    ("P36", "Italy", "The capital of Italy is"),
    ("P57", "Jaws", "The film Jaws was directed by"),
    ("P36", "France", "The capital of France is"),
)

# Alternative phrasings in fixed fallback order. No inspection of targets.
FRAMES = {
    "P27": (
        "{} holds citizenship in",
        "The country of which {} is a citizen is",
        "{} is a national of",
    ),
    "P178": (
        "The developer of {} is",
        "The software {} was created by",
        "The company behind the development of {} is",
    ),
    "P176": (
        "The manufacturer of the {} is",
        "The {} was manufactured by",
        "The company that produced the {} is",
    ),
    "P36": (
        "The city serving as the capital of {} is",
        "The capital city of {} is",
        "The seat of government and capital of {} is",
    ),
    "P103": (
        "The first language of {} is",
        "The language {} learned as a mother tongue is",
        "The native language spoken by {} is",
    ),
    "P30": (
        "The continent on which {} lies is",
        "{} is situated on the continent of",
        "The continent containing {} is",
    ),
    "P17": (
        "The country containing {} is",
        "The town of {} is situated in",
        "The country in which {} lies is",
    ),
    "P159": (
        "The headquarters of {} are located in",
        "{} has its head office in",
        "The city where {} is headquartered is",
    ),
    "P140": (
        "The religion practiced by {} is",
        "The religious faith of {} is",
        "{} adheres to the faith of",
    ),
    "P641": (
        "The sport played by {} is",
        "{} is famous for playing the sport of",
        "The sport in which {} competed is",
    ),
}


def requests():
    return [
        EditRequest(
            i,
            "counterfact",
            r["prompt"],
            target=r["target"],
            subject=r["subject"],
            metadata={"relation_id": r["metadata"]["relation_id"]},
        )
        for i, r in data.pilot().items()
        if i in PILOT20
    ]


def candidates(prompt, subject, relation):
    eq = [Probe(t.format(subject), subject, relation) for t in FRAMES[relation]]
    eq.extend(
        Probe(prefix + prompt, subject, relation)
        for prefix in ("According to the encyclopedia, ", "As a matter of fact, ")
    )
    frame, names = FACTS[relation]
    rel = [
        Probe(frame.format(s), s, relation) for s in names.split("|") if s != subject
    ]
    generic = [Probe(t, s, r) for r, s, t in GENERIC if r != relation and s != subject]
    return eq, rel, generic


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


class Audit:
    def __init__(self, tok, records):
        self._encode = lambda s: tuple(tok.encode(s, add_special_tokens=False))
        self._official = []
        for r in records:
            for positive, texts in (
                (True, r["generalization_prompts"]),
                (False, [p for p, _ in r["locality"]]),
            ):
                for text in texts:
                    self._official.append(
                        (
                            norm(text),
                            self._encode(text),
                            r["metadata"]["relation_id"],
                            norm(r["subject"]) if positive else None,
                            r["id"],
                        )
                    )

    @classmethod
    def full(cls, tok):
        d = data.load_splits()
        return cls(tok, d["dev100"] + d["calibration"])

    def flags(self, probe, owner=None):
        """Return only booleans. Separate own paraphrases from other matches."""
        s, tokens, entity = (
            norm(probe.text),
            self._encode(probe.text),
            norm(probe.entity),
        )
        result = {
            "string": False,
            "token": False,
            "substring": False,
            "entity_relation": False,
            "own_fact": False,
        }
        for text, ids, relation, name, case in self._official:
            result["string"] |= s == text
            result["token"] |= tokens == ids
            result["substring"] |= min(len(s), len(text)) >= 8 and (
                s in text or text in s
            )
            if relation == probe.relation and (
                name == entity or f" {entity} " in f" {text} "
            ):
                own = owner == case and name == entity
                result["own_fact" if own else "entity_relation"] = True
        return result


def conflicts(flags, *, allow_target_fact=False):
    return any(
        v
        for k, v in flags.items()
        if not (allow_target_fact and k in ("own_fact", "entity_relation"))
    )


def screened(req, audit, *, allow_positive_fact=False):
    if req.id not in PILOT20:
        raise ValueError("Pilot-20 only")
    pools = candidates(req.prompt, req.subject, req.metadata["relation_id"])
    kept, stats = [], {}
    overlap = 0
    for key, pool in zip(("eq", "relation", "generic"), pools, strict=True):
        owner = req.id if key == "eq" else None
        checks = [audit.flags(p, owner) for p in pool]
        exception = allow_positive_fact and key == "eq"
        accepted = [
            (p, f)
            for p, f in zip(pool, checks, strict=True)
            if not conflicts(f, allow_target_fact=exception)
        ]
        clean = [p.text for p, _ in accepted]
        n = len(pool) - len(clean)
        selected = accepted[:2] if owner else accepted
        stats[key] = {
            "total": len(pool),
            "rejected": n,
            "rate": n / len(pool),
            "flags": {k: sum(f[k] for f in checks) for k in checks[0]},
            "selected_flags": {k: sum(f[k] for _, f in selected) for k in checks[0]},
        }
        overlap += sum(
            conflicts(audit.flags(p, owner), allow_target_fact=exception)
            for p, _ in selected
        )
        if overlap:
            raise AssertionError("Selected overlap")
        kept.append(clean)
    eq, rel, generic = kept
    if len(eq) < 2 or min(len(rel), len(generic)) < 4:
        raise ValueError(
            f"{req.id}: insufficient audited candidates under current fact policy"
        )
    return (
        [req.prompt, *eq[:2]],
        rel,
        generic,
        {
            "pools": stats,
            "prohibited_overlap": overlap,
            "positive_fact_exception": allow_positive_fact,
            "official_prompts": len(audit._official),
        },
    )


def select(rel, generic, margin, *, n_avail=None):
    panels = {}
    for name in PANELS:
        pool = rel if name.startswith("RelMatch") else generic
        diagnostic = name.endswith("Conf1")
        eligible = [q for q in pool if not diagnostic or margin[q] >= 1.0]
        if n_avail is not None:
            n_avail[name] = len(eligible)
        if len(eligible) < 4 and not diagnostic:
            raise ValueError(f"Insufficient W0 candidates for {name}")
        panels[name] = eligible[:4] if len(eligible) >= 4 else None
    return panels
