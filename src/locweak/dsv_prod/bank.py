"""Frozen text-only contexts. The preservation prompts are for the UnKE fit only."""


def contexts(bare):
    return bare, "In an encyclopedia entry, " + bare, "According to published records, " + bare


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

WIKIBANK48 = WIKIBANK24_A + WIKIBANK24_B
EXAMPLES = tuple((s, q) for s, bare in WIKIBANK48 for q in contexts(bare))

BACKGROUND = (
    ("Mount Everest", "Mount Everest is part of the mountain range called the"),
    ("Photosynthesis", "Photosynthesis converts sunlight into"),
    ("The Odyssey", "The Odyssey is traditionally attributed to the poet"),
    ("World War II", "World War II ended in the year"),
    ("gold", "The chemical symbol for gold is"),
    ("Jupiter", "Jupiter is the largest planet in our"),
    ("Michael Phelps", "Michael Phelps won Olympic gold medals in the sport of"),
    ("Beethoven", "Beethoven composed nine"),
)
UNIV20 = BACKGROUND + (
    ("Sahara Desert", "The Sahara Desert lies in northern"),
    ("Great Barrier Reef", "The Great Barrier Reef lies off the coast of"),
    ("Machu Picchu", "Machu Picchu is an Inca site in"),
    ("Eiffel Tower", "The Eiffel Tower stands in the city of"),
    ("Isaac Newton", "Isaac Newton formulated the laws of"),
    ("Marie Curie", "Marie Curie pioneered the study of"),
    ("Charles Darwin", "Charles Darwin proposed evolution by natural"),
    ("DNA", "The two strands of DNA form a double"),
    ("Chlorophyll", "Chlorophyll gives leaves their characteristic color of"),
    ("Hamlet", "The tragedy Hamlet was written by"),
    ("Mona Lisa", "The Mona Lisa was painted by"),
    ("The Starry Night", "The Starry Night was painted by Vincent van"),
)


PRESERVATION = tuple(q for _, q in UNIV20)
