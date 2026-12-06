"""Original offline prefixes for Fisher estimation and independent validation."""

import re


def _prefixes(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.splitlines() if line.strip())


ANCHOR_PREFIXES: tuple[str, ...] = _prefixes("""
At dusk Iona carried a cracked lantern past three shuttered bakeries toward the wharf.
A sleepy terrier followed our chalk arrows until the path ended beside a greenhouse.
Dev tucked a spare button into the envelope before mailing his sister the pattern.
The orchard keeper returned at noon with pockets full of pebbles and apricot pits.
While the kettle rattled, Marta sketched the crooked chimney from her kitchen stool.
A paper dragon hung above the tailor's counter and twitched whenever customers entered.
Oren found a brass hook beneath the stair runner during the autumn cleanup.
Snow gathered on the bicycle basket while Nia argued with the station clock.
The ferryman lent me a dry scarf and pointed toward the opposite embankment.
Six wooden spoons clattered to the floor when Lila bumped the pantry shelf.
Jules traced the watermark on the invitation against a window smeared with rain.
Our neighbor brought saffron rolls and left them cooling on the stone sill.
A tangle of blue ribbon marked the gate where Toma had repaired the hinge.
When the parade turned uphill, a drummer waved to the children behind the railings.
At the figure drawing class, Ruth mistook her charcoal stub for a burnt match.
The florist rescued two bent tulips and propped them inside an empty soda bottle.
Clay roof tiles overlap so wind-driven rain tends to travel along the outer surface.
An unglazed earthen pot cools its contents as moisture evaporates through its porous wall.
Cedar shavings compress unevenly when a broad roller presses them into damp paper.
A sundial marked for one latitude can show offsets when installed elsewhere without adjustment.
Felt pads beneath a cabinet soften the contact between its feet and glazed flooring.
Salt grains on wet paint leave tiny pits after the surface hardens and dries.
A copper gutter expands slightly during sunny afternoons and contracts after the roof cools.
Separate dye baths can give adjoining pieces of linen noticeably different shades of indigo.
Water running down a folded leaf often collects near its pointed lower tip.
Woven rush mats dry more evenly when air reaches both sides of the weave.
A broad rake moves loose gravel faster but may catch on protruding roots.
Hollow bamboo stems carry air across the channels cut near their capped ends.
Removing the outer jacket from a cable exposes the smaller wires bundled within.
Layers of gauze diffuse window light while preserving the rough outline of nearby buildings.
A serrated scraper breaks dried wax into crumbs that can be swept away.
Parchment hinges let a mounted drawing shift slightly when changes in humidity swell the paper.
Please slide the linen sample toward me before opening the drawer with the fasteners.
Could you write May's delivery number on the back of that orange receipt?
Leave the kettle unplugged and arrange the mugs along the unpainted bench outside.
If Niko calls about the folding screens, tell him the taller one still wobbles.
As you unpack the mosaic squares, sort the chipped pieces into the shallow tray.
Bring your own pencil to the survey and borrow a clipboard from the attendant.
Can we move the rehearsal to Friday after the courtyard gate has been repaired?
Mark the seam with chalk, then show me where the fabric should fold.
Take the western stairs if the lift stops at the floor with striped shutters.
When you hear the second bell, carry the pastry basket into the side room.
Please count the spare knobs while I measure the distance between these holes.
Hold this ruler against the inside frame and read me the nearest etched mark.
Would you hold a corner of the map while I redraw the creek boundary?
Set the loose washers beside their matching screws before returning the wrench to Lina.
Keep the silk wrapper around the vase until its padded cradle is ready.
Tell the cook we have saved an extra chair near the unlit fireplace.
petals = [name.strip() for name in dried_petals if name.endswith('a')]
parcel_total = sum(box.mass for box in shipment if box.label == 'fern')
frost_marks = {hour: value for hour, value in dawn_log if value < -2}
curtain_sizes = tuple(width + 4 for width in measured_openings if width)
quiet_lanes = sorted(lane.name for lane in lanes if lane.traffic < 8)
unmatched_hooks = [hook for hook in brass_hooks if hook.size not in slots]
berry_cart = dict(zip(orphan_labels, weighed_baskets, strict=True))
late_signals = [tick - start_tick for tick in rings if tick >= noon_tick]
rim_colors = [shade.lower() for shade in palette if shade != 'plum']
tin_count = sum(piece.kind == 'tin' for piece in found_objects)
wrapped_cards = [(tag, card[:12]) for tag, card in holiday_stack]
straight_rungs = {rung.index for rung in wooden_ladder if not rung.bent}
ribbon_pairs = [(left, right) for left, right in knots if left != right]
glaze_order = tuple(item.tone for item in pottery if item.glazed)
bowed_slats = [slat for slat in bench_parts if slat.depth > tolerance]
tide_flags = {dock: level > crest for dock, level in tide_readings}
""")

KL_VAL_PREFIXES: tuple[str, ...] = _prefixes("""
The crossing guard rescued a stray mitten before the street sweeper rounded the bend.
Eleni watched a cloud of gnats drift above the cistern while the mortar set.
Nolan hid the dented compass behind a jar of spare keys in his hall.
A line of muddy footprints stopped abruptly at the fence of the lavender plot.
Pia felt the platform vibrate before the headlights appeared beyond the quarry wall.
The cobbler placed each shoe on a different shelf to remember which heel needed repair.
A spotted cat investigated the garden hose and backed away when the nozzle hissed.
Omar brushed a curled leaf off the photograph and slipped it beneath the blotter.
Just before dawn, the milk wagon crossed the ridge with one wheel squeaking.
Kiri folded the concert program into a fan and waved it near her ear.
Anya found the missing thimble wedged inside the wooden handle of the basket.
We heard someone stacking chairs across the alley after the mural unveiling ended.
The dye maker carried a pot of cold water to the bed of marigolds.
A red kite disappeared over the limestone ridge as the field grew quiet.
Lev wrote a shopping list on a torn sleeve from the record shop.
The custodian smiled when the repaired skylight cast a clean oval on the stairs.
Tiny bubbles trapped in fresh resin can rise before the material begins to set.
Knotted cords can retain their shape when brushed with a thin layer of glue.
Wide seams leave enough fabric for a tailor to adjust the fit later.
Air trapped between folded newspaper sheets slows heat loss from a jar inside.
A barn door with sagging hinges may scrape the sill when pushed inward.
Cutting sheet cork with a dull blade leaves an irregular edge full of crumbs.
Weakly bound pigment often lifts from a wall when rubbed with a moist cloth.
A wool comb separates shorter fibers from long strands as the fleece is drawn through.
Fine grit dulls a polished surface by creating shallow scratches that scatter incident light.
A pair of braces under a table prevents its legs from leaning sideways.
Ground pumice gives wet soap a rough texture that helps dislodge old paint.
Uneven mortar joints guide rain toward particular points along a low garden wall.
A narrow hoe reaches around fragile shoots without disturbing as much adjacent soil.
Thin veneers can curl when one face loses moisture faster than the other.
Dry reeds rattle against each other whenever gusts sweep across their exposed tips.
A balance scale settles when the torque from each hanging pan is equal.
Could you label the square jars before the evening shift arrives for inventory?
Pass one bundle around and put any remaining fabric on the empty rocker.
When the red bead reaches the top, turn the dial until it clicks.
Please reserve the last corner table for the two volunteers collecting the tickets.
Tell the frame maker this drawing needs a backing wider than the sample.
If Rhea returns early, show her the new shelf behind the green curtain.
Do we have enough cardboard to line both drawers in the tool cabinet?
Count the unlit windows and relay the number to the caretaker by the gate.
Place a thin wedge beneath the squeaky stool so it sits level again.
Wait near the mural until Soren carries the folding chairs upstairs after practice.
Bring two cups of warm cider to the volunteers at the eastern entrance.
Check the envelope for a linen swatch before you throw away the wrapper.
May I borrow the square brush you used to dust those porcelain cups?
Set out the peeled pears but keep the bruised ones for the compote.
Take an extra sack along in case the trail marker has fallen again.
Leave the small hinges loose until I can check the spacing of the panels.
damp_pages = [page.number for page in ledger if page.moisture >= threshold]
puzzle_tray = tuple(piece.spin(1) for piece in loose_pieces if piece.corner)
garden_chits = {plant.slot: plant.cost for plant in seed_catalog if plant.perennial}
pan_coatings = [pan.finish for pan in drying_rack if pan.depth <= 7]
spindle_bins = dict(zip(cubby_numbers, painted_spindles, strict=True))
missing_flags = [flag.code for flag in pennants if not flag.attached]
button_spans = [button.width * 2 for button in repair_tin if button.wooden]
herb_notes = [(stem.name, stem.scent) for stem in clipped_herbs if stem.fresh]
cloth_lengths = sorted(swath.length for swath in remnants if swath.hue == 'rust')
portal_latches = {gate.id: gate.latch for gate in canal_gates if gate.closed}
boat_ends = [hull.stern for hull in skiffs if hull.material == 'cedar']
loose_beads = sum(bead.thread is None for bead in broken_necklace)
wax_scraps = tuple(chunk.weight for chunk in melted_tapers if chunk.coarse)
slate_lots = [(tile, tile.grade) for tile in sorted_slates if tile.usable]
paper_swatches = [strip.fiber for strip in sample_book if strip.watermarked]
rail_gaps = {stop: span for stop, span in measured_rails if span > 3}
""")

_MOM2_TOPICS = _prefixes("""
a balsa glider beneath the landing
a copper ladle beside the open drain
a chalk tablet behind the schoolhouse
a reed sieve above the flour sack
a square crayon inside the dispatch box
a velvet buckle under the display stand
a wax seal beside the paper garland
a linen marker between two almanacs
a wicker tray near the broken shutter
a carved whistle behind a chalkboard
a spruce shim inside the door jamb
a cork bead beneath the loom
a flax wick near the candle mold
a zinc label against the slate planter
a cotton tassel beside the stage curtain
a clay weight beyond the footbridge
""")

INDEPENDENT_MOM2_PREFIXES: tuple[str, ...] = tuple(
    template.format(topic) for template in (
        "A conservator documented {} while checking for damage.",
        "We noticed {} before the evening workshop closed early.",
        "During inventory, someone mentioned {} without recording an estimate.",
        "The curator photographed {} for a record of misplaced objects.",
        "In the notebook {} appears as the subject of a sketch.",
        "According to the ledger, {} belongs with the donated collection.",
        "Light fell across {} as shutters opened onto the yard.",
        "Two apprentices measured {} while their instructor waited at the entrance.",
    ) for topic in _MOM2_TOPICS
)


def verify_no_overlap(prefixes, benchmark_texts, min_ngram=6) -> bool:
    """Check case-insensitive word n-grams, ignoring punctuation and whitespace."""
    if min_ngram < 1:
        raise ValueError("min_ngram must be positive")

    def ngrams(text):
        words = re.findall(r"[^\W_]+", text.casefold())
        return zip(*(words[i:] for i in range(min_ngram)))

    forbidden = {gram for prefix in prefixes for gram in ngrams(prefix)}
    return all(forbidden.isdisjoint(ngrams(text)) for text in benchmark_texts)
