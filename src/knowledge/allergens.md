# Allergen words for the emphasis check

Read by `src/stages/pack_checks.py::check_allergen_emphasis`. This is **data,
not code**: add a word to a line below and every run picks it up.

The habit this encodes: in the ingredients list, every allergen must stand out
from the rest of the text - in **bold** or in CAPITALS. That is common UK and EU
labelling practice (the 14 major allergens). It is a design check, not a legal
sign-off: regional rules differ, and the check never says a pack is compliant.

Format: one group per line, starting with "- ", the group name, a colon, then
the words that name it on a pack, separated by commas. Matching ignores case
and needs whole words, so list plurals separately.

- Cereals containing gluten: wheat, spelt, khorasan, rye, barley, oat, oats
- Crustaceans: crustacean, crustaceans, prawn, prawns, crab, lobster, shrimp, shrimps
- Eggs: egg, eggs
- Fish: fish, anchovy, anchovies, cod, salmon, tuna
- Peanuts: peanut, peanuts, groundnut, groundnuts
- Soybeans: soy, soya, soybean, soybeans
- Milk: milk, butter, cream, cheese, yoghurt, yogurt, whey, lactose
- Nuts: almond, almonds, hazelnut, hazelnuts, walnut, walnuts, cashew, cashews, pecan, pecans, brazil nut, brazil nuts, pistachio, pistachios, macadamia, macadamias
- Celery: celery, celeriac
- Mustard: mustard
- Sesame: sesame
- Sulphites: sulphite, sulphites, sulphur dioxide
- Lupin: lupin
- Molluscs: mollusc, molluscs, mussel, mussels, oyster, oysters, squid
