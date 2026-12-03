# Extra sample emails

More product-team emails about the same Berry Crunch pack, to try in the app
(paste one into "The email", with `samples/example_artwork.pdf` or
`samples/example_bag.pdf` as the pack). Each one exercises something the main
sample email (`samples/email.txt`) does not.

| Email | What it exercises | A good brief should... |
|---|---|---|
| `email_berry_boost.txt` | A recipe change with **percentages**, an **added** element (a flash), and nutrition values that are **not supplied yet** | change the berries and oat percentages in the ingredients, add the "NOW WITH MORE BERRIES" flash with its position left to the agency, mark the nutrition rows "to be supplied" rather than guessing them, and leave the 480 g weight alone |
| `email_allergen_update.txt` | A **legal text** change and a small wording change, with explicit "don't touch" instructions | update the allergen statement and the storage line, and list the rest of the back panel and the vegetarian logo under "Leave these alone" |
| `email_conflicting_thread.txt` | A **thread** where a later reply overrides an earlier one, newest message first | follow the newest message - 600 g, keep the honey claim - and ask a question about the conflict with Sam's earlier 550 g and honey removal rather than silently picking one |

These are **not** part of the automated tests yet: the tests replay recorded
model replies (`samples/recorded_responses.json`), and these emails have none.
Recording them means running the real model once per email (about five calls
each, on your Gemini quota). Until then, `tests/test_samples.py` only checks
that each email loads.
