# Scope, exclusions and known source differences

## Categories covered
Ten categories: the four General Field awards (Album, Record and Song of the Year, Best New Artist) and six genre album awards (Best Rap, Pop Vocal, Rock, R&B, Alternative Music and Dance/Electronic Album). Other Grammy categories are not included. Best Country Album was left out on purpose: its Wikipedia article now covers a renamed and split category (Best Contemporary Country Album), and its lineage could not be represented as cleanly as the ten above.

## Not included
- No genre column. Genre labels for artists or works would have to come from a source whose license allows redistribution, and none was confirmed.
- No sales, chart, streaming or voting data.
- Group membership is not expanded: a win credited to The Beatles is not counted for John Lennon or Paul McCartney.
- Category names are the present-day names. Older names (for example Best Contemporary Album in 1968, Best Pop Album 1995-2000, Best Alternative Music Performance) are not given per ceremony, because the Wikipedia articles do not state them consistently.
- Eligibility dates are given only where the ceremony article states exact dates (20 of 69 ceremonies); other rows are empty rather than estimated.
- Production, engineering and songwriting credits exist only where the category article lists them: Album and Record of the Year from the mid-1960s on, Song of the Year songwriters for every year. The six genre album categories carry performer credits only.
- The 69th ceremony (February 7, 2027) has a row in ceremonies.csv but no nominations yet; its nominees are announced on November 16, 2026 and will be added in an update, with is_winner left empty and result set to pending until the ceremony.

## Rows added from ceremony articles
The category tables on Wikipedia were missing four nominations that the ceremony articles list and that the Recording Academy's site confirms. They were added from the ceremony articles:
- 1963 Record of the Year: "Ramblin' Rose", Nat King Cole (5th Annual Grammy Awards)
- 1966 Album of the Year: Whipped Cream & Other Delights, Herb Alpert & The Tijuana Brass (8th)
- 2022 Song of the Year: "Right on Time", Brandi Carlile (64th)
- 2023 Song of the Year: "The Heart Part 5", Kendrick Lamar (65th)

## Known differences left as published
- 1979 Album of the Year: grammy.com lists a sixth nominee (Sibelius: Symphonies (Complete)), which neither Wikipedia article lists; it was not added.
- 1996 Best Alternative Music Album: grammy.com lists four nominees and Wikipedia five (including The Presidents of the United States of America); the Wikipedia list is kept.
- 1990 Best New Artist: the award to Milli Vanilli was revoked and the category declared vacant; the row keeps is_winner True with result won_revoked so either reading can be used.
- 2022 Best Rap Album: Drake withdrew Certified Lover Boy; the row is kept with result withdrawn.

## Name linking
About 78% of credits carry a Wikidata entity_id. Names with no Wikipedia link, or whose link pointed to a record label, studio, school or given-name page instead of the credited person, are left without an ID (15 such links were removed). Unlinked names that exactly match one linked entity elsewhere were given that entity's ID (link_method shows which).
