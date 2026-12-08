# Sources and attribution

## Primary source: English Wikipedia (CC BY-SA 4.0)

Every nomination, credit and ceremony detail in this dataset was read from English Wikipedia articles. Wikipedia states on every article: "Text is available under the Creative Commons Attribution-ShareAlike 4.0 License; additional terms may apply." (https://creativecommons.org/licenses/by-sa/4.0/). This dataset is therefore released under CC BY-SA 4.0, and anything you build from it and share must carry the same license and credit.

Attribution: Wikipedia contributors. The exact revision of each article read on 2026-11-09 (UTC) is listed below and in raw_manifest.csv; open https://en.wikipedia.org/w/index.php?oldid=<revid> to see the page exactly as it was read.

### Category articles (one table each; the main source of nominations.csv)

- Grammy Award for Album of the Year, revision 1379160923 (2026-10-08T07:54:55Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Album_of_the_Year&oldid=1379160923
- Grammy Award for Best Alternative Music Album, revision 1383041368 (2026-10-31T17:52:04Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_Alternative_Music_Album&oldid=1383041368
- Grammy Award for Best Dance/Electronic Album, revision 1380561385 (2026-10-16T14:12:52Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_Dance/Electronic_Album&oldid=1380561385
- Grammy Award for Best New Artist, revision 1384341896 (2026-11-07T20:33:11Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_New_Artist&oldid=1384341896
- Grammy Award for Best Pop Vocal Album, revision 1373169683 (2026-09-04T11:19:04Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_Pop_Vocal_Album&oldid=1373169683
- Grammy Award for Best R&B Album, revision 1353993381 (2026-05-13T16:48:59Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_R&B_Album&oldid=1353993381
- Grammy Award for Best Rap Album, revision 1378272275 (2026-10-03T19:39:40Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_Rap_Album&oldid=1378272275
- Grammy Award for Best Rock Album, revision 1381470850 (2026-10-22T19:00:06Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Best_Rock_Album&oldid=1381470850
- Grammy Award for Record of the Year, revision 1379855564 (2026-10-12T07:49:50Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Record_of_the_Year&oldid=1379855564
- Grammy Award for Song of the Year, revision 1384600067 (2026-11-09T02:05:30Z): https://en.wikipedia.org/w/index.php?title=Grammy_Award_for_Song_of_the_Year&oldid=1384600067

### Ceremony articles (ceremony dates, venues, hosts, broadcasters, eligibility periods, cross-checks, and 4 nominations missing from the category tables)

- 1st Annual Grammy Awards to 69th Annual Grammy Awards, one article per ceremony (69 articles); titles, revision IDs and permanent links are in raw_manifest.csv and ceremonies.csv (wikipedia_revid).

## Secondary source: Wikidata (CC0)

Wikidata item IDs (entity_id, work_wikidata_id) come from the linked Wikipedia articles' page properties, and entity_kind and wikidata_classes come from each item's "instance of" (P31) statements, read from the Wikidata API (https://www.wikidata.org/w/api.php) on 2026-11-09. Wikidata data is available under CC0 1.0 (https://www.wikidata.org/wiki/Wikidata:Licensing).

## Changes made to the source

- Tables were converted to tidy CSV: one row per nomination, one row per credited person or act, one row per ceremony, category and category-ceremony.
- Footnote markers and surrounding quotation marks were removed; marker text such as (TIE), (withdrawn) and (later revoked) was moved into the result and is_tie columns.
- Credit lines were split into one row per name with a normalised role; link targets were resolved through redirects to a single Wikipedia article and its Wikidata ID.
- Ceremony dates and eligibility periods were converted to ISO dates.
- Four nominations absent from the category tables were added from the corresponding ceremony articles (see EXCLUSIONS.md for the list); source_article in nominations.csv names the article each row came from.
- Nothing was generated, imputed or estimated.

## Verification only (no content copied)

Counts and winners were compared, for checking only, with the Recording Academy's public ceremony and category pages on grammy.com. No text, list or data from grammy.com is included in this dataset.

## Trademark

GRAMMY and the gramophone statuette are trademarks of the Recording Academy. This dataset is not affiliated with, sponsored by or endorsed by the Recording Academy. The cover image is an original illustration and does not reproduce the statuette.

## How to cite

kaitoland (2026). Grammy Awards: Nominations, Winners & Credits [Dataset]. Kaggle. Built from English Wikipedia (CC BY-SA 4.0) and Wikidata (CC0), revisions read 2026-11-09.
