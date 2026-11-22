# Rerun: slot manager, Greek narrative, RCA coverage, rationale template

Real pipeline through `api._run_ask` (live data, Gemini; the Greek narrative is written by `gemini-3.5-flash`, English ones by `gemini-3.5-flash-lite`). Text and numbers are copied from the JSON responses.

## (a) Yogurt question with the home country stated in the first message

**User:** I run a yogurt business in Greece, which country should I produce in?

- skill `startup_scaleup`, asked a clarifying question: **False**, 112.5 s, narrative QA passed=True (attempt 2), narrative model `gemini-3.5-flash-lite`
- decision log (`slots`): home_country=GRC [extracted: from your message]; sector=C10-C12 [extracted: from “yogurt” in your question (confirmed)]
- RCA data: ok — RCA data: 21/23 countries (live, 1 attempt).

**Notes shown before the analysis**

> For yogurt the relevant sector is C — Manufacturing (food manufacturing (dairy), C10-C12). Running the analysis for sector C with home base Greece — say 'change' if you meant something else.

**Rationale sentence**

> Greece ranks first for yogurt because of the origin premium (branding + labelling protection), its RCA of 2.65 and the home-base credit; margin over #2 Denmark: 2.

_'RCA of n/a' present: False_

## (b) Yogurt question after a Greece-based session, home not restated

**User:** I have a yogurt company, which country should I produce in?

- skill `startup_scaleup`, asked a clarifying question: **False**, 27.0 s, narrative QA passed=True (attempt 1), narrative model `gemini-3.5-flash-lite`
- decision log (`slots`): home_country=GRC [session: kept from earlier in the conversation]; sector=C10-C12 [extracted: from “yogurt” in your question (confirmed)]
- RCA data: ok — RCA data: 21/23 countries (live, 1 attempt).

**Notes shown before the analysis**

> Keeping your home base Greece from earlier in our conversation — say 'change' if that's wrong.
> 
> For yogurt the relevant sector is C — Manufacturing (food manufacturing (dairy), C10-C12). Running the analysis for sector C with home base Greece — say 'change' if you meant something else.

**Rationale sentence**

> Greece ranks first for yogurt because of the origin premium (branding + labelling protection), its RCA of 2.65 and the home-base credit; margin over #2 Denmark: 2.

_'RCA of n/a' present: False_

## (c) Feta question

**User:** I have a feta company in Greece, which country should I produce in?

- skill `startup_scaleup`, asked a clarifying question: **False**, 44.6 s, narrative QA passed=True (attempt 1), narrative model `gemini-3.5-flash-lite`
- decision log (`slots`): home_country=GRC [extracted: from your message]; sector=C10-C12 [extracted: from “feta” in your question (confirmed)]
- RCA data: ok — RCA data: 20/23 countries (live, 1 attempt).

**Notes shown before the analysis**

> For feta the relevant sector is C — Manufacturing (food manufacturing (dairy), C10-C12). Running the analysis for sector C with home base Greece — say 'change' if you meant something else.

**Rationale sentence**

> Greece ranks first for feta because of the origin premium (branding + labelling protection), its RCA of 2.14 and the home-base credit; margin over #2 Denmark: 4.

_'RCA of n/a' present: False_

## (d) Greek-language analysis

**User:** Έχω μια εταιρεία γιαουρτιού στην Ελλάδα, σε ποια χώρα να παράγω;

- skill `startup_scaleup`, asked a clarifying question: **False**, 58.1 s, narrative QA passed=True (attempt 1), narrative model `gemini-3.5-flash`
- decision log (`slots`): home_country=GRC [extracted: from your message]; sector=C10-C12 [extracted: from “γιαουρτι” in your question (confirmed)]
- RCA data: ok — RCA data: 21/23 countries (live, 1 attempt).

**Notes shown before the analysis**

> Για «γιαουρτι» ο σχετικός τομέας είναι C — Manufacturing (food manufacturing (dairy), C10-C12). Τρέχω την ανάλυση για τον τομέα C με έδρα Ελλάδα — γράψε «αλλαγή» αν εννοούσες κάτι άλλο.

**Rationale sentence**

> Greece ranks first for yogurt because of the origin premium (branding + labelling protection), its RCA of 2.65 and the home-base credit; margin over #2 Denmark: 2.

_'RCA of n/a' present: False_

**Greek narrative (excerpt)**

> HOLD — δεν συνιστάται άμεση επέκταση ή μετεγκατάσταση παραγωγής στο εξωτερικό, αλλά παραμονή και ενίσχυση της παρουσίας στην Ελλάδα (GRC). Η χρονική συγκυρία υποδεικνύει στάση αναμονής (WAIT) πριν από τη δέσμευση νέων κεφαλαίων, καθώς η πιθανότητα μακροοικονομικής κρίσης διαμορφώνεται στο 17,7% και η αξία επέκτασης πραγματικών δικαιωμάτων προαίρεσης (real options) είναι 0,12.
> 
> Η στρατηγική επιλογή για παραμονή και ενίσχυση στην Ελλάδα συγκεντρώνει συνολική καθαρή βαθμολογία +4,57 SD, επικρατώντας καθαρά έναντι όλων των ξένων αγορών. Η υπεροχή αυτή στηρίζεται στην ελκυστικότητα βάσης (+3,72 SD), στο πλεονέκτημα έδρας (+0,40 SD), στο μηδενικό κόστος εισόδου και, κυρίως, στο premium προέλευσης (+0,45 SD). Το ελληνικό γιαούρτι προστατεύεται νομικά και εμπορικά, καθώς η ονομασία «Greek yogurt» αποτελεί ισχυρό εμπορικό σήμα και δικαστικές αποφάσεις έχουν περιορίσει τη χρήση του όρου σε προϊόντα που παράγονται εκτός Ελλάδας. Αντίθετα, η παραγωγή σε οποιαδήποτε άλλη χώρα συνεπάγεται απώλεια της προστασίας αυτής και ποινή προέλευσης -0,20 SD.
> 
> Συγκρίνοντας την Ελλάδα με την αμέσως καλύτερη εναλλακτική επιλογή στο εξωτερικό, τη Δανία (DNK), η Δανία εμφανίζει ορισμένους ευνοϊκότερους επιμέρους δείκτες, όπως υψηλότερη κατανομή (17% έναντι 7%), θετική ανάπτυξη (+0,3% έναντι -3,0%) και χαμηλότερη πιθανότητα κρίσης (10% έναντι 37%). Ωστόσο, η καθαρή βαθμολογία της Δανίας περιορίζεται στο +2,16 SD, εξαιτίας του συνολικού κόστους εισόδου 0,90 SD (που αναλύεται σε 0,25 SD για εγκατάσταση, 0,15 SD για ρυθμιστικά θέματα, 0,35 SD για δίκτυο διανομής και 0,15 SD για το χτίσιμο του brand) και της αφαίρεσης -0,20 SD λόγω προέλευσης. Έτσι, η Ελλάδα διατηρεί καθαρό προβάδισμα 2,41 SD. Η δεύτερη εναλλακτική στο εξωτερικό, η Λετονία (LVA), συγκεντρώνει καθαρή βαθμολογία +1,84 SD (με κατανομή 11%, 

Glossary violations in the narrative: none; observed garbled phrases present: none

## Honest limits

- Case (c): the feta run found a numeric RCA (20/23 countries), so the live output cites it legitimately; the 'RCA n/a' branch of the template is covered by the unit test `test_origin.py::test_rationale_never_cites_an_rca_that_is_n_a`, not by this run.
- The coverage flip (21/23 vs 0/23) **was reproduced and explained** (see `docs/conversation_layer_contracts.md`): with the old code, the same sector C10-C12 gave 21/23 when the question named yogurt and 0/23 when it said "food" (a band without a product class was "undefined"). With the new code the "food" wording gives 20/23, and a company question that names no product but gets "feta" as the sector answer uses class C1051 (21/23) — both checked end to end. The earlier claim that silent Eurostat errors caused it was a guess: 6/6 live calls succeeded, so the retry/cache/sanity-check code is hardening, verified only by unit tests that simulate failures.
- The Greek text is much more natural but still a model's Greek: expect occasional stiff phrasing (e.g. «πρωτεύουσα επιλογή»); the glossary catches only the listed phrases.
