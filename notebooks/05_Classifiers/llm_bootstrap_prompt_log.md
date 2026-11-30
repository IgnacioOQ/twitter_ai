# LLM Bootstrap Prompt — Change Log
- status: active
- type: log
- id: llm_bootstrap_prompt_log
- last_checked: 2026-11-30
<!-- content -->

A record of every version of the prompt in `llm_bootstrap_prompt.md`: what changed, why, and
what the runs made with it showed. `categories.md` says what the labels mean and
`classification_strategy.md` says how the labels are used; this file says how the text the
model reads got to its current form, so that a labels file on Drive can be traced back to the
criteria that produced it, and so that a problem already fixed once is not re-introduced.

## How to add an entry

1. Edit the fence in `llm_bootstrap_prompt.md`, then run
   `python3 notebooks/05_Classifiers/sync_prompt.py`. It prints the **file fingerprint**
   (`sha256:` of the whole markdown file, stored in the notebooks as `PROMPT_DOC_SHA256` and
   written to every usage record as `prompt_doc_sha256`).
2. Add a row to the table below and an entry under *Versions*, newest first. Fill in the
   **sent fingerprint** (`prompt_sent_sha256` — the fence alone, which is what the model
   receives) from the next run's `llm_bootstrap_usage_<stamp>.json`; it changes only when the
   fence changes, so prose-only edits share it with the version before.
3. State the evidence: which run, which rows, which report section. "It read better" is not
   an entry. The low-confidence rows of `llm_bootstrap_labels_full_<stamp>.pkl`, the pass
   disagreement study, the co-occurrence block, and the `none` audit are the usual sources.
4. After the next run, come back and record what it showed under the same entry.

Fingerprints are the first 12 hex characters of the SHA-256, as the notebooks print them.

## Versions

| # | Date | Commit | File fingerprint | Sent fingerprint | Change |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 9 | 2026-11-30 | `a3bc974` | `b3c02a1d84ab` | `7b42fcd83303` | four new frameworks: `humanity_soul`, `accessibility`, `financialisation`, `labour`; framing rewritten; `originality`/`labour` and `hedonism`/`value` boundaries |
| 8 | 2026-11-02 | — | `e4e7586cad52` | `7a9e1e9d8857` | `value` counts casual praise/criticism, not seller promotion; criteria apply literally, no argument needed |
| 7 | 2026-11-02 | `c3473ed` | `cdb1c2c846ba` | `96d53ecfad1b` | `none` is exclusive; parser enforces it |
| 6 | 2026-10-19 | `1b83a71` | `c4956915e763` | `6245fd0a8962` | prose only (audit documented); fence unchanged |
| 5 | 2026-10-19 | `e7a6d7b` | `fccda9f2dbf2` | `6245fd0a8962` | prose only (stamped file names); fence unchanged |
| 4 | 2026-09-28 | `8ce0cc9` | `41593454982f` | `6245fd0a8962` | added the question labels `definition` and `value`; two-group framing |
| 3 | 2026-09-01 | `6101b1e` | `38c352174afb` | `7d478ff552cd` | multi-label: seven aesthetic frameworks + `none`, JSON array reply |
| 2 | 2026-08-05 | `2887e76` | `f18081896ac8` | — | prose only; fence unchanged |
| 1 | 2026-08-05 | `834f8e5` | `9394390d6274` | — | first version of the file: one category, `originality` + `none`, single-label reply |

Before version 1 (2026-08-01, commit `fde6909`) the criteria were a literal inside the
notebook, with a second copy in `categories.md`; the two drifted, which is why the file and
`sync_prompt.py` exist. The 2026-08-03 smoke runs belong to that period: 100 rows on
`gemini-2.5-flash-lite` came back 100% `PARSE_ERROR` twice, and the move to
`gemini-3.1-flash-lite` the same morning fixed it (0 errors on 100 and then 500 rows).

### 9 — four new frameworks (2026-11-30)

**Change.** The label set goes from ten to fourteen. Four frameworks are added, each with a
definition and examples: `humanity_soul` (soul, life or humanity as what makes art valuable;
a bare lack of emotion stays under `expressivism`), `accessibility` (art as open to everyone;
the "AI democratises art" claim and its rebuttals), `financialisation` (art as a tradeable
asset or a route to financial gain; artists' pay goes to `labour`, artistic judgement to
`value`) and `labour` (art-making as work that can be automated or appropriated; credit,
pay, consent, jobs). The opening is rewritten: the project is framed as a paper on AI and
public perception of the value and definition of art; the two-group framing sentence is
removed (replaced by "a tweet can fall under several categories at once"); the model is told
to look for implicit uses of the concepts and to judge each category independently on the
tweet's own evidence.

Two boundary sentences were added before any run, from a read-through of the fence rather than
from run evidence. `originality`: criticism of the output as copied or derivative stays there,
criticism of AI for using artists' work without credit, consent or pay goes to `labour`, and a
tweet doing both gets both. `hedonism`: simply liking or disliking a work is `value`; it counts
as `hedonism` only when pleasure or displeasure is given as the reason a work is good or bad
art, or as what art is for. The two quoted illustrations in that sentence are invented, not
corpus tweets.

Trailing spaces at the end of two framing lines were removed after the first run: Colab
strips trailing whitespace when it saves a notebook, so the prompt run `20261130_1716`
actually sent already lacked them and did not match `3c3b62129c9f` (file `600160159105`, commit
`a3bc974`). The fingerprints in the table are the stripped text, which is what that run sent.

**Notebooks.** `CATEGORIES` in `01` and `01b` gains the four labels (the response-schema enum
follows from it). The static prompt grew from 7,603 to 12,654 chars (~3,615 tokens at
`CHARS_PER_TOKEN`), so `01b`'s pre-flight ceilings were re-sized to the new upper bound:
`MAX_SESSION_TOKENS` 10.5M → 17.5M, `AUDIT_MAX_TOKENS` 3.2M → 4.1M. `01b` is set to
`SMOKE_TEST = True` for the first run of this version.

**Evidence.** The taxonomy was extended by the user; there is no run on this version yet.

**Results.** Owed: the first run's sent fingerprint check, `PARSE_ERROR` count (more labels per
reply against the 512-token cap), label distribution of the new categories, and co-occurrence
of `financialisation`/`labour`/`value` and `humanity_soul`/`expressivism`.

### 8 — `value` threshold and literal reading (2026-11-02)

**Change.** Two additions to the fence, nothing removed:

- After the two-group framing: *"The tweets are ordinary social-media posts, not essays.
  Apply each criterion as written: a tweet does not need to make an argument, or to use
  philosophical vocabulary, to meet it."*
- In `value`: casual praise or criticism of a specific work, performance or creator counts,
  with no argument attached; a seller promoting its own product, token or collection is
  advertising and does not count on its own. One example added: *"this is what ai voice
  generation is meant to be"*.

**Evidence: the `none` audit of run `20261019_1550`.** Section 6 of `01` sent the 500
most-engaged `none`-only rows to `gemini-4-argon` (thinking `low`) with the same prompt
(version 6). Argon kept `none` on 486 (97.2%), relabelled 13 (2.6%), 1 parse error. Labels it
assigned: `value` 11, `cognitivism` 4, `hedonism` 2, `definition` 1, `originality` 1, at
audit confidences of 0.45–0.75. Median engagement was the same for relabelled rows (58) and
rows kept as `none` (62), so engagement does not predict the miss.

What the 13 rows have in common is **pass 1's reason for `none`**, not the tweets. Eleven of
the thirteen pass-1 rationales invoke a bar the fence never sets — *"does not engage in
philosophical discourse / arguments regarding the definition or value of art"* — while the
`value` criterion already says that *"the language of liking or disliking a work"* counts.
Argon applied the criterion as written: *"this is what ai voice generation is meant to be"*
(127,733 likes), *"amazing AI artists"*, *"cuz its cute"*, *"Sapiens is what ChatGPT would
produce if…"*. So the two models disagree about **where the threshold sits**, not about how
hard the tweets are to read, and that is a prompt problem. The opening framing ("two central
questions", "conceptual frameworks") is the likely source of the philosophical bar, hence the
general sentence rather than a `value`-only fix.

Not every relabel is an improvement, which is why the amendment also says what does *not*
count: the crypto and NFT promotions (*"The quality produced by @PixiaAi"*, *"Another sick
free claim for our holders!"*) are advertising, and the "Book Corner" reference-work plug is
marketing copy. `cognitivism` on *"watch movies … to know more about your terrorist nation"*
is a stretch (political, not about art) and is left alone for now.

**Decision recorded: no thinking budget for the labelling model.** The audit cannot show
that thinking helps — Argon differs from `gemini-3.1-flash-lite` in size as well as in
thinking, and the misses above are threshold misses that reasoning does not fix. Thinking
tokens are billed as output ($1.50/M on 3.1 Flash-Lite) and count against
`MAX_OUTPUT_TOKENS = 512`, so a budget also means raising the cap or paying for truncated
`PARSE_ERROR` rows. Where thinking might help is the 102 pass-disagreement rows and the
`none`-beside-a-label hedge (version 7), which are consistency problems; that is a smoke-run
A/B to do once human labels exist. The ~130 rows to label first: the 13 Argon relabels, the
18 `none`+label rows, the 102 disagreements.

**Pricing checked 2026-11-02** against https://ai.google.dev/gemini-api/docs/pricing:
3.1 Flash-Lite $0.25 / $1.50 per M in/out (batch half); 4 Argon $2.00 / $10.00, **doubling on
2026-12-01**; 3.8 Flash $0.75 / $3.75, doubling 2027-01-01. Argon bills thinking tokens as
output and the notebooks' usage code counts visible output only, so the recorded audit cost
($2.23) is a floor.

**Run with this version: `20261102_1354`** (`01`, `gemini-3.1-flash-lite`, same 2,000 tweets,
two passes at 0.0 / 0.5, audit on; fingerprints `e4e7586cad52` / `7a9e1e9d8857` confirmed in
the usage record). 0 parse errors; 0 rows with `none` beside another label. `none`-only
1,514 (v7: 1,564); `value` 382 (v7: 288); passes agreed on 1,916 rows (v7: 1,901). Against
v7, `value` was gained on 104 rows and lost on 10 — far outside the run-to-run noise
measured between v6 and v7 (see version 7), so this is the amendment's effect. Other labels
moved within that noise (`definition` +11/−28, `hedonism` +6/−22, `achievement` +15/−24).
Audit: 11 of 500 `none`-only rows relabelled by Argon, $2.41 visible tokens.

Of the 13 tweets Argon relabelled on 10-19, v8 now gives `value` to *"this is what ai voice
generation is meant to be"*, *"cuz its cute"*, the ChatGPT-stories tweet and the "Book Corner"
plug; the NFT *"sick free claim"* promo correctly stays `none`; *"The quality produced by
@PixiaAi"* was already `value` in v7 and stays so.

**It overshot.** A random sample of 25 of the 104 rows that gained `value` (seed 1) shows
roughly 10–12 that praise or criticise an **AI tool's usefulness or capability**, not an
artwork: *"chat gpt is too good"*, *"amazing AI will change the whole world's vision"*,
*"Peter Answers >>> Chat GPT"*, *"CHAT GPT can't take your job if you Skill up!"*, *"Google
LaMDA demo … amusing … very locked-down"*. The rationales say *"an artistic or functional
judgment"* — the model read "a specific work" as covering a product. If the sample rate holds,
about 45 of the 104 are false positives. The intended gains are of the kind *"she deserved so
much better … only let her sing twice"*, *"these AI voice memes are WILD"*, *"Out of this
world"* on an AI-art post. Next step: say what the judgment must be *about* (an artwork or
creative output, or its creator), and that a tool's usefulness, capability or impact is not
artistic value.

Not recorded by `01`: labelling-pass tokens and the dropped-`none` count (`01` prints both
but writes neither to its usage record; `01b` writes both).

### 7 — `none` is exclusive (2026-11-02, `c3473ed`)

**Change.** Added to the `none` criterion: *"`none` is never combined with another category.
If you select any other category, do not also output `none`, even when you are unsure;
express the doubt through that category's confidence instead."* In the same commit the
parsers of `01` and `01b` (`enforce_none_exclusive`) drop `none` from any reply that also
carries another label, before `pred_*`, `passes_agree` or the audit see it, and count how
often they did; `01b` prints the count in its run report and both notebooks write it to the
usage record (`none_dropped`).

**Evidence: run `20261019_1550` (version 6).** 18 of 2,000 rows carried `none` beside another
label (13 with `value`, 5 with `definition`), although the fence already said *"Only output
`none` if NO other category applies."* The pattern in the rationales is a substantive label
followed by a hedging `none` (*"While the tweet critiques music, it focuses on…"*). Those rows
would have trained `02` on contradictory targets. The prompt line alone could not be relied
on, hence the parser rule; the dropped count is what tells whether the line helped.

**Run with this version: `20261102_1154`** (`01`, `gemini-3.1-flash-lite`, the same 2,000
tweets as `20261019_1550`, two passes at 0.0 / 0.5, audit on; fingerprints `cdb1c2c846ba` /
`96d53ecfad1b` confirmed in the usage record). 0 parse errors; 0 rows with `none` beside
another label (guaranteed by the parser). `none`-only 1,564 (v6: 1,621); `value` 288,
`achievement` 123, `definition` 126, `originality` 68, `hedonism` 70, `cognitivism` 57,
`expressivism` 20, `intentionalism` 20, `anti_intentionalism` 2. Passes agreed on 1,901 rows.
Audit: 9 of 500 `none`-only rows relabelled by Argon, $2.27 visible tokens. The dropped-`none`
count was printed in the notebook but is not in any file.

**Run-to-run noise.** v6 and v7 differ only by the `none` sentence, yet **164 of 2,000 rows
(8.2%) changed label set** between the two runs, although pass 1 runs at temperature 0.
Per label (gained / lost): `none` 3 / 78, `value` 42 / 23, `definition` 34 / 8,
`achievement` 22 / 10, `cognitivism` 16 / 5, `hedonism` 15 / 6. Part of the `none` loss is
the rule itself (18 rows had `none` beside a label in v6), but most of this movement is
nondeterminism of the API at temperature 0, plus whatever the sentence did. Treat a per-label
change of a few dozen rows between two runs as noise unless it is one-directional and large;
a repeat run with an unchanged prompt would measure the noise directly.

### 6 and 5 — prose only (2026-10-19)

The fence did not change (`prompt_sent_sha256` stays `6245fd0a8962`); the prose around it was
updated for the stamped file names (`llm_bootstrap_labels_<stamp>.csv`) and to document the
pass-disagreement study and the second opinion on `none`.

**Run `20261019_1550`** (`01`, `gemini-3.1-flash-lite`, 2,000 tweets, two passes at
temperatures 0.0 and 0.5, 0 parse errors): 1,621 rows (81%) `none`-only; `value` 269,
`achievement` 111, `definition` 100, `originality` 64, `hedonism` 61, `cognitivism` 46,
`expressivism` 21, `intentionalism` 16, `anti_intentionalism` 1. Labels per labelled row: one
110, two 234, three 29, four 6. Passes agreed on 1,898 rows (94.9%). Audit as under version 8.
Measured usage ~6.48M tokens over 4,000 calls (~1,620 per call), ~$2.00 at the standard rate;
audit 502 calls, 0.96M visible tokens, $2.23.

### 4 — question labels (2026-09-28, `8ce0cc9`)

**Change.** Added `definition` and `value` as a second group of labels — a tweet that
*raises* "What is art?" or "What makes art valuable?" — distinct from the seven frameworks
that *answer* them; added the two-group framing sentence and the rule that a tweet can carry
both. Fence grew from 4,674 to 6,731 characters.

**Why.** With frameworks only, a tweet that judged a work good or bad, or denied that
something was art, without appealing to a nameable framework had nowhere to go but `none`.

**Runs:** 2026-09-28, 500 rows then 2,000 rows (the unstamped `llm_bootstrap_labels.csv`),
0 parse errors in both.

### 3 — multi-label, seven frameworks (2026-09-01, `6101b1e`)

**Change.** Replaced the single-label `originality`/`none` task with a multi-label one over
`intentionalism`, `anti_intentionalism`, `cognitivism`, `expressivism`, `hedonism`,
`originality`, `achievement` and `none`; the reply became a JSON array of
`{category, confidence, rationale}` objects. Each framework got a one-paragraph definition
and, where available, one example tweet. The detailed decision test and negative examples of
version 1 were not carried over.

**Runs:** 2026-09-01, two runs of 500 rows, 29 parse errors each (5.8%) — the array reply was
then only prompt-instructed; the server-side response schema came later in the notebook.

### 1 — one category (2026-08-05, `834f8e5`)

**Change.** First version of the file, created so the notebook, `categories.md` and the
reviewers' copy on Drive could not disagree. One substantive category, `originality`, plus
`none`; a two-part decision test (newness vocabulary **and** evaluative work about art);
positive and negative examples; a confidence scale; single-label JSON object reply.

**Runs:** 2026-08-05, two runs of 500 rows on `gemini-3.1-flash-lite`, 0 parse errors.
