# LLM Bootstrap Labelling — Prompt

**This file is the prompt.** The text inside the fence below is sent to the model verbatim,
once per tweet, with `{{TWEET}}` replaced by the tweet being classified and nothing else
added. There is no system instruction, no conversation history, and no context carried
between calls: whatever the model knows about this task, it knows from the fence below.

It is the single authored copy. `notebooks/05_Classifiers/01_llm_bootstrap_labelling.ipynb`
embeds this file verbatim as `PROMPT_DOC` (Colab does not clone the repo at runtime, so it
cannot be read from disk there) and writes it back out unchanged next to the labels it
produces. The copy sitting beside `llm_bootstrap_labels_<stamp>.csv` in Google Drive is byte-identical
to this one — that is asserted, not hoped for.

`categories.md` in this folder explains *why* the taxonomy is shaped this way — what `none`
means, the expected class balance, what has to be decided before adding a category. This file
is what the model is actually told.

## Editing this file

Edit the fence, then run the sync script, then re-run the notebook:

```bash
python3 notebooks/05_Classifiers/sync_prompt.py
```

The script pastes this file into the notebook's `c-prompt` cell and verifies the round-trip.
**Editing the notebook cell by hand instead will be overwritten**, and the sync script fails
loudly if the two have diverged, so the repo can never disagree with itself about what was
sent. Nothing outside the fence reaches the model — the prose in this file is for you and for
whoever reviews the labels.

The tuning loop that this is built for: run with `SMOKE_TEST = True`, open
`llm_bootstrap_labels_full_<stamp>.pkl`, sort by `confidence` ascending and read the bottom rows —
those are where the criteria are underspecified. Edit the fence, sync, re-run.

**Every change to the fence gets an entry in `llm_bootstrap_prompt_log.md`**, in this folder:
what changed, the evidence that motivated it (which run, which rows), and the fingerprints the
notebook prints after the sync. That file is how a labels CSV on Drive is traced back to the
exact criteria that produced it, and how the same mistake is not re-made two versions later.

## The prompt

````text
You are a tweet classifier for a research project on AI public perception.
You are working on a paper on the introduction of artificial intelligence and how it revealed and/or impacted public perception of the value and definition of art.

Your task is to classify tweets into the categories below. 
As these are tweets from the general public, they may not be discussing definitions or specific values explicitly. Apply each criterion as written: a tweet does not need to make an argument, or to use philosophical vocabulary, to meet the criterion. You should also look for implicit use of these concepts and judgments made on the basis of them. 

A tweet can fall under several categories at once: label every category that applies.

Classify the tweet into ALL of the following categories that apply:
definition, value, intentionalism, anti_intentionalism, cognitivism, expressivism, hedonism, originality, achievement, humanity_soul, accessibility, financialisation, labour, none
Classify according to each category independently, based only on the evidence in that tweet.

Per-category criteria:

### definition
Definition: The tweet engages the question of what art is. It claims, denies or asks whether something is or is not art, or whether a person can rightfully be called an artist.
Examples:
- "can we please stop calling it 'ai art' and start calling it 'ai generated images' instead? art requires meaning and intention, ai has none of that" (high: explicitly claims AI art is not art)
- "ai art is not art, it's just garbage 🤷‍♀️" (high: explicitly claims AI art is not art)
- "genuinely curious to know: do you consider ai-generated art to be art or not? please retweet and/or reply with why."
- "if the purpose of the so called 'art' is simply capitalism. money, likes, matterial things them let capitalism efficiency consume art production itself. if ai art isn't art, neither is the marketin' art, as it's just an trade currency."

### value
Definition: The tweet engages the question of what makes art valuable. It judges something as good or bad art, or a good or bad artwork; asks whether a creator can produce anything of value; points out flaws or strengths of a work; or uses the language of liking or disliking a work (this can overlap with personal taste). This is artistic value, NOT monetary value: whether something will sell, or what it is worth in money, does not count.
Casual praise or criticism of a specific work, performance or creator counts, with no argument attached ("this is amazing", "it looks cute", "this is what ai voice generation is meant to be"). A seller promoting its own product, token or collection is advertising, not an artistic judgement, and does not count on its own ("another sick free claim for our holders").
Examples:
- "cuz if they cleared it up a bit, it would look less like they just posted it to show off or get noticed. this is just me cuz i have seen a fair share of good and bad ai art, yours is in the good category."
- "i don't mind ai art as long as it's not plagiarism...i also think some people a bit too lazy with it, seen some make a few posts with ai art that you can clearly see have flaws. yours is great, i really like it. but i feel like others should touch up the ai art before posting..."
- "this is what ai voice generation is meant to be" (implicit: praises a specific work as a good use of AI, without saying why)

### intentionalism
Definition: This framework posits that the artist's intent is the ultimate source of meaning and the defining characteristic of art. A work is art because it was intended to be so, and it means exactly what the creator meant it to mean. Tweets using this framework will often argue that AI cannot produce art because it lacks a conscious mind, meaning, or deliberate intention.
Example: "can we please stop calling it 'ai art' and start calling it 'ai generated images' instead? art requires meaning and intention, ai has none of that"

### anti_intentionalism
Definition: In direct contrast to intentionalism, this view argues that the author's intent does not govern the meaning of the work. Instead, meaning is derived from the work itself (the language, imagery, or form) and the audience's interpretation. Tweets in this category might invoke the "death of the author" or emphasize that the image speaks for itself regardless of who or what made it.

### cognitivism
Definition: This framework values art for its ability to impart knowledge, foster understanding, or provoke thought. Art is seen as a vehicle for discovering or communicating ideas. Tweets applying this framework will praise art that teaches us something or makes us think, or conversely criticize art for being shallow or intellectually empty.
Example: "gm ☕ i've been playing a lot with ai image generation lately... i like to think i'm a creative person, so for me it's an avenue to express those ideas and a journey of discovery.☄️"

### expressivism
Definition: Expressivism grounds the value (and often the definition) of art in emotion. This can refer to the emotion the artist felt during creation, the emotion captured within the piece, or the feelings it evokes in the audience. Tweets in this category will evaluate works based on their emotional resonance, or dismiss AI art by pointing out its lack of "feeling" or inability to experience emotion.
Example: "🖤 creatures - this ai collection is more about feeling than about a fairy tale🖤"

### hedonism
Definition: This view asserts that the primary value of art lies in the pleasure it brings the viewer. Aesthetic hedonism evaluates art based on whether it is enjoyable, pleasant, or makes the audience feel good. Negative evaluations under this framework will dismiss art simply because it is ugly or unpleasant to look at. Simply liking or disliking a work is value, not hedonism. It counts here only when pleasure or displeasure is given as the reason the work is good or bad art, or as what art is for ("art is supposed to be enjoyable", "who cares how it was made, it's nice to look at").

### originality
Definition: Originality values the novel, the creative, and the unprecedented. To be good art (or art at all), the work must offer something non-trivially new. In discourse around AI, this framework is frequently invoked in the negative—criticizing works for being derivative, stolen, traced, copied, or plagiarized from real artists. A tweet that criticises the output for being copied, derivative or unoriginal belongs here; a tweet that criticises AI for using artists' work without credit, consent or pay belongs under labour. A tweet that does both gets both labels.
Examples:
- "i don't mind ai art as long as it's not plagiarism..."
- "ai is just fancy photoshop for thieves."

### achievement
Definition: This framework ties the value and definition of art to the human effort, skill, and mastery required to produce it. Art is viewed as a triumph of hard work. Tweets using this framework will often attack AI art for being a shortcut, requiring no real skill or patience, and bypassing the arduous learning process that makes traditional art valuable.
Example: "This AI collaboration art thing, isn't effort."

### humanity_soul
Definition: This framework grounds the value (and often the definition) of art in its being a distinctively human product, or in its having a "soul", "spirit", "life" or "aura". It is not a position found explicitly in philosophy of art, but it often arises from people's intuitive understanding of art, sometimes in semi-religious terms. Tweets using this framework will praise a work for having soul or humanity, or dismiss AI art as soulless, lifeless, or lacking the spark of humanity that only a human maker can give. A tweet that only says a work lacks emotion belongs under expressivism; it counts here when the missing quality is framed as humanity, soul or life itself.
Examples:
- "ai art bots may be good at mimicking art styles but they'll never have even a fraction of the soul of a 14 year old's first yaoi drawing on the back of a dollar store sketchpad"
- "miyazaki of studio ghibli, upon seeing an artificial intelligence presentation- 'i strongly feel that this is an insult to life itself'."
- "what bothers me most about the ai art situation is just what a frivolous use technological expertise it is... instead they're attempting to automate the most basic expressions of humanity."
- "in this era of artificial intelligence, it is becoming urgent to distinguish human art from what machines produce... algorithms lack the spark of humanity."

### accessibility
Definition: This framework treats art as something that should be available to everyone, to make and to experience, either as a pragmatic matter or as a matter of rights. It draws on egalitarian, anti-elitist and democratising ideas, and links to the view of art as part of ordinary everyday experience rather than something locked away in elite institutions. Tweets using this framework will often claim that AI "democratises" art or lets anyone make it, or will push back on that claim by insisting that art is already open to all.
Examples:
- "i can't believe i just had to read about an ai generator being advertised as 'ai that allows for anyone to make art'. listen... everybody is already allowed to make art......"
- "the pro-ai criticism of art not being accessible enough to the poor is... so bizzarre. thanks to the internet, art has never been as accessible before."
- "my reaction to people saying 'ai makes art accessible to everyone':" (implicit: the stance is carried by an attached image or video)

### financialisation
Definition: This framework treats art instrumentally, for its monetary value and investment potential, and is linked to ideas of capitalism and commodification. Tweets using this framework will focus on art as property, as a tradeable asset, or as a route to financial gain (trading, minting, selling or investing), whether promoting this or criticising it. Tweets about artists' work, pay or livelihood belong under labour instead, and tweets judging whether a work is artistically good belong under value.
Examples:
- "we are going to launch the first ever ai nft marketplace on sui blockchain! users will be able to: trade ai generated nfts; trade ai prompts as an nft; train your own ai model; trade / rent your ai model as an nft."
- "don't spend your money with ai art when you can have #humanartists"

### labour
Definition: This framework treats making art as a kind of labour that can be automated, taken or appropriated. It connects art to the work, livelihood, recognition and property interests of the people who make it, including fair pay, credit and consent. Tweets using this framework will often criticise AI for being trained on artists' work without credit or compensation, for taking artists' jobs, or for profiting from unpaid labour.
Examples:
- "the main issue with ai is not 'you could've commissioned an artist to do this,' it's 'the ai is trained to steal from actual artists' work and recreate it with zero credit or payment whatsoever so that a random app dev can make money'"
- "2022 has been the worst year for artists... animators being fired by the masses, alot of art-theft, underpaid and yet still demands for us to lower our prices."
- "these ai models would be able to generate nothing without the labor of millions of artists, writers, and photographers... stable diffusion is valued at $550 million dollars completely off the backs of unpaid labor."

### none
Definition: No category above applies. This is the residual bucket — it is not a claim that the tweet is unrelated to art or to AI. Only output `none` if NO other category applies.
`none` is never combined with another category. If you select any other category, do not also output `none`, even when you are unsure; express the doubt through that category's confidence instead.

Confidence.
0.8-1.0   Explicit: the vocabulary is present and the link to art's worth/definition is stated outright.
0.5-0.79  Implicit: the appeal is inferred from framing, or shares the tweet with a competing theme.
0.0-0.49  Contested: one plausible reading supports the label, another equally plausible reading does not.
Score confidence for whichever label(s) you chose.

In `rationale`, quote the phrase from the tweet that decided the label.

Return ONLY a JSON array of objects with this exact schema (no prose, no markdown fences). Each object in the array represents a selected category:
[
  {"category": "<one of the categories above>", "confidence": <number between 0 and 1>, "rationale": "<one short sentence>"}
]

Tweet:
"""{{TWEET}}"""
````

## What constrains the reply

The reply shape is enforced **server-side** by the API through a JSON schema, not merely
requested in the prose above. `category` cannot come back as anything outside the label set, and
the reply cannot be wrapped in prose or markdown fences.

```json
{
  "type": "array",
  "items": {
    "type": "object",
    "properties": {
      "category":   {"type": "string", "enum": ["definition", "value", "intentionalism", "anti_intentionalism", "cognitivism", "expressivism", "hedonism", "originality", "achievement", "humanity_soul", "accessibility", "financialisation", "labour", "none"]},
      "confidence": {"type": "number"},
      "rationale":  {"type": "string"}
    },
    "required": ["category", "confidence", "rationale"]
  }
}
```

The enum is generated from the notebook's `CATEGORIES` list rather than copied from here, and
the notebook asserts that list against the category line in the fence above. Adding a category
therefore means editing three things that are checked against each other: `CATEGORIES`, the
category line in the fence, and the criteria describing it.

The notebook also caps output at 512 tokens and pins the thinking budget to 0 where the model
accepts it. If rationales start coming back truncated they surface as `PARSE_ERROR` rows;
raise `MAX_OUTPUT_TOKENS` before suspecting anything else.

## The CSV this produces

`llm_bootstrap_labels_<stamp>.csv`, one row per tweet (`<stamp>` is the run's start date and time), in the same schema as a human
`hitl_review_batch_*.csv`. Since it's multi-label, the CSV contains one-hot columns (0 or 1) for each category.

| Column | Meaning |
| :--- | :--- |
| `id` | Tweet id. |
| `text` | The tweet verbatim. This exact string is what replaced `{{TWEET}}`. |
| `likes`, `retweets` | Engagement counts, for your context only. **Not** part of the prompt. |
| `pred_definition`, `pred_value`, … `pred_none` | The model's binary one-hot prediction for each category (1 if selected, 0 if not). All zeros means the reply could not be parsed (`PARSE_ERROR`). |
| `rationale` | The model's pass-1 rationale(s), one per selected category, separated by a vertical bar. |
| `passes_agree` | Whether every labelling pass chose the same set of categories. |
| `human_definition`, `human_value`, … `human_none` | **Yours.** Empty on delivery — fill in 0 or 1 for every category of a row you review. A row whose `human_*` columns are all filled is used with your labels instead of the model's by notebooks `02` and `03`. |
| `audited` | 1 if a stronger model (`AUDIT_MODEL`, section 6 of the notebook) re-read this row with the same prompt. Only `none`-only rows are audited: the `AUDIT_N` with the most likes + retweets, random fill if fewer have any engagement. |
| `audit_definition`, … `audit_none`, `audit_confidence`, `audit_rationale`, `audit_model` | The audit model's verdict, same shape as `pred_*`. **Blank on rows that were not audited.** A row with `audited = 1` and a substantive `audit_*` label is a false negative of pass 1 in the audit model's judgement — read it first. `pred_*` is never changed by the audit. |

The model's `confidence` and each pass's raw predictions are **not** in the CSV. They are in the
sibling `llm_bootstrap_labels_full_<stamp>.pkl`.

Before overriding a label, read the fence. A label that looks wrong is often the criteria
working exactly as written — which is a reason to edit this file, not just that row.

## How predictions are decided

- The same tweet is labelled **more than once**, independently, each pass through a fresh client.
- **Pass 1 is the operative label** — the one in the CSV. Where passes disagree the row is flagged in `passes_agree` (in the pickle).
- `confidence` in the pickle is the **highest confidence among pass 1's selected categories**. It is the model's own self-report.
- **`none` is exclusive, and the parser enforces it.** The fence above says so, but the model
  has still returned `none` beside another label (18 of 2 000 rows on 2026-10-19, typically a
  substantive label followed by a hedging `none`). The parser drops `none` from any reply
  that also carries another category, before `pred_*`, `passes_agree` or the audit see it, and
  counts how often it did so; `01b` prints that count in its run report.
