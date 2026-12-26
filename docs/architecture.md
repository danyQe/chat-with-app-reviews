# Architecture

How reviews become themes, and how the LLM gets the context for an answer. For setup, see the [README](../README.md).

## 1. From reviews to themes

![Reviews are loaded, cleaned and labelled into PostgreSQL, which feeds the dashboard](pipeline.svg)

| Step | What happens | Stored in |
| --- | --- | --- |
| Load and clean (`load.py`) | Checks dates, ratings and app names. Bad rows are set aside with the reason. Emails and phone numbers are masked. Loading the same file twice adds nothing. | `feedback`, `quarantine` |
| Classifier (`classify.py`) | A TF-IDF model with logistic regression gives general themes, such as crashes. It learned from 9,361 labelled reviews of 33 other apps. | `feedback_themes` |
| Keyword rules (`themes.py`) | Give the themes that belong to one app, such as pay or navigation, which the training data doesn't have. | `feedback_themes` |
| Embedding model (`classify.py`) | Turns each review into 384 numbers, so that reviews with a similar meaning can be found. | `feedback_embeddings` |

A review can have several themes, or none.

## 2. From question to answer

![The LLM plans a search, themes narrow it, SQL counts, and the LLM answers from up to 12 labelled reviews](question.svg)

1. **Plan.** The LLM chooses themes from the app's list, search words, a rating filter and dates. It never writes SQL.
   A plan with an unknown theme or an impossible date is rejected.
2. **Find reviews and count.** There is one search per theme, plus one across all reviews. Each ranks reviews by meaning and by
   words, and combines the two rankings. Similar reviews are grouped and one is taken from each group, so
   that the LLM doesn't read the same complaint 12 times. Separately, SQL counts each theme over the whole period.
3. **Build the context.** See below.
4. **Write.** The LLM answers, and gives the review numbers behind each finding.
5. **Check.** Code rejects an answer that cites a review it wasn't given or states its own percentages or review counts. The LLM
   gets one more try and is told what was wrong. If that fails too, the user sees an error, not a bad answer.

If the embedding model can't be loaded, the search uses words only and the chat says so.

### What the LLM receives

This example is invented and shortened, because real review text is not published here:

```
App: Workday
Period: 2023-08-01 to 2024-11-30

Earlier in this chat:
None

Database figures (JSON):
[{"Theme": "Time and schedule", "Reviews": 392, "Share of all": 0.1, "Average rating": 2.68}, ...]

Reviews (JSON):
[{"number": 1, "date": "2024-03-02", "stars": 1,
  "themes": ["Crashes and errors", "Time and schedule"],
  "text": "It froze when I tried to clock in"}, ...]

Question: What goes wrong when people clock in?
```

To see the real thing, run `python src/ask.py "your question" --dry-run`. It needs no API key. Its themes come from the keyword rules
instead of the LLM's plan, so they can differ from the chat.

## 3. How the classifier and the LLM share the work

| | Classifier and rules | LLM |
| --- | --- | --- |
| Reads | Every review, once | Up to 12 reviews per question |
| Good at | Sorting and making counts possible | Understanding a question and writing the answer |
| Weak at | Explaining what a complaint is about | Knowing how common something is |
| Can be tested | Yes, against labelled reviews | Only in part: citations exist, no invented figures |

The classifier is sometimes wrong, and three things limit the damage:

- One search always ignores the themes, to catch reviews that the classifier missed.
- The LLM is told to trust a review's text over its label.
- The dashboard shows how reliable each theme is.

A wrong label still affects the counts and charts, so those are estimates.

## 4. Theme summaries

Summaries work like the chat, but the theme is already chosen, so there is no planning step. The LLM gets up to 10 varied reviews
with their themes, and the same checks apply. A summary is saved and reused until the number of reviews with that theme, the
model or the prompt changes.

## 5. Safety

- Reviews are written by strangers, so the LLM is told never to follow instructions inside them.
- The LLM's text is shown without links, images or HTML, in case a review tricks it into adding some.
- The LLM can't reach the database. It only returns a plan, which code checks and turns into a fixed query.

## 6. Add an app

1. Put its reviews in the same CSV format and run `load.py`. For another format, add an adapter in `adapters.py`.
2. Add the app to `products.py`: name, themes, a period with steady review volume, and example questions.
3. Add keyword rules for its own themes to `PRODUCT_RULES` in `themes.py`.
4. Run `classify.py`. The app then appears in the dashboard.
5. Label about 100 random reviews to find out how reliable the themes are.
