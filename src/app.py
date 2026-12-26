"""Dashboard and chat for the reviews of each app in products.py. Run classify.py first.

Usage: streamlit run src/app.py
"""
import json
import os
import re
from datetime import date
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

from ask import MAX_QUESTION, Reply, ask
from load import SCHEMA, connect
from products import PRODUCTS, Product
from summarise import find_saved, summarise

QUALITY = Path(__file__).parent.parent / "reports" / "theme_quality.json"  # from evaluate.py

LOW, HIGH = "1–2 stars", "4–5 stars"
COLOURS = alt.Scale(domain=[LOW, HIGH], range=["#D1600A", "#2F7FC1"])


@st.cache_data(ttl=600, show_spinner="Loading reviews")
def load_reviews(product: str) -> pd.DataFrame:
    with connect() as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        rows = conn.execute(
            """SELECT f.feedback_id, f.created_on, f.rating::float, f.body, f.is_low_detail,
                      array_remove(array_agg(t.name), NULL)
               FROM feedback f JOIN products p USING (product_id)
               LEFT JOIN feedback_themes USING (feedback_id) LEFT JOIN themes t USING (theme_id)
               WHERE p.name = %s AND f.body IS NOT NULL GROUP BY f.feedback_id""",
            (product,)).fetchall()
    reviews = pd.DataFrame(rows, columns=["id", "date", "rating", "text", "is_short", "themes"])
    for theme in PRODUCTS[product].themes:
        reviews[theme] = [theme in themes for themes in reviews.themes]
    return reviews


def theme_shares(reviews: pd.DataFrame, themes: dict[str, str]) -> pd.DataFrame:
    """Return the share of low-rated and high-rated reviews that mention each theme."""
    groups = {LOW: reviews[reviews.rating <= 2], HIGH: reviews[reviews.rating >= 4]}
    return pd.DataFrame([{"theme": label, "rating": name, "share": group[theme].mean()}
                         for theme, label in themes.items() for name, group in groups.items()])


def headline(shares: pd.DataFrame, specific: dict[str, str]) -> str:
    """Name the app-specific theme that sets low-rated reviews apart the most."""
    wide = shares.pivot(index="theme", columns="rating", values="share")
    top = (wide[LOW] - wide[HIGH]).loc[list(specific.values())].idxmax()
    contrast = "but only" if wide[LOW][top] > wide[HIGH][top] else "and"
    return (f"{top} comes up in {wide[LOW][top]:.0%} of low-rated reviews, "
            f"{contrast} {wide[HIGH][top]:.0%} of high-rated ones")


def share_chart(shares: pd.DataFrame) -> alt.LayerChart:
    order = list(shares[shares.rating == LOW].sort_values("share", ascending=False).theme)
    y = alt.Y("theme:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False))
    line = alt.Chart(shares).mark_line(color="#9AA3AD", strokeWidth=2).encode(
        x="share:Q", y=y, detail="theme:N")
    dots = alt.Chart(shares).mark_circle(size=170, opacity=1).encode(
        x=alt.X("share:Q", title="Share of reviews that mention it", axis=alt.Axis(format="%")),
        y=y, color=alt.Color("rating:N", scale=COLOURS, legend=alt.Legend(orient="top", title=None)),
        tooltip=["theme", "rating", alt.Tooltip("share:Q", format=".1%")])
    return (line + dots).properties(height=36 * len(order) + 60)


def task_ratings(reviews: pd.DataFrame, product: Product, minimum: int = 20) -> pd.DataFrame:
    """Return the average rating of each everyday task, without and with a login mention.

    Leaves out tasks with fewer than `minimum` reviews on either side.
    """
    rows = []
    for theme in product.tasks:
        task = reviews[reviews[theme]]
        groups = {"No login mention": task[~task.login_access], "Login mentioned": task[task.login_access]}
        if min(map(len, groups.values())) >= minimum:
            rows += [{"task": product.themes[theme], "group": name, "rating": group.rating.mean(),
                      "reviews": len(group)} for name, group in groups.items()]
    return pd.DataFrame(rows, columns=["task", "group", "rating", "reviews"])


def task_chart(ratings: pd.DataFrame) -> alt.LayerChart:
    y = alt.Y("task:N", title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False, ticks=False, domain=False))
    line = alt.Chart(ratings).mark_line(color="#9AA3AD", strokeWidth=2).encode(
        x="rating:Q", y=y, detail="task:N")
    dots = alt.Chart(ratings).mark_circle(size=170, opacity=1).encode(
        x=alt.X("rating:Q", title="Average rating, 1 to 5 stars", scale=alt.Scale(domain=[1, 5]),
                axis=alt.Axis(values=[1, 2, 3, 4, 5])), y=y,
        color=alt.Color("group:N", legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=["Login mentioned", "No login mention"],
                                        range=["#D1600A", "#2F7FC1"])),
        tooltip=["task", "group", alt.Tooltip("rating:Q", format=".2f"), "reviews"])
    return (line + dots).properties(height=44 * ratings.task.nunique() + 80)


def monthly_shares(reviews: pd.DataFrame, theme: str, start: date, end: date) -> pd.DataFrame:
    """Return the theme's share per month with a 95% interval (Wilson).

    Months only partly inside the period are left out: a few days look like a jump.
    """
    months = pd.to_datetime(reviews.date).dt.to_period("M")
    monthly = (reviews.groupby(months.rename("month"))
               .agg(share=(theme, "mean"), reviews=("id", "size")).reset_index())
    whole = ((monthly.month.dt.start_time.dt.date >= start) & (monthly.month.dt.end_time.dt.date <= end))
    monthly = monthly[whole].reset_index(drop=True)
    p, n, z = monthly.share, monthly.reviews, 1.96
    centre, half = p + z**2 / (2 * n), z * (p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5
    monthly["low"], monthly["high"] = ((centre + s * half) / (1 + z**2 / n) for s in (-1, 1))
    monthly["month"] = monthly.month.dt.to_timestamp()
    return monthly


def trend_chart(monthly: pd.DataFrame) -> alt.LayerChart:
    x = alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y", labelOverlap=True))
    band = alt.Chart(monthly).mark_area(color="#2F7FC1", opacity=0.18).encode(x=x, y="low:Q", y2="high:Q")
    line = alt.Chart(monthly).mark_line(point=True, color="#2F7FC1").encode(
        x=x,
        y=alt.Y("share:Q", title="Share of the month’s reviews", axis=alt.Axis(format="%"),
                scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("month:T", format="%B %Y"), alt.Tooltip("share:Q", format=".1%"),
                 alt.Tooltip("low:Q", format=".1%", title="likely from"),
                 alt.Tooltip("high:Q", format=".1%", title="likely to"), "reviews"])
    return (band + line).properties(height=260)


def quality_note(product: str, theme: str) -> str | None:
    """Say how well the labels for this theme did on hand-labelled reviews."""
    if not QUALITY.exists():
        return None
    q = json.loads(QUALITY.read_text(encoding="utf-8")).get(product, {}).get(theme)
    if not q:
        return ("How reliable is this theme? Not tested: there are no hand-labelled reviews to check it "
                "against, so treat the figures as a first look.")
    few = " That is few examples, so treat both figures as rough." if q["examples"] < 20 else ""
    return (f"How reliable is this theme? On {q['tested_on']}, {q['precision']:.0%} of the reviews given "
            f"this theme really had it, and {q['recall']:.0%} of the {q['examples']} that had it were found.{few}")


def plain_markdown(text: str) -> str:
    """Escape the LLM's text so it can hold no links, images, HTML or formulas.

    Streamlit also turns bare addresses into links, so an invisible space breaks those up.
    """
    text = re.sub(r"([$<\[\]!`])", r"\\\1", text)
    return re.sub(r"(://|www\.|@)", "\u200b\\1\u200b", text, flags=re.IGNORECASE)


def find_reviews(reviews: pd.DataFrame, words: str) -> pd.DataFrame:
    """Return reviews containing every given word or part of a word, in any order."""
    text = reviews.text.str.lower()
    for word in words.lower().split():
        text = text[text.str.contains(word, regex=False)]
    return reviews.loc[text.index]


def to_csv(reviews: pd.DataFrame) -> bytes:
    """Return the reviews as CSV that opens safely in Excel (no text is run as a formula)."""
    table = reviews[["id", "date", "rating", "text"]].copy()
    risky = table.text.str.match(r"\s*[=+\-@]")
    table.loc[risky, "text"] = "'" + table.text[risky]
    return table.to_csv(index=False).encode("utf-8-sig")


def show_review(review, number: int | None = None) -> None:
    """Show a review as plain text, so nothing written in it is treated as formatting."""
    label = f"{number}. " if number else ""
    st.html(f"<p style='margin:0 0 .2rem;opacity:.75'>{label}{review.rating:.0f} of 5 stars, "
            f"{review.date:%d %B %Y}</p><p style='margin:0 0 1rem;max-width:75ch'>{escape(review.text)}</p>")


def show_summary(body: str, cited: list[str], reviews: pd.DataFrame) -> None:
    """Show the saved text with short review numbers in place of the long IDs."""
    numbers = {review_id: n for n, review_id in enumerate(cited, 1)}

    def shorten(match: re.Match) -> str:
        found = [numbers[i] for i in match[1].split(", ") if i in numbers]
        return f"(review {', '.join(map(str, sorted(found)))})"

    text = re.sub(r"\[((?:google_play-\w+(?:, )?)+)\]", shorten, body.split("\n", 1)[1])
    st.markdown(plain_markdown(text))
    with st.expander(f"Read the {len(cited)} cited reviews"):
        for review in reviews.set_index("id").loc[cited].itertuples():
            show_review(review, numbers[review.Index])


def summary_section(product: str, theme: str, start: date, end: date, reviews: pd.DataFrame) -> None:
    st.subheader("Summary")
    scope = (product, theme, start, end)
    with connect() as conn:
        saved = find_saved(conn, *scope)
    if not saved:
        has_key = bool(os.environ.get("NVIDIA_API_KEY"))
        st.write("No summary saved for this theme and period yet."
                 + ("" if has_key else " Set NVIDIA_API_KEY and restart the app to write one."))
        if not st.button("Write summary", type="primary", disabled=not has_key):
            return
        try:
            with st.spinner("Reading 10 varied reviews"), connect() as conn:
                summarise(conn, *scope)
        except (SystemExit, Exception) as error:  # summarise.py stops with SystemExit
            st.error(f"The summary could not be written. {error}")
            return
        st.rerun()  # show the saved summary in place of the button
    show_summary(*saved, reviews)


def theme_section(name: str, product: Product, reviews: pd.DataFrame, start: date, end: date) -> None:
    st.header("Look into a theme")
    theme = st.selectbox("Theme", product.themes, format_func=product.themes.get)
    chosen = reviews[reviews[theme]]
    if chosen.empty:
        st.info("No reviews mention this theme in this period.")
        return
    st.write(f"{len(chosen):,} reviews mention it. They average {chosen.rating.mean():.2f} of 5, "
             f"against {reviews[~reviews[theme]].rating.mean():.2f} for the rest.")
    if note := quality_note(name, theme):
        st.caption(note)
    monthly = monthly_shares(reviews, theme, start, end)
    if len(monthly) > 1:
        st.altair_chart(trend_chart(monthly), width="stretch")
        st.caption("The shaded band is the 95% range for each month. Movement inside it may be chance. "
                   "Months only partly in the period are left out.")
    else:
        st.info("Choose at least two full months to see a trend.")
    summary_section(name, theme, start, end, reviews)

    st.subheader("Reviews")
    words = st.text_input("Search these reviews", placeholder="e.g. update")
    stars = st.segmented_control("Rating", [LOW, "3 stars", HIGH], default=LOW)
    limits = {LOW: (1, 2), "3 stars": (3, 3), HIGH: (4, 5)}.get(stars, (1, 5))
    found = find_reviews(chosen[chosen.rating.between(*limits) & ~chosen.is_short], words)
    found = found.sort_values("date", ascending=False)
    latest = found.head(10)
    if found.empty:
        st.write("No reviews match. Try another rating or search.")
        return
    st.write(f"Latest {len(latest)} of {len(found):,} reviews. Reviews of five words or fewer are left out.")
    st.download_button("Download all as CSV", to_csv(found), f"{theme}_{start}_{end}.csv", "text/csv")
    for review in latest.itertuples():
        show_review(review)


def show_reply(reply: Reply, product: Product, reviews: pd.DataFrame) -> None:
    """Show an answer, the figures from the database, and the cited reviews."""
    cited = list(dict.fromkeys(id_ for _, ids in reply.findings for id_ in ids))
    numbers = {id_: n for n, id_ in enumerate(cited, 1)}
    lines = [plain_markdown(reply.answer), ""]
    lines += [f"- {plain_markdown(' '.join(text.split()))} "
              f"(review {', '.join(str(n) for n in sorted(numbers[i] for i in ids))})"
              for text, ids in reply.findings]
    st.markdown("\n".join(lines))
    if reply.figures:
        percent = st.column_config.NumberColumn(format="percent")
        st.dataframe(pd.DataFrame(reply.figures), hide_index=True, column_config={
            "Share of all": percent, "Share of 1–2 star reviews": percent,
            "Average rating": st.column_config.NumberColumn(format="%.2f")})
    if cited:
        with st.expander(f"Read the {len(cited)} cited reviews"):
            for review in reviews.set_index("id").loc[cited].itertuples():
                show_review(review, numbers[review.Index])
        plan = reply.plan
        rating = {"low": ", 1–2 stars", "middle": ", 3 stars", "high": ", 4–5 stars"}.get(plan.rating, "")
        looked = ", ".join(product.themes[theme] for theme in plan.themes) or "all themes"
        note = "" if reply.by_meaning else " Searched by words only, because the embedding model did not load."
        st.caption(f"Looked at {looked}{rating}, {plan.start:%d %B %Y} to {plan.end:%d %B %Y}. "
                   f"The table comes from the database and the text from the LLM, which read up to 12 reviews.{note}")


def chat_section(name: str, product: Product, start: date, end: date, everything: pd.DataFrame) -> None:
    """Chat about one app. Each app keeps its own conversation until the page is closed."""
    history: list[Reply] = st.session_state.setdefault("chats", {}).setdefault(name, [])
    has_key = bool(os.environ.get("NVIDIA_API_KEY"))
    if not has_key:
        st.info("The chat needs an LLM. Set NVIDIA_API_KEY and restart the app to use it.")
    for reply in history:
        st.chat_message("user").text(reply.question)
        with st.chat_message("assistant"):
            show_reply(reply, product, everything)

    slot = st.container()
    picked = None
    if not history:
        st.write(f"Ask what users say about {product.label}. For example:")
        for question in product.questions:
            if st.button(question, disabled=not has_key):
                picked = question
    question = st.chat_input(f"Ask about {product.label} reviews", disabled=not has_key,
                             max_chars=MAX_QUESTION, key=f"question {name}") or picked
    if history and st.button("Clear chat"):
        history.clear()
        st.rerun()
    if not question:
        return
    slot.chat_message("user").text(question)
    with slot.chat_message("assistant"):
        try:
            with st.spinner("Searching the reviews"), connect() as conn:
                reply = ask(conn, name, question, start, end, history)
        except Exception as error:
            st.error(f"No answer this time. {error}")
            return
    history.append(reply)
    st.rerun()  # show it in place of the example questions


def main() -> None:
    st.set_page_config(page_title="App review insights", layout="centered")
    title = st.container()
    choose_app, choose_period = st.columns(2)
    name = choose_app.selectbox("App", PRODUCTS, format_func=lambda key: PRODUCTS[key].label)
    product = PRODUCTS[name]
    try:
        everything = load_reviews(name)
    except psycopg.OperationalError:
        st.error("Can’t reach the database. Start it with “docker compose up -d”, then reload.")
        return
    if everything.empty or not everything[list(product.themes)].any(axis=None):
        load_reviews.clear(name)  # so that a reload sees new labels
        st.error(f"No labelled reviews of {product.label} yet. Run load.py, then classify.py, and reload.")
        return

    first, last = everything.date.min(), everything.date.max()
    default = (max(first, product.steady[0]), min(last, product.steady[1]))
    if default[0] > default[1]:  # none of the data is from the steady months
        default = (first, last)
    period = choose_period.date_input("Period", default, min_value=first, max_value=last, key=f"period {name}")
    if len(period) != 2:
        st.info("Choose an end date.")
        return
    start, end = period
    reviews = everything[everything.date.between(start, end)]
    if (reviews.rating <= 2).sum() < 30 or (reviews.rating >= 4).sum() < 30:
        st.warning("Too few reviews in this period to compare. Choose a longer one.")
        return
    if start < product.steady[0] or end > product.steady[1]:
        st.warning(product.steady_note)

    shares = theme_shares(reviews, product.themes)
    title.title(headline(shares, product.specific))
    title.write(f"{len(reviews):,} Google Play reviews of {product.label}, average rating "
                f"{reviews.rating.mean():.2f} of 5. Themes are assigned by a model, so shares are "
                "estimates.")
    overview, chat = st.tabs(["Overview", "Ask the reviews"])
    with overview:
        st.altair_chart(share_chart(shares), width="stretch")
        ratings = task_ratings(reviews, product)
        if not ratings.empty:
            st.header("Everyday tasks, with and without a login mention")
            st.write("Average rating of reviews about a task, split by whether they also mention logging in. "
                     "This shows the two go together, not that one causes the other.")
            st.altair_chart(task_chart(ratings), width="stretch")
        theme_section(name, product, reviews, start, end)
    with chat:
        chat_section(name, product, start, end, everything)


if __name__ == "__main__":
    main()
