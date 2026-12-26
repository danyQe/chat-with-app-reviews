from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from products import PRODUCTS

APP = str(Path(app.__file__))


def frame(days, themes, **extra):
    return pd.DataFrame({"id": [str(i) for i in range(len(days))], "date": days, "login_access": themes, **extra})


def test_partial_months_are_left_out():
    days = [date(2024, 1, 31)] + [date(2024, 2, d) for d in range(1, 11)] + [date(2024, 3, 1)]
    monthly = app.monthly_shares(frame(days, [True] * 6 + [False] * 6), "login_access",
                                 date(2024, 1, 30), date(2024, 3, 2))
    assert [str(m.date()) for m in monthly.month] == ["2024-02-01"]
    assert monthly.share[0] == 0.5
    assert monthly.low[0] == pytest.approx(0.237, abs=0.001) and monthly.high[0] == pytest.approx(0.763, abs=0.001)


def test_tasks_with_few_reviews_are_left_out():
    reviews = frame([date(2024, 1, 1)] * 60, [True] * 30 + [False] * 30, rating=[1.0] * 30 + [4.0] * 30,
                    pay_tax=[True] * 60, time_schedule=[False] * 60, time_off=[True] * 35 + [False] * 25)
    ratings = app.task_ratings(reviews, PRODUCTS["Workday"])
    assert set(ratings.task) == {"Pay and tax"} and sorted(ratings.rating) == [1, 4]


def test_llm_text_cannot_hold_links():
    text = app.plain_markdown("[a](https://x.example) <b> $x$ www.x.example me@x.example")
    assert "://" in text.replace("\u200b", "") and "//x" not in text and "www.x" not in text and "e@x" not in text
    assert "\\[" in text and "\\<" in text and "\\$" in text


def test_search_needs_every_word_and_ignores_case():
    reviews = pd.DataFrame({"text": ["Fingerprint login (broken", "Login works", "fingerprint"]})
    assert list(app.find_reviews(reviews, "login FINGER").index) == [0]
    assert list(app.find_reviews(reviews, "(").index) == [0]
    assert len(app.find_reviews(reviews, " ")) == 3


def test_csv_does_not_run_formulas():
    reviews = pd.DataFrame({"id": ["1"], "date": ["d"], "rating": [1], "text": ["=1+1"]})
    assert "'=1+1" in app.to_csv(reviews).decode("utf-8-sig")


def test_dashboard_opens_and_searches(labelled):
    app.st.cache_data.clear()
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.date_input[0].set_value((date(2024, 1, 1), date(2024, 3, 28))).run()
    assert not page.exception
    assert page.title[0].value.startswith("Login and access comes up in 100% of low-rated reviews")
    page.text_input[0].set_value("number 17").run()
    assert any("Latest 1 of 1 reviews" in m.value for m in page.markdown)
    page.text_input[0].set_value("nothing like this").run()
    assert not page.exception and any("No reviews match" in m.value for m in page.markdown)


def test_dashboard_explains_an_empty_database(database):
    app.st.cache_data.clear()
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception and "No labelled reviews of Workday yet" in page.error[0].value


def test_headline_does_not_claim_a_contrast_that_is_not_there():
    shares = pd.DataFrame({"theme": ["Pay", "Pay"], "rating": [app.LOW, app.HIGH], "share": [0.3, 0.4]})
    assert app.headline(shares, {"pay": "Pay"}) == "Pay comes up in 30% of low-rated reviews, and 40% of high-rated ones"


def test_other_app_without_reviews_is_explained(labelled):
    app.st.cache_data.clear()
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.selectbox[0].set_value("Okta Verify").run()
    assert not page.exception and "No labelled reviews of Okta Verify" in page.error[0].value


def test_chat_answers_and_keeps_the_conversation(labelled, monkeypatch):
    import ask
    import llm
    from test_ask import plan, reply
    from test_summarise import FakeLLM

    fake = FakeLLM(plan(), reply("They get [logged](http://x.example) out.", ("Daily", [2, 1])), plan(), "bad", "bad")
    monkeypatch.setenv("NVIDIA_API_KEY", "test")
    monkeypatch.setattr(llm, "make_client", lambda: fake)
    monkeypatch.setattr(ask, "embed_query", lambda text: [1.0] + [0.0] * 383)
    app.st.cache_data.clear()
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.chat_input[0].set_value("What about login?").run()
    assert not page.exception and [m.name for m in page.chat_message] == ["user", "assistant"]
    text = page.chat_message[1].markdown[0].value
    assert "- Daily (review 1, 2)" in text and "\\[logged" in text
    page.chat_input[0].set_value("And now?").run()  # the LLM fails: say so, and keep the first answer
    assert not page.exception and "No answer this time" in page.error[0].value
    assert "Daily" in page.chat_message[1].markdown[0].value


def test_chat_is_off_without_a_key(labelled, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    app.st.cache_data.clear()
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception and page.chat_input[0].disabled
