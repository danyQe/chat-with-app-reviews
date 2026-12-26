import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from products import GENERAL, PRODUCTS  # noqa: E402
from themes import PRODUCT_RULES, match_themes, normalise  # noqa: E402


def test_normalise_deletes_symbols_and_digits():
    assert normalise("It's  SLOW 😡, 10 days time-off!\nWhy?") == "its slow days timeoff why"


def test_normalise_is_stable():
    once = normalise("Can't log-in at 9:00")
    assert normalise(once) == once


@pytest.mark.parametrize("text, expected", [
    ("Keeps logging me out", {"login_access"}),
    ("Can’t punch out from my phone", {"time_schedule"}),
    ("Where is my W2?", {"pay_tax"}),
    ("Easy to book vacation days", {"time_off"}),
    ("I applied for a job and had to retype my resume", {"job_applications"}),
    ("Good for my job", set()),
    ("Takes a long time to load", set()),
])
def test_rules(text, expected):
    assert {theme for theme, hit in match_themes(text).items() if hit} == expected


@pytest.mark.parametrize("product, text, expected", [
    ("DoorDash - Dasher", "The GPS sends me to the wrong address", {"navigation"}),
    ("DoorDash - Dasher", "Only $2 for ten miles", {"pay_tips"}),
    ("DoorDash - Dasher", "Declining one order drops my acceptance rate", {"order_offers"}),
    ("DoorDash - Dasher", "Still waiting for my background check", {"dasher_account"}),
    ("Okta Verify", "The push never arrives", {"push_notifications"}),
    ("Okta Verify", "Got a new phone and lost everything", {"device_setup"}),
    ("Okta Verify", "It drains my battery", {"privacy_battery"}),
    ("Okta Verify", "Great", set()),
])
def test_rules_of_other_apps(product, text, expected):
    assert {t for t, hit in match_themes(text, PRODUCT_RULES[product]).items() if hit} == expected


@pytest.mark.parametrize("name", PRODUCTS)
def test_every_theme_shown_is_one_that_classify_stores(name):
    from classify import THEME_NAMES

    product = PRODUCTS[name]
    assert set(product.specific) <= set(PRODUCT_RULES[name]) and set(GENERAL) <= set(THEME_NAMES.values())
    assert set(product.tasks) <= set(product.specific)
