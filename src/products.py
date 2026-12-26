"""Settings for each app: its themes, its months with steady review volume, and example questions.

To add an app, add a Product here and, if it needs its own themes, rules in themes.py.
"""
from dataclasses import dataclass
from datetime import date

# From the TF-IDF model, for every app. Left out: not_related_ux is not a topic, and
# external_issues is unreliable on Workday.
GENERAL = {"stability_and_reliability": "Crashes and errors", "usability": "Ease of use",
           "performance": "Speed", "user_interface": "Look and layout",
           "enhancement_requests": "Feature requests"}


@dataclass(frozen=True)
class Product:
    label: str
    steady: tuple[date, date]   # default period: review volume has no unexplained jumps
    steady_note: str            # shown when the chosen period goes outside it
    specific: dict[str, str]    # themes from keyword rules, which the headline picks from
    questions: tuple[str, ...]  # examples in the chat
    tasks: tuple[str, ...] = ()  # themes compared with and without a login mention

    @property
    def themes(self) -> dict[str, str]:
        return {**self.specific, **GENERAL}


PRODUCTS = {
    "Workday": Product(
        label="Workday",
        steady=(date(2023, 8, 1), date(2024, 11, 30)),
        steady_note="Review volume jumps outside August 2023 to November 2024, so changes over time "
                    "there may come from how reviews were collected.",
        # job_applications is left out: its rules find only a third of the cases.
        specific={"login_access": "Login and access", "pay_tax": "Pay and tax",
                  "time_schedule": "Time and schedule", "time_off": "Time off"},
        tasks=("pay_tax", "time_schedule", "time_off"),
        questions=("How do users react to the design and to login problems?",
                   "What goes wrong when people clock in?",
                   "What do people like about the app?")),
    "DoorDash - Dasher": Product(
        label="DoorDash Dasher",
        steady=(date(2023, 1, 1), date(2024, 9, 30)),
        steady_note="Review volume climbs steeply from October 2024, so changes after that may come "
                    "from how reviews were collected.",
        specific={"navigation": "Maps and navigation", "pay_tips": "Pay and tips",
                  "order_offers": "Order offers and ratings", "dash_schedule": "Getting a dash slot",
                  "dasher_support": "Support", "dasher_account": "Sign-up and account"},
        questions=("What goes wrong with navigation?",
                   "How do dashers feel about pay and declining orders?",
                   "What do people say about support?")),
    "Okta Verify": Product(
        label="Okta Verify",
        steady=(date(2023, 1, 1), date(2025, 3, 31)),
        steady_note="The data stops partway through April 2025.",
        specific={"push_notifications": "Push notifications", "verification_codes": "Codes",
                  "sign_in": "Signing in", "device_setup": "Setup and new phones",
                  "biometrics": "Fingerprint and face unlock", "forced_use": "Being made to use it",
                  "privacy_battery": "Privacy, battery and background use"},
        questions=("Why do push notifications fail?",
                   "What happens when people change phones?",
                   "How do users feel about having to install it?")),
}
