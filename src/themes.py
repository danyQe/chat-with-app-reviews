"""Text normalisation and keyword rules for the app-specific themes. No model code."""
import re


def normalise(text: str) -> str:
    """Match the training corpus: lowercase, letters and single spaces only.

    Other characters are deleted, not replaced by a space ("time-off" -> "timeoff"). This
    reproduces the corpus text exactly for all 341 reviews found in both datasets.
    """
    return " ".join(re.sub(r"[^a-z\s]", "", text.lower()).split())


# Written once from the labelling guide and the vocabulary of Workday reviews outside the
# 200-review test set. Don't tune them on the test labels: that would inflate the scores.
KEYWORDS = {
    "login_access": [
        r"(log|sign)(s|ged|ging|ed|ing)?[ -]?((me|us|you|back|my) )*(in|into|on|out|off)",
        r"log-?(in|on|out)s?", r"pass ?(word|code|key)s?", r"pins?", r"lock(ed|s|ing) (me )?out",
        r"biometrics?", r"finger ?prints?", r"face ?(id|recognition|unlock)",
        r"authenticat\w*", r"verification\w*", r"2fa|mfa|sso|otp", r"(two|2)[ -](factor|step)",
    ],
    "time_schedule": [
        r"(clock|punch)(s|es|ed|ing)?", r"time[ -]?(sheet|card|clock|entry|stamp|tracking)s?",
        r"(enter|entering|log|logging|track|tracking|submit|submitting) (\w+ )?time",
        r"hours", r"shifts?", r"schedul(e|es|ed|ing)", r"rosters?",
    ],
    "pay_tax": [
        r"pay[ -]?(slip|stub|check|cheque|roll|day)s?", r"(check|wage)[ -]?(stub|slip)s?", r"stubs?",
        r"w-?2s?", r"tax(es)?", r"salary|salaries", r"wages?", r"(get|got|getting|be|been) paid",
        r"(my|your|our|their) (pay|earnings)", r"direct deposit",
        r"pay (info|information|statement|period|rate)s?",
    ],
    "time_off": [
        r"time[ -]?off", r"days? off", r"vacations?", r"holidays?", r"pto", r"absences?",
        r"sick (time|leave|days?|pay|hours)", r"annual leave",
        r"(request|requesting|book|booking|parental|maternity) leave", r"leave (request|balance)s?",
    ],
    "job_applications": [
        r"(apply|applying|applied) (\w+ ){0,5}(jobs?|positions?|roles?)",
        r"job (application|search|posting|opening|listing|hunt)s?", r"resumes?", r"cv",
        r"cover letters?", r"(my|an|your) applications?", r"recruit(er|ers|ing|ment)", r"interviews?",
    ],
}

# Written from the vocabulary of each app's reviews. No hand-labelled reviews exist for these
# themes yet, so their accuracy is unknown, and the dashboard says so.
DASHER_KEYWORDS = {
    "navigation": [
        r"navigat\w*", r"gps", r"maps?", r"mapbox", r"directions?", r"routes?|routing", r"rerout\w*", r"waze",
        r"wrong (address|location|place|way)(es|s)?",
    ],
    "pay_tips": [
        r"tips?|tipp(ed|ing|ers?)", r"pay(s|ing|out|outs|ment|ments)?|paid", r"base pay", r"earn(s|ed|ing|ings)?",
        r"money", r"wages?", r"cash ?out", r"direct deposit", r"peak pay", r"red ?card", r"\$ ?\d+",
    ],
    "order_offers": [
        r"(accept|decline|reject)(s|ed|ing)? (\w+ ){0,4}(orders?|offers?|deliver(y|ies))",
        r"(order|offer)s? (\w+ ){0,2}(accepted|declined|rejected)", r"acceptance( rates?)?", r"completion rates?",
        r"offers?", r"(no|low|bad|enough|get|getting|got|more|fewer|less) orders", r"platinum|top dasher",
        r"contract violations?", r"(customer|dasher|my) ratings?",
    ],
    "dash_schedule": [
        r"schedul(e|es|ed|ing)", r"dash now", r"(time|dash) ?slots?", r"(zone|area)s? (\w+ ){0,2}busy",
        r"(not|isnt|never|too) busy", r"wait ?list(ed)?", r"(start|end|pause|extend)(ing|ed)? (\w+ )?dash(es)?",
    ],
    "dasher_support": [
        r"(customer|dasher|doordash|dd|tech|live|chat) (support|service|care)", r"support",
        r"(help|call) (center|centre|line)", r"representatives?|agents?",
    ],
    "dasher_account": [
        r"background checks?", r"deactivat\w*", r"(sign|signed|signing)[ -]?(up|in)", r"(log|logged|logging)[ -]?(in|out)",
        r"log-?in", r"password", r"verif(y|ying|ied|ication)", r"(my|an|the) account", r"applications?|applied",
        r"ssn|social security", r"activat(e|ed|ion)",
    ],
}
OKTA_KEYWORDS = {
    "push_notifications": [r"push(es)?", r"notif\w*", r"prompts?", r"its me"],
    "verification_codes": [r"codes?", r"totp|otp", r"(6|six) digits?", r"sms|text message"],
    "sign_in": [
        r"(log|sign)(s|ged|ging|ed|ing)?[ -]?((me|us|you|back|my) )*(in|into|on|out)", r"log-?(in|on)s?",
        r"pass ?words?", r"lock(ed|s|ing) (me |us )?out", r"(get|getting|cant|cannot|unable to|no) access",
        r"access (\w+ ){0,2}accounts?",
    ],
    "device_setup": [
        r"set ?up|setting up", r"qr", r"scan(s|ned|ning)?", r"(new|another|different|second|old|changed?|switch(ed)?|upgraded?) (my )?(phones?|devices?)",
        r"enrol\w*", r"(add|adding|added) (\w+ ){0,2}accounts?", r"activat\w*", r"reinstall\w*", r"register\w*",
    ],
    "biometrics": [r"biometrics?", r"bio metrics?", r"finger ?prints?", r"face ?(id|recognition|unlock)?", r"lock ?screen"],
    "forced_use": [
        r"forc(e|es|ed|ing)", r"mandatory", r"required?( by)?", r"requires?", r"(have|having|need) to (use|install|have|download)",
        r"(personal|own|private) (phone|device|cell)s?", r"made me (install|download|use)",
    ],
    "privacy_battery": [
        r"privacy", r"battery", r"background", r"permissions?", r"track(s|ing|ed)?", r"spy\w*|spying", r"data",
        r"always (on|running)", r"persistent",
    ],
}


def _compile(keywords: dict[str, list[str]]) -> dict[str, re.Pattern]:
    # (?<!\w) and (?!\w) rather than \b, so that a pattern may start with a symbol such as $.
    return {theme: re.compile(r"(?<!\w)(?:" + "|".join(f"(?:{p})" for p in patterns) + r")(?!\w)")
            for theme, patterns in keywords.items()}


RULES = _compile(KEYWORDS)  # Workday
PRODUCT_RULES = {"Workday": RULES, "DoorDash - Dasher": _compile(DASHER_KEYWORDS),
                 "Okta Verify": _compile(OKTA_KEYWORDS)}


def match_themes(text: str, rules: dict[str, re.Pattern] = RULES) -> dict[str, int]:
    """Return 1 or 0 per theme. Uses the original text, because digits matter (W2)."""
    text = " ".join(re.sub(r"['’]", "", text.lower()).split())
    return {theme: int(bool(rule.search(text))) for theme, rule in rules.items()}
