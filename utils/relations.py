"""Conservative, source-relative checks for short English clauses.

Only compare a changed slot when the rest of the relation agrees. A different
sentence, an extra qualifier, or a missing field is not proof of contradiction.
"""

import re


_WEEKDAYS = frozenset("monday tuesday wednesday thursday friday saturday sunday".split())
_NEGATIVE_METRICS = frozenset(
    "contamination pollution unemployment mortality errors defects emissions congestion latency delays".split()
)
_POSITIVE_METRICS = frozenset("accuracy reliability efficiency productivity throughput".split())
_DIRECTIONAL = frozenset(
    "acquired appointed beat bought defeated employed gave hired interviewed introduced "
    "invited lent loaned managed owns owned paid purchased replaced sent sold sued taught "
    "transferred visited promoted awarded supervises supervised leads led".split()
)
_ACTOR = _DIRECTIONAL | frozenset(
    "authored built chaired composed created designed directed founded hosted invented "
    "painted published received scored signed won wrote".split()
)
_INVERSE_PAIRS = (
    ("north", "south"), ("east", "west"), ("above", "below"),
    ("before", "after"), ("earlier", "later"), ("higher", "lower"), ("more", "less"),
    ("larger", "smaller"), ("older", "younger"), ("faster", "slower"),
)
_POLARITIES = _INVERSE_PAIRS + (
    ("inside", "outside"), ("won", "lost"),
    ("approved", "rejected"), ("accepted", "rejected"), ("allowed", "prohibited"),
    ("increased", "decreased"), ("closed", "reopened"), ("postponed", "proceeded"),
    ("applauded", "booed"), ("late", "punctual"), ("free", "paid"),
    ("enabled", "disabled"), ("included", "excluded"), ("supports", "opposes"),
)
_OPPOSITES = {frozenset(pair) for pair in _POLARITIES}
_REVERSE = dict(_INVERSE_PAIRS) | {b: a for a, b in _INVERSE_PAIRS}
_NEGATION = re.compile(r"\b(?:not|never|neither|no|without|cannot|unless|except|if|either)\b|n't\b")
_PASSIVE = re.compile(
    r"^(.+?) (was|were|is|are) (" + "|".join(sorted(_DIRECTIONAL)) + r") by (.+)$"
)
_ROLE = re.compile(
    r"^(.+?) (is|was) (capital|headquarters|birthplace|author|founder|owner|president|"
    r"mayor|director|winner|leader|chair|designer|inventor|ceo) of (.+)$"
)
_PREDICATE = re.compile(
    r"^(.+?) (?:is |was |lies |sits |costs |stands )?"
    r"(" + "|".join(sorted(_REVERSE)) + r") (?:of |than )?(.+)$"
)
_ADMISSION = re.compile(
    r"^(?:(?:visitors|guests|attendees|people) (?:pay|paid) (nothing|no fee|fee|charge) "
    r"(?:to get in|to enter|for entry|for admission)|(?:entry|admission) (?:is|was) (free|paid))$"
)

# Normalize phrases, retaining argument order, modality, qualifiers, and numbers.
_ALIASES = {
    "capital city": "capital", "situated": "located", "took place": "was held",
    "put off": "postponed", "delayed": "postponed", "went ahead as planned": "proceeded",
    "went ahead": "proceeded", "shut down": "closed", "clapped": "applauded",
    "cheered": "applauded", "behind schedule": "late", "on time": "punctual",
    "reached station": "arrived", "reached destination": "arrived",
    "rose": "increased", "grew": "increased", "fell": "decreased", "declined": "decreased",
    "purchased": "bought", "located in": "in",
}
_ALIAS_PATTERN = re.compile(r"\b(?:" + "|".join(sorted(_ALIASES, key=len, reverse=True)) + r")\b")
_CONTEXTUAL = (
    ("plant", "factory", {"closed", "opened", "reopened", "built", "operates"}),
    ("ballot", "vote", {"postponed", "proceeded", "scheduled", "held", "cancelled"}),
    ("crowd", "audience", {"booed", "applauded", "watched", "listened", "attended"}),
)


def _normalize(text: str) -> str:
    words = re.findall(r"\d+\.\d+|[\w'-]+|[%$€£]", text.replace("’", "'"))
    text = " ".join(w.lower() for w in words if w.lower() not in {"the", "an"} and w != "a")
    text = _ALIAS_PATTERN.sub(lambda m: _ALIASES[m[0]], text)
    for source, target, context in _CONTEXTUAL:
        if context.intersection(text.split()):
            text = re.sub(rf"\b{source}\b", target, text)
    admission = _ADMISSION.fullmatch(text)
    if admission:
        price = admission[1] or admission[2]
        return "admission free" if price in {"nothing", "no fee", "free"} else "admission paid"
    text = re.sub(r"\b(?:is|was) (postponed|proceeded)\b", r"\1", text)
    role = _ROLE.fullmatch(text)
    if role:
        return f"{role[3]} of {role[4]} {role[2]} {role[1]}"
    passive = _PASSIVE.fullmatch(text)
    if passive:
        verb = "owns" if passive[2] == "is" and passive[3] == "owned" else passive[3]
        return f"{passive[4]} {verb} {passive[1]}"
    return text


def _name(value: str, original: str) -> bool:
    names = {word.lower() for word in re.findall(r"[\w'-]+", original) if word[0].isupper()}
    return bool(value) and set(value.split()) <= names


def _reversed_action(a: list[str], b: list[str]) -> bool:
    """Match X [verb + optional shared words] Y, including multi-word names."""
    for i, verb in enumerate(a):
        if verb not in _DIRECTIONAL or not 1 <= i <= 4 or b.count(verb) != 1:
            continue
        j = b.index(verb)
        if not 1 <= j <= 4 or a[:i] == b[:j]:
            continue
        left, right = a[i:], b[j:]
        for k in range(1, min(len(left), len(right))):
            if left[:k] != right[:k]:
                break
            if left[k:k+j] == b[:j] and right[k:k+i] == a[:i] and left[k+j:] == right[k+i:]:
                return True
    return False


def _substitution(left: str, right: str, claim: str, reference: str) -> str | None:
    """Look for a changed name in a shared actor, location or unique role slot."""
    a, b = left.split(), right.split()
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-j - 1] == b[-j - 1]:
        j += 1
    x, y = a[i:len(a) - j], b[i:len(b) - j]
    if not x or not y or len(x) > 4 or len(y) > 4 or set(x) & set(y):
        return None
    if not (_name(" ".join(x), claim) and _name(" ".join(y), reference)):
        return None
    if i == 0 and j >= 2 and a[-j] in _ACTOR:
        return "different actor for the same action"
    if i >= 2 and a[i - 1] in {"in", "at", "near", "from", "to"} and not j:
        return "different location for the same event"
    if i >= 3 and a[i - 1] in {"is", "was"} and "of" in a[:i] and not j:
        return "different entity in the same role"
    if i >= 2 and a[i - 1] in _DIRECTIONAL:
        return "different object for the same action"
    return None


def compare_relations(claim: str, reference: str) -> tuple[str | None, bool]:
    """Return a targeted conflict cue or a paraphrase match, else abstain."""
    if any(len(t) > 480 or re.search(r"[.!?;]\s+\S", t) for t in (claim, reference)):
        return None, False
    left, right = _normalize(claim), _normalize(reference)
    if not left or not right or _NEGATION.search(left) or _NEGATION.search(right):
        return None, False
    if left == right:
        return None, len(left.split()) >= 2

    # A change in a measured quantity can support a qualitative summary.
    # Require an explicit direction tied to that same metric in one clause.
    trend = re.fullmatch(r"(\w+) (?:levels? |rates? )?(improved|worsened)", left)
    if trend and trend[1] in _POSITIVE_METRICS | _NEGATIVE_METRICS:
        directions = re.findall(rf"\b{trend[1]} (?:levels? |rates? )?(increased|decreased)\b", right)
        if len(directions) == 1 and not re.search(r"\b(?:might|may|could|would|should|possibly)\b", right):
            improved = (directions[0] == "decreased") == (trend[1] in _NEGATIVE_METRICS)
            if improved == (trend[2] == "improved"):
                return None, True
            return "opposite direction of change", False

    # Inverse comparisons preserve meaning only when both endpoints also swap.
    p, q = _PREDICATE.fullmatch(left), _PREDICATE.fullmatch(right)
    if p and q and p[1] == q[3] and p[3] == q[1]:
        if p[2] == _REVERSE[q[2]]:
            return None, True
        if p[2] == q[2]:
            return "reversed comparison", False

    a, b = left.split(), right.split()
    if len(a) == len(b):
        changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(changed) == 1:
            i = changed[0]
            if {a[i], b[i]} <= _WEEKDAYS and len(a) >= 2 and len(set(a) & _WEEKDAYS) == 1:
                return "different weekday for the same event", False
            if frozenset((a[i], b[i])) in _OPPOSITES and len(a) >= 2:
                return f"opposing wording around '{a[i]}/{b[i]}'", False
        if _reversed_action(a, b):
            return "reversed subject and object", False
    return _substitution(left, right, claim, reference), False
