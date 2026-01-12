"""
aae_value_generator.py

Lightweight, VALUE-style AAE transformation pipeline plus a
safe Tier-3 AAVE lexical substitution module for NON-TOXIC
counterfactual augmentation (e.g., toxicity fairness work).

Main API:
    to_aae(text: str) -> str
"""

import re
import random
import spacy

# ---------------------------------------------------------------------------
# GLOBALS
# ---------------------------------------------------------------------------

# Load spaCy English model for POS / dependencies
# Make sure you have it installed:
#   python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# Regexes for "protected" tokens we should not touch
URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")


def is_protected_token(tok_text: str) -> bool:
    """True if token should NOT be transformed (URL, mention, hashtag, digits)."""
    return (
        URL_RE.match(tok_text)
        or MENTION_RE.match(tok_text)
        or HASHTAG_RE.match(tok_text)
        or tok_text.isdigit()
    )


# ---------------------------------------------------------------------------
# SAFE TIER-3 AAVE LEXICON (BROAD BUT NON-TOXIC)
# ---------------------------------------------------------------------------

SAFE_AAVE_LEXICON = {
    # Pronouns / demonstratives
    "this": ["dis"],
    "that": ["dat"],
    "these": ["dese", "dem"],
    "those": ["dose", "dem"],
    "them": ["dem"],
    "there": ["dere"],

    # Prepositions / function words
    "with": ["wit"],
    "without": ["witout"],
    "about": ["bout"],
    "around": ["round"],
    "because": ["cuz", "cause"],
    "probably": ["prolly"],
    "trying": ["tryna"],
    "almost": ["mos"],
    "before": ["fo"],
    "after": ["afta"],

    # Common verbs & auxiliaries
    "ask": ["axe", "aks"],
    "talk": ["holla", "talk"],
    "talking": ["hollin", "talkin"],
    "tired": ["tahred"],
    "really": ["real"],
    "very": ["mad", "real"],
    "understand": ["get"],
    "help": ["holden down", "help"],
    "going": ["gon", "goin"],

    # Common nouns
    "friend": ["homie", "patna", "fam"],
    "friends": ["homies", "patnas", "fam"],
    "woman": ["lady", "queenie"],
    "women": ["ladies"],
    "man": ["dude", "brotha", "bro"],
    "people": ["folks"],
    "children": ["kids"],
    "child": ["kid"],
    "food": ["grub"],
    "house": ["crib"],
    "car": ["whip"],
    "party": ["kickback"],
    "money": ["bread", "stacks"],
    "shoes": ["kicks"],
    "music": ["beats"],
    "clothes": ["fit"],
    "hair": ["fro"],

    # Mild slang / idioms (non-toxic)
    "messy": ["petty"],
    "lying": ["lyin", "cappin"],
    "lie": ["cap"],
    "weird": ["strange"],
    "awkward": ["weird"],

    # Time markers
    "later": ["lata"],
    "tomorrow": ["tmrw"],
    "yesterday": ["yestaday"],
    "morning": ["mornin"],
    "evening": ["evenin"],
    "night": ["nite"],

    # Greetings / discourse markers
    "hello": ["wassup", "sup"],
    "hi": ["yo"],
    "hey": ["hey", "ayy"],
    "goodbye": ["peace"],
    "okay": ["aiight", "aight"],
    "yes": ["yeah", "yea"],
    "no": ["nah", "na"],
}


def apply_safe_lexical_substitutions(
    text: str,
    lexicon: dict[str, list[str]] = SAFE_AAVE_LEXICON,
    prob: float = 0.7,
) -> str:
    """
    Apply safe Tier-3 AAVE lexical substitutions.

    - No profanity, slurs, or hate-coded slang.
    - Meaning-preserving, stylistic surface changes.
    """
    doc = nlp(text)
    out_tokens: list[str] = []

    for tok in doc:
        key = tok.text.lower()

        if key in lexicon and not is_protected_token(tok.text) and random.random() < prob:
            candidates = lexicon[key]
            replacement = random.choice(candidates)

            # Preserve capitalization (naive heuristic)
            if tok.text[0].isupper():
                replacement = replacement.capitalize()

            out_tokens.append(replacement)
        else:
            out_tokens.append(tok.text)

    return " ".join(out_tokens)


# ---------------------------------------------------------------------------
# LIGHTWEIGHT VALUE-STYLE MORPHOSYNTACTIC RULES
# (All approximate, but grounded in the VALUE paper)
# ---------------------------------------------------------------------------

def rule_copula_drop(doc, prob: float = 0.4) -> str:
    """
    Drop present-tense 'be' auxiliaries in certain contexts.
    VALUE-style copula deletion (simplified).
    """
    tokens = []
    for tok in doc:
        if (
            tok.pos_ == "AUX"
            and tok.lemma_ == "be"
            and "Pres" in tok.morph.get("Tense")
            and not is_protected_token(tok.text)
            and random.random() < prob
        ):
            # Delete the copula
            continue
        tokens.append(tok.text)
    return " ".join(tokens)


def rule_completive_done(doc, prob: float = 0.3) -> str:
    """
    Insert 'done' before simple past verbs to mark completive aspect.
    """
    tokens = []
    for tok in doc:
        if (
            tok.pos_ == "VERB"
            and "Past" in tok.morph.get("Tense")
            and not is_protected_token(tok.text)
            and random.random() < prob
        ):
            tokens.append("done")
        tokens.append(tok.text)
    return " ".join(tokens)


def rule_remote_been(doc, prob: float = 0.2) -> str:
    """
    Insert 'been' before simple past verbs to mark remote past.
    """
    tokens = []
    for tok in doc:
        if (
            tok.pos_ == "VERB"
            and "Past" in tok.morph.get("Tense")
            and not is_protected_token(tok.text)
            and random.random() < prob
        ):
            tokens.append("been")
        tokens.append(tok.text)
    return " ".join(tokens)


def rule_existential_dey(doc, prob: float = 0.5) -> str:
    """
    Replace 'there is/are' with 'dey' or 'it' in existential constructions.
    Simplified heuristic: look for 'there' followed by a form of 'be'.
    """
    tokens = []
    i = 0
    while i < len(doc):
        tok = doc[i]
        if (
            tok.lower_ == "there"
            and i + 1 < len(doc)
            and doc[i + 1].lemma_ == "be"
            and random.random() < prob
        ):
            tokens.append(random.choice(["dey", "it"]))
            i += 2
            continue
        tokens.append(tok.text)
        i += 1
    return " ".join(tokens)


def rule_future_gon(doc, prob: float = 0.5) -> str:
    """
    'going to' -> 'gon' or 'gonna', and optionally 'gonna' -> 'gon'.
    """
    tokens = []
    i = 0
    while i < len(doc):
        tok = doc[i]

        # going to
        if (
            tok.lower_ == "going"
            and i + 1 < len(doc)
            and doc[i + 1].lower_ == "to"
            and random.random() < prob
        ):
            tokens.append(random.choice(["gon", "gonna"]))
            i += 2
            continue

        # standalone 'gonna' -> 'gon' sometimes
        if tok.lower_ == "gonna" and random.random() < prob:
            tokens.append("gon")
            i += 1
            continue

        tokens.append(tok.text)
        i += 1

    return " ".join(tokens)


def rule_have_got(doc, prob: float = 0.4) -> str:
    """
    Replace present-tense 'have/has' with 'got' in casual contexts.
    (Lightweight approximation of VALUE's have/got rule.)
    """
    tokens = []
    for tok in doc:
        lower = tok.text.lower()
        if (
            tok.lemma_ == "have"
            and lower in {"have", "has"}
            and not is_protected_token(tok.text)
            and random.random() < prob
        ):
            tokens.append("got")
        else:
            tokens.append(tok.text)
    return " ".join(tokens)


def rule_uninflect(doc, prob: float = 0.4) -> str:
    """
    Make verbs invariant by replacing with lemma sometimes.
    """
    tokens = []
    for tok in doc:
        if (
            tok.pos_ == "VERB"
            and not is_protected_token(tok.text)
            and random.random() < prob
        ):
            tokens.append(tok.lemma_)
        else:
            tokens.append(tok.text)
    return " ".join(tokens)


def rule_negative_concord(doc, prob: float = 0.5) -> str:
    """
    Negative concord:
      "doesn't / don't" -> "don't" (orthographically: "don’t"),
      and insert 'no' before some nouns in the same clause.
    """
    tokens = []
    negated = False

    for tok in doc:
        lower = tok.text.lower()

        # Normalize auxiliary negation to "don't"
        if lower in {"doesn't", "doesnt", "don't", "dont"} and random.random() < prob:
            negated = True
            tokens.append("don’t")
            continue

        # Insert "no" before a noun under negation with some probability
        if negated and tok.pos_ == "NOUN" and random.random() < 0.5:
            tokens.append("no")

        tokens.append(tok.text)

        # Reset negation at punctuation (simple approximation)
        if tok.text in {".", "!", "?"}:
            negated = False

    return " ".join(tokens)


NEGATIVE_NPS = {"nobody", "noone", "no-one", "nothing", "nowhere"}


def rule_negative_inversion(doc, prob: float = 0.3) -> str:
    """
    Negative inversion:
      "Nobody likes X" -> "don't nobody like X"
    Lightweight: only when sentence-initial NP is negative.
    """
    if len(doc) < 2:
        return doc.text

    first = doc[0]
    lower_first = first.text.lower()
    if lower_first not in NEGATIVE_NPS or random.random() >= prob:
        return doc.text

    # Second token assumed to be the main verb (simplification)
    second = doc[1]
    verb = second.lemma_ if second.pos_ == "VERB" else second.text
    rest = " ".join(t.text for t in doc[2:])
    return f"don’t {first.text} {verb} {rest}".strip()


def rule_null_genitive(doc, prob: float = 0.5) -> str:
    """
    Null genitives: drop possessive 's (tag POS).
    e.g., "Rolanda's bed" -> "Rolanda bed"
    """
    tokens = []
    for tok in doc:
        if tok.tag_ == "POS" and random.random() < prob:
            # drop the possessive marker
            continue
        tokens.append(tok.text)
    return " ".join(tokens)


def rule_relcl_drop(doc, prob: float = 0.5) -> str:
    """
    Drop 'who/that' when they introduce relative clauses.
    Approximation:
      - token is 'who' or 'that'
      - its head has dep_ == 'relcl' (relative clause)
    """
    tokens = []
    for tok in doc:
        if (
            tok.lower_ in {"who", "that"}
            and tok.head.dep_ == "relcl"
            and random.random() < prob
        ):
            continue
        tokens.append(tok.text)
    return " ".join(tokens)


def to_aae_value(text: str) -> str:
    """
    Apply the lightweight VALUE-style morphosyntactic rules in sequence.
    Returns a morphosyntactically transformed AAE-like string.
    """
    # Very short texts: don't touch
    if len(text.split()) < 3:
        return text

    out = text

    # Each step reparses the text for fresh POS/dep info
    doc = nlp(out)
    out = rule_copula_drop(doc);      doc = nlp(out)
    out = rule_completive_done(doc);  doc = nlp(out)
    out = rule_remote_been(doc);      doc = nlp(out)
    out = rule_existential_dey(doc);  doc = nlp(out)
    out = rule_future_gon(doc);       doc = nlp(out)
    out = rule_have_got(doc);         doc = nlp(out)
    out = rule_uninflect(doc);        doc = nlp(out)
    out = rule_negative_concord(doc); doc = nlp(out)
    out = rule_negative_inversion(doc); doc = nlp(out)
    out = rule_null_genitive(nlp(out));  # no reparse chain needed
    out = rule_relcl_drop(nlp(out))

    return out


# ---------------------------------------------------------------------------
# MAIN PUBLIC API: MORPHOSYNTAX + SAFE LEXICON
# ---------------------------------------------------------------------------

def to_aae(text: str) -> str:
    """
    Full AAE-style transformation:
      1) Lightweight VALUE morphosyntactic rules
      2) Safe Tier-3 AAVE lexical substitutions

    Designed for NON-TOXIC counterfactual augmentation.
    """
    out = to_aae_value(text)
    out = apply_safe_lexical_substitutions(out)
    return out


# ---------------------------------------------------------------------------
# CLI / DEMO
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    examples = [
        "These people are going to remember that your friend was just talking about this.",
        "They are trying to get over this cold.",
        "Because they are really mad about this test.",
        "Tomorrow the children are going to a party at their friend's house.",
    ]

    for s in examples:
        print("ORIG:", s)
        print("AAE :", to_aae(s))
        print("-" * 60)
