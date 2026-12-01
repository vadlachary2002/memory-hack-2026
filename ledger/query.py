from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .commitments import question_days
from .constants import DOMAIN_KEYWORDS, Domain, Predicate, QueryIntent
from .store import LedgerStore
from .text_utils import content_tokens, stem

QUESTION_FILLER = frozenset(
    "anyone someone anything something everything recently usually please tell remind know remember need needs name names thing "
    "things kind sort lot".split()
)
INTENT_PATTERNS: tuple[tuple[QueryIntent, re.Pattern[str]], ...] = (
    (QueryIntent.IMPORTANCE, re.compile(r"(?i)\bimportant\b|keep in mind|should (?:i )?(?:know|remember)|priorit|don'?t (?:let me )?forget|heads[- ]up")),
    (QueryIntent.RECENT, re.compile(r"(?i)what'?s new|what(?:'s| is| has been) (?:going on|happening)|this week|lately|catch (?:him|her|them) up|\bupdate\b.*\b(?:on|about)\b|fill (?:him|her|them) in|how have things been")),
    (QueryIntent.PENDING, re.compile(r"(?i)\bleft to\b|still need|pending|to-?do|remaining|outstanding|sort out|yet to|what else|need to (?:do|buy|book|get)")),
    (QueryIntent.HISTORY, re.compile(r"(?i)\bused to\b|previously|originally|before that|earlier|was it\b|changed from|first time|at first|so far|in total|altogether|how many")),
)
MESSAGE_QUESTION = re.compile(r"(?i)\b(?:ask(?:ed)?|want(?:ed)?|anyone|someone|messag\w*|text(?:ed)?|email\w*|reply|replied|request\w*|wrote|said|told|invite\w*)\b")
MEETUP_QUESTION = re.compile(r"(?i)\b(?:meet(?:\s|-)?up|meet|catch(?:\s|-)?up|hang(?:\s|-)?out|get(?:\s|-)?together|grab|plans?\s+with)\b")
MEETUP_WORDS = ("coffee", "dinner", "lunch", "breakfast", "drinks", "catch", "grab", "meet", "hangout", "rematch", "game", "party")
PREDICATE_KEYWORDS: dict[Predicate, tuple[str, ...]] = {
    Predicate.LIVES_IN: ("live", "lives", "living", "city", "address", "moved", "based", "stay"),
    Predicate.WORKS_AT: ("works", "employer", "company", "job", "joined"),
    Predicate.REPORTS_TO: ("manager", "boss", "report", "reports", "supervisor"),
    Predicate.EXPENSE_APPROVER: ("expense", "expenses", "reimbursement", "approver", "approves"),
    Predicate.PARTNER_OF: ("wife", "husband", "partner", "girlfriend", "boyfriend", "spouse", "fiance", "dating"),
    Predicate.PARENT_OF: ("son", "daughter", "kid", "kids", "child", "children"),
    Predicate.CHILD_OF: ("mom", "mother", "dad", "father", "parents", "parent"),
    Predicate.SIBLING_OF: ("sister", "brother", "sibling", "siblings"),
    Predicate.FRIEND_OF: ("friend", "friends", "buddy"),
    Predicate.ADOPTED_PET: ("pet", "pets", "dog", "cat", "puppy", "kitten"),
    Predicate.PREFERENCE: ("prefer", "like", "love", "favourite", "favorite", "rule", "rules"),
    Predicate.DISLIKES: ("dislike", "hate", "avoid", "watch", "put on"),
    Predicate.CONSIDERED: ("considering", "thinking", "considered", "maybe"),
    Predicate.SEARCHED_FOR: ("searching", "searched", "looking"),
    Predicate.STARTED_PROJECT: ("project", "owning", "migration", "started"),
    Predicate.ALLERGIC_TO: ("allergic", "allergy", "allergies", "intolerant"),
    Predicate.DIETARY: ("vegetarian", "vegan", "diet", "eat", "dietary", "food"),
}


@dataclass
class QueryPlan:
    question: str
    intent: QueryIntent = QueryIntent.LOOKUP
    tokens: set[str] = field(default_factory=set)
    entity_ids: list[int] = field(default_factory=list)
    domains: set[Domain] = field(default_factory=set)
    predicates: set[Predicate] = field(default_factory=set)
    asks_about_messages: bool = False
    days: tuple[date, date] | None = None


def parse_question(question: str, store: LedgerStore) -> QueryPlan:
    raw_tokens = {word for word in re.findall(r"[a-z0-9]+", question.lower())}
    meaningful = {token for token in content_tokens(question) if token not in QUESTION_FILLER}
    plan = QueryPlan(question=question, tokens={stem(token) for token in meaningful})
    if MEETUP_QUESTION.search(question):
        plan.tokens |= {stem(word) for word in MEETUP_WORDS}
    plan.intent = _detect_intent(question)
    plan.entity_ids = [int(entity["id"]) for entity in store.entities_mentioned_in(question)]
    plan.domains = {domain for domain, words in DOMAIN_KEYWORDS.items() if raw_tokens.intersection(words)}
    plan.predicates = {predicate for predicate, words in PREDICATE_KEYWORDS.items() if raw_tokens.intersection(words)}
    plan.asks_about_messages = bool(MESSAGE_QUESTION.search(question))
    plan.days = question_days(question, store.latest_session_time())
    return plan


def _detect_intent(question: str) -> QueryIntent:
    for intent, pattern in INTENT_PATTERNS:
        if pattern.search(question):
            return intent
    return QueryIntent.LOOKUP
