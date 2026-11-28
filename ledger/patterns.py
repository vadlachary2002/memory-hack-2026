from __future__ import annotations

import re
from dataclasses import dataclass

from .constants import AttrKind, Domain, Predicate, Tier

NAME_CORE = r"[A-Z][a-zA-Z.-]+(?:\s[A-Z][a-zA-Z.-]+){0,2}"
PLACE_CORE = r"[A-Z][\w.-]*(?:\s(?:[A-Z][\w.-]*|in|of|de|la|le)){0,4}"
FREE_OBJECT = r"[^.;!?\n]+"
FAMILY_RELATIONS = (
    "cousin|uncle|aunt|aunty|nephew|niece|grandmother|grandfather|grandma|grandpa|in-law|father-in-law|mother-in-law"
    "|brother-in-law|sister-in-law"
)
PARTNER_ROLES = "wife|husband|partner|girlfriend|boyfriend|fianc[eé]e?|spouse|fiance"
PARENT_ROLES = "mom|mother|dad|father|mum|mummy|papa|parents?"
SIBLING_ROLES = "brother|sister|sibling|bro|sis|twin"
CHILD_ROLES = "son|daughter|kid|child"
FRIEND_ROLES = "friend|buddy|mate|bestie|pal"
PET_KINDS = "dog|puppy|cat|kitten|parrot|rabbit|hamster|turtle|pet"
DIET_WORDS = (
    "vegetarian|vegan|pescatarian|jain|eggetarian|lactose[- ]intolerant|gluten[- ]free|gluten[- ]intolerant|diabetic|keto|halal|kosher"
)
SELF = r"(?i:\b(?:i|we))"
INTENSIFIER = r"(?i:(?:really|truly|absolutely|totally)\s+)?"


def name_group(group: str) -> str:
    return rf"(?P<{group}>{NAME_CORE})"


def place_group(group: str) -> str:
    return rf"(?P<{group}>{PLACE_CORE})"


def free_group(group: str) -> str:
    return rf"(?P<{group}>{FREE_OBJECT})"


def keywords(pattern: str) -> str:
    return rf"(?i:{pattern})"


@dataclass(frozen=True)
class PatternSpec:
    predicate: Predicate
    regex: re.Pattern[str]
    domains: tuple[Domain, ...] | None = None
    tier: Tier | None = None
    attr_kind: AttrKind | None = None
    role: str | None = None
    ends_fact: bool = False
    subject_group: str | None = None
    object_is_entity: bool = False
    object_is_pet: bool = False
    fixed_attr_key: str | None = None


def spec(predicate: Predicate, pattern: str, **options: object) -> PatternSpec:
    return PatternSpec(predicate=predicate, regex=re.compile(pattern), **options)  # type: ignore[arg-type]


LIVES_IN_PATTERNS = (
    spec(Predicate.LIVES_IN, rf"{SELF}{keywords(r'(?:\s*am|\'m|\'ve|\s+have|\s+now)?\s*(?:live|living|stay|staying|based|settled|residing)\s+(?:in|at|near|around)')}\s+{place_group('obj')}"),
    spec(Predicate.LIVES_IN, rf"{SELF}{keywords(r'(?:\'ve|\s+have)?\s+(?:just\s+)?(?:moved|shifted|relocated)\s+(?:in)?to')}\s+{place_group('obj')}"),
    spec(Predicate.LIVES_IN, rf"{keywords(r'\bmy\s+(?:home|house|flat|apartment|place)\s+is\s+(?:in|at)')}\s+{place_group('obj')}"),
    spec(Predicate.LIVES_IN, rf"{name_group('subj')}\s+{keywords(r'(?:lives|is\s+living|stays|is\s+based)\s+(?:in|at)')}\s+{place_group('obj')}", subject_group="subj"),
)

WORKS_AT_PATTERNS = (
    spec(Predicate.WORKS_AT, rf"{SELF}{keywords(r'(?:\s*am|\'m)?\s*(?:work|working)\s+(?:at|for|with)')}\s+{place_group('obj')}"),
    spec(Predicate.WORKS_AT, rf"{SELF}{keywords(r'(?:\'ve|\s+have)?\s+(?:just\s+)?(?:joined|started\s+working\s+at|got\s+hired\s+at|got\s+a\s+job\s+at)')}\s+{place_group('obj')}"),
    spec(Predicate.WORKS_AT, rf"{keywords(r'\bmy\s+(?:company|employer|workplace)\s+is')}\s+{place_group('obj')}"),
)

REPORTS_TO_PATTERNS = (
    spec(Predicate.REPORTS_TO, rf"{keywords(r'\bmy\s+(?:engineering\s+)?(?:manager|boss|lead|supervisor)(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True, role="manager"),
    spec(Predicate.REPORTS_TO, rf"{SELF}{keywords(r'\s+report\s+to')}\s+{name_group('obj')}", object_is_entity=True, role="manager"),
    spec(Predicate.REPORTS_TO, rf"{name_group('obj')}\s+{keywords(r'is\s+my\s+(?:engineering\s+)?(?:manager|boss|lead|supervisor)')}", object_is_entity=True, role="manager"),
)

EXPENSE_APPROVER_PATTERNS = (
    spec(Predicate.EXPENSE_APPROVER, rf"{name_group('obj')}\s+{keywords(r'(?:approves|has\s+to\s+approve|signs\s+off\s+on|needs\s+to\s+approve|must\s+approve)\s+(?:all\s+)?(?:my\s+)?(?:expenses?|spends?|reimbursements?)')}", object_is_entity=True, role="expense approver"),
    spec(Predicate.EXPENSE_APPROVER, rf"{keywords(r'\bmy\s+expense\s+approver\s+is')}\s+{name_group('obj')}", object_is_entity=True, role="expense approver"),
    spec(Predicate.EXPENSE_APPROVER, rf"{keywords(r'\b(?:expenses?|spends?|purchases?)\b[^.;!?]{0,50}?(?:approved|approval|signed\s+off)\s+(?:by|from)')}\s+{name_group('obj')}", object_is_entity=True, role="expense approver"),
)

PARTNER_OF_PATTERNS = (
    spec(Predicate.PARTNER_OF, rf"{keywords(rf'\bmy\s+(?P<role>{PARTNER_ROLES})(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True),
    spec(Predicate.PARTNER_OF, rf"{name_group('obj')}\s+{keywords(rf'is\s+my\s+(?P<role>{PARTNER_ROLES})')}", object_is_entity=True),
    spec(Predicate.PARTNER_OF, rf"{SELF}{keywords(r'(?:\s*am|\'m)?\s*(?:dating|seeing|married\s+to|engaged\s+to|going\s+out\s+with)')}\s+{name_group('obj')}", object_is_entity=True, role="partner"),
    spec(Predicate.PARTNER_OF, rf"{SELF}{keywords(r'\s+(?:broke\s+up\s+with|split\s+up\s+with|separated\s+from|divorced)')}\s+{name_group('obj')}", object_is_entity=True, role="ex", ends_fact=True),
)

PARENT_OF_PATTERNS = (
    spec(Predicate.PARENT_OF, rf"{keywords(rf'\bmy\s+(?P<role>{CHILD_ROLES})(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True),
    spec(Predicate.PARENT_OF, rf"{name_group('obj')}\s+{keywords(rf'is\s+my\s+(?P<role>{CHILD_ROLES})')}", object_is_entity=True),
)

CHILD_OF_PATTERNS = (
    spec(Predicate.CHILD_OF, rf"{keywords(rf'\bmy\s+(?P<role>{PARENT_ROLES})(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True),
    spec(Predicate.CHILD_OF, rf"{name_group('obj')}\s+{keywords(rf'is\s+my\s+(?P<role>{PARENT_ROLES})')}", object_is_entity=True),
    spec(Predicate.CHILD_OF, rf"\b(?P<obj>Mom|Mum|Mummy|Mother|Dad|Papa|Father)\b", object_is_entity=True, tier=Tier.PASSING),
)

SIBLING_OF_PATTERNS = (
    spec(Predicate.SIBLING_OF, rf"{keywords(rf'\bmy\s+(?P<role>{SIBLING_ROLES})(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True),
    spec(Predicate.SIBLING_OF, rf"{name_group('obj')}\s+{keywords(rf'is\s+my\s+(?P<role>{SIBLING_ROLES})')}", object_is_entity=True),
)

FRIEND_OF_PATTERNS = (
    spec(Predicate.FRIEND_OF, rf"{keywords(rf'\bmy\s+(?:(?:close|good|best|old|college|school|childhood|work|gym)\s+)*(?P<role>{FRIEND_ROLES})(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True),
    spec(Predicate.FRIEND_OF, rf"{name_group('obj')}\s+{keywords(rf'is\s+(?:a|my)\s+(?:(?:close|good|best|old|college|school|childhood)\s+)*(?P<role>{FRIEND_ROLES})')}", object_is_entity=True),
)

OTHER_FAMILY_PATTERNS = (
    spec(Predicate.ATTRIBUTE, rf"{keywords(rf'\bmy\s+(?P<role>{FAMILY_RELATIONS})(?:\s+is|,)?')}\s+{name_group('obj')}", object_is_entity=True, domains=(Domain.FAMILY,)),
    spec(Predicate.ATTRIBUTE, rf"{name_group('obj')}\s+{keywords(rf'is\s+my\s+(?P<role>{FAMILY_RELATIONS})')}", object_is_entity=True, domains=(Domain.FAMILY,)),
)

ADOPTED_PET_PATTERNS = (
    spec(Predicate.ADOPTED_PET, rf"{SELF}{keywords(rf'(?:\'ve|\s+have)?\s+(?:just\s+)?(?:adopted|got|brought\s+home|bought|rescued)\s+(?:a|an|our|my|the)?\s*(?:new\s+)?(?:\w+\s+)?(?P<role>{PET_KINDS})')}(?:\s+{keywords(r'(?:named|called)')})?\s*(?P<obj>{NAME_CORE})?", object_is_entity=True, object_is_pet=True),
    spec(Predicate.ADOPTED_PET, rf"{keywords(rf'\bmy\s+(?P<role>{PET_KINDS})(?:\'s\s+name\s+is|\s+is\s+(?:called|named)|,|\s+is)?')}\s+(?P<obj>{NAME_CORE})", object_is_entity=True, object_is_pet=True),
)

STANDING_RULE_PATTERN = spec(
    Predicate.PREFERENCE,
    keywords(r"\b(?P<obj>(?:never|don't\s+ever|do\s+not\s+ever|always|please\s+always|please\s+never|don't|do\s+not)\s+(?:message|ping|text|call|email|send|remind|book|schedule|share|tell|forward|cc|reply|contact|disturb)\b[^.;!?]*)"),
    attr_kind=AttrKind.STANDING_RULE,
    tier=Tier.DURABLE,
)

PREFERENCE_PATTERNS = (
    STANDING_RULE_PATTERN,
    spec(Predicate.PREFERENCE, rf"{SELF}{keywords(rf'\s+{INTENSIFIER}(?:prefer|love|like|enjoy)')}\s+{free_group('obj')}"),
    spec(Predicate.PREFERENCE, rf"{SELF}{keywords(r'(?:\'m|\s+am)\s+(?:a\s+fan\s+of|into)')}\s+{free_group('obj')}"),
)

DISLIKE_PATTERNS = (
    spec(Predicate.DISLIKES, rf"{SELF}{keywords(r'\s+(?:really\s+)?(?:hate|dislike|can\'t\s+stand|cannot\s+stand|don\'t\s+like|do\s+not\s+like|avoid)')}\s+{free_group('obj')}"),
    spec(Predicate.DISLIKES, rf"{SELF}{keywords(r'(?:\'m|\s+am)\s+(?:not\s+a\s+fan\s+of|dropping|quitting|ditching|done\s+with|giving\s+up\s+on)')}\s+{free_group('obj')}"),
    spec(Predicate.DISLIKES, rf"{name_group('subj')}\s+{keywords(r'(?:really\s+)?(?:hates|dislikes|can\'t\s+stand)')}\s+{free_group('obj')}", subject_group="subj"),
)

CONSIDERED_PATTERNS = (
    spec(Predicate.CONSIDERED, rf"{keywords(r'\b(?:i(?:\'ve\s+been|\s+have\s+been|\'m|\s+am|\s+was)?\s+)?(?:thinking\s+(?:about|of)|considering|looking\s+at|toying\s+with)')}\s+{free_group('obj')}", tier=Tier.PASSING),
    spec(Predicate.CONSIDERED, rf"{keywords(r'^\s*thinking(?:\s+maybe)?')}\s+{free_group('obj')}", tier=Tier.PASSING),
    spec(Predicate.CONSIDERED, rf"{keywords(r'\bmaybe\s+i\s+(?:should|will|could)')}\s+{free_group('obj')}", tier=Tier.PASSING),
)

SEARCHED_FOR_PATTERNS = (
    spec(Predicate.SEARCHED_FOR, rf"{SELF}{keywords(r'(?:\'ve\s+been|\s+have\s+been|\'m|\s+am|\s+was)?\s*(?:searching|looking|googling|browsing|hunting|shopping)\s+for')}\s+{free_group('obj')}", tier=Tier.PASSING),
    spec(Predicate.SEARCHED_FOR, rf"{SELF}{keywords(r'\s+(?:searched|googled|looked\s+up|looked\s+for)')}\s+{free_group('obj')}", tier=Tier.PASSING),
)

STARTED_PROJECT_PATTERNS = (
    spec(
        Predicate.STARTED_PROJECT,
        rf"{keywords(r'\b(?:i(?:\'m|\s+am|\'ve|\s+have)?\s+)?(?:now\s+)?(?:owning|leading|driving|heading|kicking\s+off|kicked\s+off|started|starting|began|launched|taking\s+over)\s+(?:on\s+)?(?:the\s+)?')}(?P<obj>[^.;!?]*?{keywords(r'(?:migration|project|service|feature|launch|initiative|rollout|revamp|redesign|integration|pipeline|platform)')}[^.;!?]*)",
    ),
)

ALLERGIC_TO_PATTERNS = (
    spec(Predicate.ALLERGIC_TO, rf"{SELF}{keywords(r'(?:\s*am|\'m)?\s*(?:severely\s+|mildly\s+)?allergic\s+to')}\s+(?P<obj>[^.,;!?]+?)(?=\s+{keywords(r'(?:so|because|and|but)')}\b|[.,;!?]|$)"),
    spec(Predicate.ALLERGIC_TO, rf"{name_group('subj')}\s+{keywords(r'(?:is|\'s|are)\s+(?:severely\s+|mildly\s+|also\s+)?allergic\s+to')}\s+(?P<obj>[^.,;!?]+?)(?=\s+{keywords(r'(?:so|because|and|but)')}\b|[.,;!?]|$)", subject_group="subj"),
    spec(Predicate.ALLERGIC_TO, rf"{SELF}{keywords(r'\s+(?:have|got)\s+(?:an?\s+)?(?:allergy|intolerance)\s+(?:to|of)')}\s+(?P<obj>[^.,;!?]+)"),
)

DIETARY_PATTERNS = (
    spec(Predicate.DIETARY, rf"{SELF}{keywords(rf'(?:\'m|\s+am)\s+(?:a\s+)?(?:strict\s+)?')}(?P<obj>{keywords(DIET_WORDS)})"),
    spec(Predicate.DIETARY, rf"{name_group('subj')}\s+{keywords(rf'(?:is|\'s)\s+(?:a\s+)?(?:strict\s+)?')}(?P<obj>{keywords(DIET_WORDS)})", subject_group="subj"),
    spec(Predicate.DIETARY, rf"{SELF}{keywords(r'\s+(?:don\'t|do\s+not|can\'t|cannot|never)\s+eat')}\s+{free_group('obj')}"),
    spec(Predicate.DIETARY, rf"{SELF}{keywords(r'(?:\'m|\s+am|\s+follow)\s+(?:on\s+)?(?:a\s+)?')}(?P<obj>[\w-]+\s+diet)"),
)

TODO_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"\b(?:(?:i\s+)?(?:still\s+)?(?:need|have|got|gotta|must|should)\s+to|will\s+figure\s+(?:it\s+)?out)\s*(?P<obj>[^.;!?]*)"),
    attr_kind=AttrKind.TODO,
    tier=Tier.PASSING,
)

CANCELLATION_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"(?P<obj>[^.;!?]*\b(?:is|are|got|has\s+been|was)\s+(?:cancelled|canceled|called\s+off|postponed)\b[^.;!?]*)"),
    attr_kind=AttrKind.CANCELLATION,
)

RESCHEDULE_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"(?P<obj>[^.;!?]*\b(?:moved|rescheduled|shifted|preponed|pushed)\s+(?:it\s+)?(?:to|till|until|by)\b[^.;!?]*)"),
    attr_kind=AttrKind.APPOINTMENT,
)

BOOKING_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"\b(?:booked|reserved|confirmed|scheduled|ordered|bought)\s+(?P<obj>[^.;!?]+)"),
    attr_kind=AttrKind.APPOINTMENT,
)

ROUTINE_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"\b(?:i\s+)?(?:usually|generally|normally|typically|every\s+(?:week|day|weekend|sunday|monday|tuesday|wednesday|thursday|friday|saturday))\s+(?P<obj>[^.;!?]+)"),
    attr_kind=AttrKind.ROUTINE,
)

SCHEDULE_CHANGE_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"\b(?:shifting|moving|switching|changing)\s+(?P<obj>[^.;!?]+?\s+to\s+[^.;!?]+)"),
    attr_kind=AttrKind.ROUTINE,
)

MY_THING_IS_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"\bmy\s+(?P<key>[\w\s-]{2,30}?)\s+(?:is|are|=|:)\s+(?P<obj>[^.;!?]+)"),
)

TOPIC_IS_ON_PATTERN = spec(
    Predicate.ATTRIBUTE,
    rf"(?P<key>[A-Z][\w\s'.-]{{2,60}}?)\s+{keywords(r'(?:is|are)\s+(?:on|at|scheduled\s+for|set\s+for|due\s+on|due)')}\s+(?P<obj>[^.;!?]+)",
)

SPEECH_ACT_PATTERN = spec(
    Predicate.ATTRIBUTE,
    rf"(?P<subj>{NAME_CORE})\s+{keywords(r'(?:texted|messaged|pinged|called|emailed|invited|asked)(?:\s+me)?(?:\s+(?:saying|to\s+say))?,?')}\s+(?P<obj>[^.;!?]+)",
    subject_group="subj",
    attr_kind=AttrKind.MESSAGE,
)

DEADLINE_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"\b(?:the\s+)?(?P<key>deadline|due\s+date|target\s+date)\s+(?:is|was|now|moves\s+to|moved\s+to|has\s+moved\s+to|got\s+moved\s+to)?\s*(?:on\s+)?(?P<obj>[^.;!?]+)"),
    attr_kind=AttrKind.DEADLINE,
    tier=Tier.DURABLE,
)

PROGRESS_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(r"(?P<obj>[^.;!?]*\b(?:episodes?|ep\.?|chapters?|seasons?)\s+\d+[^.;!?]*)"),
    attr_kind=AttrKind.ROUTINE,
    tier=Tier.PASSING,
)

TEMPORAL_TOKEN = (
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|tonight|today|next\s+week|this\s+week"
    r"|\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}(?:st|nd|rd|th)\b|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})"
)

TEMPORAL_PATTERN = spec(
    Predicate.ATTRIBUTE,
    keywords(rf"(?P<obj>[^.;!?]*\b{TEMPORAL_TOKEN}[^.;!?]*)"),
    attr_kind=AttrKind.APPOINTMENT,
    tier=Tier.PASSING,
)

IMPORTANCE_MARKER = re.compile(
    r"(?i)\b(?:really\s+(?:really\s+)?important|very\s+important|super\s+important|can't\s+miss|must\s+not\s+miss|never\s+forgive\s+me|mandatory|critical|top\s+priority)\b"
)

PREDICATE_PATTERN_GROUPS: tuple[tuple[PatternSpec, ...], ...] = (
    LIVES_IN_PATTERNS,
    WORKS_AT_PATTERNS,
    REPORTS_TO_PATTERNS,
    EXPENSE_APPROVER_PATTERNS,
    PARTNER_OF_PATTERNS,
    PARENT_OF_PATTERNS,
    CHILD_OF_PATTERNS,
    SIBLING_OF_PATTERNS,
    FRIEND_OF_PATTERNS,
    OTHER_FAMILY_PATTERNS,
    ADOPTED_PET_PATTERNS,
    PREFERENCE_PATTERNS,
    DISLIKE_PATTERNS,
    CONSIDERED_PATTERNS,
    SEARCHED_FOR_PATTERNS,
    STARTED_PROJECT_PATTERNS,
    ALLERGIC_TO_PATTERNS,
    DIETARY_PATTERNS,
)

ATTRIBUTE_FALLBACK_PATTERNS: tuple[PatternSpec, ...] = (
    CANCELLATION_PATTERN,
    RESCHEDULE_PATTERN,
    BOOKING_PATTERN,
    SCHEDULE_CHANGE_PATTERN,
    DEADLINE_PATTERN,
    PROGRESS_PATTERN,
    ROUTINE_PATTERN,
    TODO_PATTERN,
    SPEECH_ACT_PATTERN,
    MY_THING_IS_PATTERN,
    TOPIC_IS_ON_PATTERN,
)
