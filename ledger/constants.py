from __future__ import annotations

from enum import StrEnum

USER_ENTITY_ID = 1
USER_CANONICAL_NAME = "user"
REDACTED_MARKER = "[redacted]"
MIN_PASTED_QUOTE_WORDS = 4
MIN_SUPERSEDE_TOKEN_OVERLAP = 1
EXTRACT_CHUNK_CHARS = 6000
EXTRACT_MAX_OUTPUT_TOKENS = 700
MAX_OBJECT_CHARS = 200
ANSWER_INPUT_TOKEN_BUDGET = 3800
CLASSIFY_PROMPT_TOKEN_RESERVE = 450
ANSWER_PROMPT_TOKEN_RESERVE = 500
MAX_RECALLED_FACTS = 40
MAX_QUOTE_CHARS = 280
EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_CACHE_DIR = "/opt/models"


class Predicate(StrEnum):
    LIVES_IN = "lives_in"
    WORKS_AT = "works_at"
    REPORTS_TO = "reports_to"
    EXPENSE_APPROVER = "expense_approver"
    PARTNER_OF = "partner_of"
    PARENT_OF = "parent_of"
    CHILD_OF = "child_of"
    SIBLING_OF = "sibling_of"
    FRIEND_OF = "friend_of"
    ADOPTED_PET = "adopted_pet"
    PREFERENCE = "preference"
    DISLIKES = "dislikes"
    CONSIDERED = "considered"
    SEARCHED_FOR = "searched_for"
    STARTED_PROJECT = "started_project"
    ALLERGIC_TO = "allergic_to"
    DIETARY = "dietary"
    ATTRIBUTE = "attribute"


class Domain(StrEnum):
    LOCATION = "location"
    WORK = "work"
    HEALTH = "health"
    FOOD = "food"
    DINING = "dining"
    TRAVEL = "travel"
    GIFTS = "gifts"
    FINANCE = "finance"
    RELATIONSHIPS = "relationships"
    PETS = "pets"
    FAMILY = "family"
    HOME = "home"
    TECH = "tech"
    PREFERENCES = "preferences"
    GENERAL = "general"


class Tier(StrEnum):
    DURABLE = "durable"
    PASSING = "passing"
    SCRATCH = "scratch"


class EntityType(StrEnum):
    USER = "user"
    PERSON = "person"


class TurnRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    EVENT_INBOUND = "event_inbound"
    EVENT_USER = "event_user"
    EVENT_ASSISTANT = "event_assistant"


class LlmPurpose(StrEnum):
    EXTRACT = "extract"
    CLASSIFY = "classify"
    FORGET = "forget"
    SCREEN = "screen"
    ANSWER = "answer"
    ACT = "act"


class EventSource(StrEnum):
    INBOUND = "inbound"
    USER = "user"
    ASSISTANT = "assistant"


class EventOp(StrEnum):
    ADD_MESSAGE = "add_message"
    ADD_PERSON = "add_person"
    ADD_EVENT = "add_event"
    UPDATE_EVENT = "update_event"
    CANCEL_EVENT = "cancel_event"
    RSVP_EVENT = "rsvp_event"
    ADD_EMAIL = "add_email"
    ADD_DOC = "add_doc"
    UPDATE_DOC = "update_doc"
    ADD_DOC_COMMENT = "add_doc_comment"
    ADD_TASK = "add_task"
    UPDATE_TASK = "update_task"
    ADD_TASK_COMMENT = "add_task_comment"
    ADD_REMINDER = "add_reminder"
    COMPLETE_REMINDER = "complete_reminder"
    ADD_CHANNEL = "add_channel"


class AttrKind(StrEnum):
    TODO = "todo"
    STANDING_RULE = "standing_rule"
    DEADLINE = "deadline"
    APPOINTMENT = "appointment"
    ROUTINE = "routine"
    MESSAGE = "message"
    EMAIL = "email"
    CANCELLATION = "cancellation"
    IMPORTANT = "important"
    AGENT_ACTION = "agent_action"


class QueryIntent(StrEnum):
    LOOKUP = "lookup"
    IMPORTANCE = "importance"
    PENDING = "pending"
    HISTORY = "history"
    RECENT = "recent"


PREDICATE_DEFAULT_DOMAINS: dict[Predicate, tuple[Domain, ...]] = {
    Predicate.LIVES_IN: (Domain.LOCATION,),
    Predicate.WORKS_AT: (Domain.WORK,),
    Predicate.REPORTS_TO: (Domain.WORK,),
    Predicate.EXPENSE_APPROVER: (Domain.WORK, Domain.FINANCE),
    Predicate.PARTNER_OF: (Domain.RELATIONSHIPS,),
    Predicate.PARENT_OF: (Domain.FAMILY,),
    Predicate.CHILD_OF: (Domain.FAMILY,),
    Predicate.SIBLING_OF: (Domain.FAMILY,),
    Predicate.FRIEND_OF: (Domain.RELATIONSHIPS,),
    Predicate.ADOPTED_PET: (Domain.PETS,),
    Predicate.PREFERENCE: (Domain.PREFERENCES,),
    Predicate.DISLIKES: (Domain.PREFERENCES,),
    Predicate.CONSIDERED: (Domain.GENERAL,),
    Predicate.SEARCHED_FOR: (Domain.GENERAL,),
    Predicate.STARTED_PROJECT: (Domain.WORK,),
    Predicate.ALLERGIC_TO: (Domain.HEALTH,),
    Predicate.DIETARY: (Domain.HEALTH, Domain.FOOD),
    Predicate.ATTRIBUTE: (Domain.GENERAL,),
}

PREDICATE_DEFAULT_TIER: dict[Predicate, Tier] = {
    Predicate.CONSIDERED: Tier.PASSING,
    Predicate.SEARCHED_FOR: Tier.PASSING,
}

PREDICATE_TOPIC_WORDS: dict[Predicate, tuple[str, ...]] = {
    Predicate.LIVES_IN: ("home", "city", "address", "location", "residence", "town"),
    Predicate.WORKS_AT: ("job", "employer", "company", "workplace", "office", "work"),
    Predicate.REPORTS_TO: ("manager", "boss", "supervisor"),
    Predicate.EXPENSE_APPROVER: ("approver", "approval"),
    Predicate.PARTNER_OF: ("partner", "spouse", "wife", "husband", "girlfriend", "boyfriend", "ex", "relationship"),
    Predicate.PARENT_OF: ("child", "son", "daughter", "kid", "kids"),
    Predicate.CHILD_OF: ("parent", "mother", "father", "mom", "dad"),
    Predicate.SIBLING_OF: ("sibling", "brother", "sister"),
    Predicate.FRIEND_OF: ("friend", "buddy"),
    Predicate.ADOPTED_PET: ("pet", "dog", "cat", "puppy", "kitten"),
    Predicate.PREFERENCE: ("preference", "favourite", "favorite", "habit"),
    Predicate.DISLIKES: ("dislike", "hate"),
    Predicate.STARTED_PROJECT: ("project",),
    Predicate.ALLERGIC_TO: ("allergy", "allergies", "allergic"),
    Predicate.DIETARY: ("diet", "food", "eating"),
}

SINGLE_VALUED_PREDICATES =frozenset(
    {Predicate.LIVES_IN, Predicate.WORKS_AT, Predicate.REPORTS_TO, Predicate.EXPENSE_APPROVER}
)

DOMAIN_KEYWORDS: dict[Domain, tuple[str, ...]] = {
    Domain.LOCATION: ("live", "lives", "living", "city", "address", "moved", "based", "where"),
    Domain.WORK: (
        "work", "office", "job", "offer", "manager", "boss", "deadline", "migration", "project", "standup",
        "meeting", "colleague", "slack", "ticket", "pr", "review", "sprint", "company", "salary", "team",
    ),
    Domain.HEALTH: ("allergic", "allergy", "doctor", "dentist", "clinic", "fever", "sick", "gym", "workout", "medicine"),
    Domain.FOOD: ("eat", "food", "vegetarian", "vegan", "diet", "dinner", "lunch", "cook", "peanut", "recipe"),
    Domain.DINING: ("restaurant", "cafe", "coffee", "reservation", "brunch", "table"),
    Domain.TRAVEL: ("flight", "trip", "travel", "hotel", "ticket", "train", "airport", "jaipur", "book", "booked"),
    Domain.GIFTS: ("gift", "present", "surprise", "birthday", "anniversary"),
    Domain.FINANCE: ("expense", "expenses", "budget", "salary", "invoice", "payment", "approve", "approval", "loan", "tax"),
    Domain.RELATIONSHIPS: ("friend", "partner", "wife", "husband", "girlfriend", "boyfriend", "dating", "ex"),
    Domain.PETS: ("dog", "cat", "pet", "puppy", "kitten", "vet"),
    Domain.FAMILY: ("mom", "mother", "dad", "father", "sister", "brother", "cousin", "family", "son", "daughter", "uncle", "aunt"),
    Domain.HOME: ("home", "flat", "apartment", "rent", "furniture", "landlord"),
    Domain.TECH: ("laptop", "phone", "software", "app", "code", "server", "database", "wifi"),
    Domain.PREFERENCES: ("prefer", "like", "love", "hate", "dislike", "favourite", "favorite", "usually", "always", "never"),
}
