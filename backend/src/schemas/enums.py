import enum


class UserQueryAgentAction(enum.Enum):
    PRODUCT_SEARCH = "product_search"
    PERSONALIZATION = "personalization"


class EventType(enum.Enum):
    PERSONALIZATION_WORKFLOW = "personalization_workflow"
    PRODUCT_SEARCH = "product_search"
    MEMORY = "memory"
    ERROR = "error"


class StatusEnum(enum.Enum):
    pending = "pending"
    running = "in-progress"
    done = "done"
    failed = "failed"
