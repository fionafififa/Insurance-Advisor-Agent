from typing import Any, Literal, NotRequired, TypedDict

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

# 路由意图常量
Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "clause_qa",
    "claim",
    "human_handoff",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


class ProductReference(TypedDict):
    id: int
    name: str
    status: str


class PendingClause(TypedDict):
    question: str
    candidates: list[ProductReference]


class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态"""

    previous_workflow: Intent
    active_workflow: Intent
    confirmed_product: NotRequired[ProductReference | None]
    pending_clause: NotRequired[PendingClause | None]
    clause_question: NotRequired[str | None]
    selected_product_name: NotRequired[str | None]
    product_resolution: NotRequired[dict[str, Any] | None]
    clause_traces: NotRequired[list[dict[str, Any]]]
