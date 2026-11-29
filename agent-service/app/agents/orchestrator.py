import asyncio
import re
from time import perf_counter

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command

from app.core.config import settings
from app.core.logging import get_logger
from app.modules.product.resolution import ProductMatch, resolve_product, select_pending_product
from app.rag.effective import pin_clause_versions

from .clause_qa import answer_clause
from .schemas import InsuranceAgentState, Intent
from .intent_router import CLAUSE_SIGNAL, CLAUSE_TERMS, router
from .chitchat import init_chitchat_agent
from .insurance_advisor import init_insurance_advisor

logger = get_logger(__name__)

FOLLOW_UP = re.compile(
    rf"^(?:那(?:么)?[，,\s]*|请问)?(?:这款(?:产品)?|这个(?:产品)?|它|该产品|这份(?:保单)?|刚才那款)?"
    rf"[的\s]*(?:{CLAUSE_TERMS})"
)
OTHER_WORKFLOW = re.compile(r"推荐|有没有(?:适合|合适)|帮我选|转人工|投诉|报案|申请理赔|理赔(?:流程|进度|材料)")

# 1.定义节点

# 1.1.意图识别节点
async def route_node(state: InsuranceAgentState) -> Command[Intent]:
    previous_workflow = state.get("active_workflow", "")
    messages = state["messages"]
    query = messages[-1].text.strip()
    update = {
        "previous_workflow": previous_workflow,
        "product_resolution": None,
        "clause_traces": [],
        "clause_question": None,
        "selected_product_name": None,
    }

    pending = state.get("pending_clause")
    if pending and not OTHER_WORKFLOW.search(query):
        options = tuple(ProductMatch(**item) for item in pending["candidates"])
        if selected := select_pending_product(query, options):
            return Command(update={
                **update,
                "active_workflow": "clause_qa",
                "clause_question": pending["question"],
                "selected_product_name": selected.name,
            }, goto="clause_qa")

    if CLAUSE_SIGNAL.search(query) and not OTHER_WORKFLOW.search(query):
        return Command(update={
            **update, "active_workflow": "clause_qa", "clause_question": query,
        }, goto="clause_qa")

    previous_ai_message = find_previous_ai_message(messages)
    context = f"上一轮工作流：{previous_workflow} \n 上一轮AI回复的信息：{previous_ai_message}"
    result = await asyncio.to_thread(router.route, query, context)

    if isinstance(result, str):
        return Command(update={
            **update, "active_workflow": "chitchat", "messages": [AIMessage(content=result)],
            "pending_clause": None, "confirmed_product": None,
        }, goto=END)

    update["active_workflow"] = result.intent
    if result.intent == "clause_qa":
        update["clause_question"] = query
    else:
        update.update(pending_clause=None, confirmed_product=None)
    return Command(update=update, goto=result.intent)


def _product_reference(product: ProductMatch) -> dict:
    return {"id": product.id, "name": product.name, "status": product.status}


async def clause_qa_node(state: InsuranceAgentState, config: RunnableConfig, *, model):
    question = state.get("clause_question") or state["messages"][-1].text
    selected_name = state.get("selected_product_name")
    previous_product = state.get("confirmed_product")
    started = perf_counter()
    try:
        resolution = await resolve_product(selected_name or question)
        if (resolution.status == "not_found" and selected_name is None and previous_product
                and state.get("previous_workflow") == "clause_qa" and FOLLOW_UP.match(question)):
            resolution = await resolve_product(previous_product["name"])
    except Exception as error:
        logger.warning("产品目录查询失败", error=type(error).__name__)
        return {
            "messages": [AIMessage("暂时无法查询产品目录，请稍后再试。")],
            "product_resolution": {
                "status": "catalog_error",
                "candidate_ids": [],
                "elapsed_ms": (perf_counter() - started) * 1000,
            },
            "confirmed_product": None,
        }

    info = {
        "status": resolution.status,
        "candidate_ids": [product.id for product in resolution.products],
        "elapsed_ms": (perf_counter() - started) * 1000,
    }
    if resolution.status == "ambiguous":
        choices = [f"{index}. {product.name}" for index, product in enumerate(resolution.products, start=1)]
        return {
            "messages": [AIMessage("请确认您问的是哪款保险：\n\n" + "\n".join(choices))],
            "product_resolution": info,
            "pending_clause": {"question": question, "candidates": [
                _product_reference(product) for product in resolution.products
            ]},
            "confirmed_product": None,
        }
    if resolution.status != "resolved":
        return {
            "messages": [AIMessage("请提供保单上的产品名称和版本，我确认产品后再查询条款。")],
            "product_resolution": info, "pending_clause": None, "confirmed_product": None,
        }

    product = resolution.products[0]
    info["product_id"] = product.id
    if product.status != "active":
        info["status"] = "unavailable"
        return {
            "messages": [AIMessage(f"已定位「{product.name}」，当前无法核实该产品的适用条款。请以保单或保险公司提供的条款为准。")],
            "product_resolution": info, "pending_clause": None, "confirmed_product": None,
        }

    answer = await answer_clause(question, product.id, product.name, model=model)
    trace = {key: value for key, value in answer.trace.items() if key != "contexts"}
    if config.get("configurable", {}).get("evaluation_trace"):
        trace["contexts"] = answer.contexts
    return {
        "messages": [AIMessage(answer.text)],
        "product_resolution": info,
        "clause_traces": [trace],
        "pending_clause": None,
        "confirmed_product": _product_reference(product),
    }

def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    """查找本轮用户消息之前最近一条可展示的AI回复"""

    for message in reversed(messages[:-1]):
        # 跳过非AIMessage
        if not isinstance(message, AIMessage):
            continue
        # 跳过工具消息
        if message.tool_calls:
            continue
        # 如果是正常AIMessage，直接返回
        if message.text:
            return message.text
    # 如果是空消息
    return ""

# 1.2.保险方案推荐咨询节点
# def recommendation_node(state: InsuranceAgentState):
#     return {"messages": [AIMessage("保险方案推荐功能尚未完成~")]}

# 1.3.理赔咨询节点
def claim_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("理赔咨询功能尚未完成~")]}

# 1.4.闲聊节点
# def chitchat_node(state: InsuranceAgentState):
#     return {"messages": [AIMessage("哈哈，欢迎你来到安心保商城，今天聊点啥~")]}

# 1.5.人工
def human_handoff_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("你的请求已转人工，请耐心等待~~")]}

# 1.6.fallback
def fallback_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("无法识别您的意图，请再说一遍~~")]}

# 2.创建Graph，用Edge连接Node
async def init_insurance_agent(checkpointer):
    # 建造器
    builder = StateGraph(InsuranceAgentState)
    clause_model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    async def run_clause(state: InsuranceAgentState, config: RunnableConfig):
        async with pin_clause_versions():
            return await clause_qa_node(state, config, model=clause_model)

    recommend = await init_insurance_advisor()

    async def run_recommendation(state: InsuranceAgentState, config: RunnableConfig):
        async with pin_clause_versions():
            return await recommend(state, config)

    # 添加节点
    builder.add_node("route", route_node)
    builder.add_node("recommendation_plan", run_recommendation)
    builder.add_node("clause_qa", run_clause)
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("claim", claim_node)
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    # 添加Edge，连Node
    builder.add_edge(START, "route")
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("clause_qa", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)
    builder.add_edge("chitchat", END)

    # 编译Graph
    return builder.compile(checkpointer=checkpointer)
