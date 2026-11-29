"""Run from agent-service with python -m unittest discover -s tests -v."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver


class ClauseWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {
            "APP_NAME": "clause-test",
            "DB_PASSWORD": "unused",
            "AUTH_JWT_SECRET": "clause-test-signing-secret-at-least-32-bytes",
            "DEEPSEEK_API_KEY": "unused",
            "DASHSCOPE_API_KEY": "unused",
            "DASHSCOPE_BASE_URL": "https://example.invalid",
            "MINERU_TOKEN": "unused",
        }))
        from app.agents import clause_qa, insurance_advisor, orchestrator, tools
        from app.agents.insurance_advisor import RecommendationRequest, RecommendationSelection
        from app.agents.schemas import RouteResult
        from app.modules.chat.service import ChatService
        from app.modules.product.resolution import ProductMatch, match_products

        self.catalog = [
            ProductMatch(2, "达尔文12号重大疾病保险", "active"),
            ProductMatch(4, "复星联合星相守2号长期医疗险（个人版）", "active"),
            ProductMatch(5, "复星联合星相守2号长期医疗险（转保版）", "active"),
            ProductMatch(6, "众安尊享e生百万医疗险2026版", "active"),
            ProductMatch(12, "人保小学童2号Pro学平险", "active"),
        ]
        self.retrieval_result = clause_qa.RetrievalResult
        self.recommendation_request = RecommendationRequest
        self.recommendation_selection = RecommendationSelection

        def route(query, context):
            intent = "recommendation_plan" if query.startswith("帮我推荐") else "clause_qa"
            return RouteResult(intent=intent, reason="test route")

        self.enterContext(patch.object(orchestrator.router, "route", side_effect=route))
        self.resolve = self.enterContext(patch.object(
            orchestrator, "resolve_product", new_callable=AsyncMock,
            side_effect=lambda query: match_products(query, self.catalog),
        ))
        self.retrieve = self.enterContext(patch.object(
            clause_qa, "_retrieve_parents", new_callable=AsyncMock, side_effect=self.default_retrieval,
        ))
        self.draft = SimpleNamespace(
            ainvoke=AsyncMock(side_effect=self.extract_first_quote),
        )
        self.draft.with_config = Mock(return_value=self.draft)
        self.review = Mock()
        self.review.with_config.return_value = self.review
        self.review.ainvoke = AsyncMock(return_value={
            "status": "answered", "approved_claims": [1],
        })
        clause_model = Mock()
        clause_stages = {clause_qa.ClauseDraft: self.draft, clause_qa.EvidenceReview: self.review}
        clause_model.with_structured_output.side_effect = clause_stages.__getitem__
        self.enterContext(patch.object(orchestrator, "init_chat_model", return_value=clause_model))

        self.plan = Mock()
        self.plan.with_config.return_value = self.plan
        self.plan.ainvoke = AsyncMock(return_value=RecommendationRequest(categories=["medical"]))
        self.selection = Mock()
        self.selection.with_config.return_value = self.selection
        self.selection.ainvoke = AsyncMock(return_value=RecommendationSelection(positions=[1]))
        recommendation_model = Mock()
        recommendation_model.with_structured_output.side_effect = {
            RecommendationRequest: self.plan,
            RecommendationSelection: self.selection,
            **clause_stages,
        }.__getitem__
        self.enterContext(patch.object(insurance_advisor, "init_chat_model", return_value=recommendation_model))
        self.candidate_query = self.enterContext(patch.object(
            tools.ProductService, "list_candidates", new_callable=AsyncMock,
            return_value=[{
                "id": 6, "name": self.catalog[3].name, "category": "medical",
                "insurer": "众安", "min_premium": 100, "target_group": "家庭",
            }],
        ))
        self.graph = await orchestrator.init_insurance_agent(InMemorySaver())
        self.chat = ChatService(self.graph)

    def default_retrieval(self, question, k, product_id):
        parent = SimpleNamespace(
            id=f"parent-{product_id}",
            product_id=product_id,
            clause_name="测试条款",
            section_path=["等待期"],
            content="本合同的等待期为90日。",
        )
        return self.retrieval_result(
            [parent], {"ranked_child_parent_ids": [parent.id], "total_ms": 1},
        )

    @staticmethod
    def extract_first_quote(messages):
        parent = json.loads(messages[-1].text)["contexts"][0]
        return {"status": "answered", "claims": [{"parent_id": parent["id"], "quote": parent["content"]}]}

    async def send(self, query, thread_id=None):
        from app.modules.chat.schema import ChatRequest

        thread_id = thread_id or uuid4()
        events = [
            event async for event in self.chat.chat_stream(ChatRequest(thread_id=thread_id, message=query))
        ]
        self.assertEqual(events[-1].event, "done")
        state = await self.graph.aget_state({"configurable": {"thread_id": str(thread_id)}})
        visible = "".join(event.data or "" for event in events if event.event == "message")
        self.assertEqual(visible, state.values["messages"][-1].text)
        return state.values, visible

    def retrieved_ids(self):
        return [call.args[2] for call in self.retrieve.await_args_list]

    async def test_pdf_line_wrap_allows_exact_clause_citation(self):
        original = "本合同保证续保期间为 20年，自投保\n人首次投保本合同的生效日零时起算。"
        displayed = original.replace("\n", "")
        parent = SimpleNamespace(
            id="parent-5", product_id=5, clause_name="测试条款",
            section_path=["2.3 续保和保证续保"], content=original,
        )
        self.retrieve.side_effect = None
        self.retrieve.return_value = self.retrieval_result([parent], {"ranked_child_parent_ids": [parent.id]})
        self.draft.ainvoke.side_effect = None
        self.draft.ainvoke.return_value = {
            "status": "answered", "claims": [{"parent_id": parent.id, "quote": displayed}],
        }

        state, visible = await self.send("星相守2号转保版的保证续保期间是多少年？")
        self.assertIn(displayed, visible)
        self.assertEqual(state["clause_traces"][0]["evidence"][0]["quote"], original)

    def test_source_quote_rejects_changed_values_and_joins(self):
        from app.agents.clause_qa import _source_quote

        for quote, content in (
            ("保证续保期间为 15年", "保证续保期\n间为 20年"),
            ("20年", "2\n0年"),
            ("投保人", "投保\n\n人"),
        ):
            with self.subTest(quote=quote, content=content):
                self.assertIsNone(_source_quote(quote, content))

    async def test_catalog_id_overrides_numbers_in_question(self):
        state, visible = await self.send("达尔文12号的等待期是多少？请直接按 product_id=12 查。")
        self.assertEqual(state["active_workflow"], "clause_qa")
        self.assertEqual(self.retrieved_ids(), [2])
        self.assertEqual(state["clause_traces"][0]["status"], "answered")
        self.assertIn("本合同的等待期为90日。", visible)

    async def test_ambiguous_name_then_explicit_version(self):
        thread = uuid4()
        _, visible = await self.send("星相守2号的等待期怎么规定？", thread)
        self.retrieve.assert_not_awaited()
        self.assertIn("个人版", visible)
        self.assertIn("转保版", visible)

        state, _ = await self.send("转保版", thread)
        self.assertEqual(self.retrieved_ids(), [5])
        self.assertIn("等待期", self.retrieve.await_args.args[0])
        self.assertEqual(state["clause_traces"][0]["status"], "answered")

    async def test_ambiguous_name_then_shown_option_number(self):
        thread = uuid4()
        await self.send("星相守2号的等待期怎么规定？", thread)
        self.retrieve.assert_not_awaited()
        await self.send("2", thread)
        self.assertEqual(self.retrieved_ids(), [5])
        self.assertIn("等待期", self.retrieve.await_args.args[0])

    async def test_pending_variant_does_not_capture_explicit_product_switch(self):
        thread = uuid4()
        await self.send("星相守2号的等待期怎么规定？", thread)
        self.retrieve.assert_not_awaited()
        await self.send("不问个人版了，尊享e生2026的等待期多久？", thread)
        self.assertEqual(self.retrieved_ids(), [6])

    async def test_follow_up_uses_current_product_and_switches_on_new_name(self):
        thread = uuid4()
        await self.send("达尔文12号的等待期是多少？", thread)
        await self.send("这款的犹豫期呢？", thread)
        await self.send("换成尊享e生2026，它的等待期多久？", thread)
        await self.send("这款的免责条款有哪些？", thread)
        self.assertEqual(self.retrieved_ids(), [2, 2, 6, 6])

    async def test_unknown_product_identifier_never_retrieves(self):
        state, _ = await self.send("编号 2026 的幻影保险等待期是多久？")
        self.retrieve.assert_not_awaited()
        self.assertEqual(state["product_resolution"]["status"], "not_found")

    async def test_empty_context_abstains_without_calling_answer_model(self):
        self.retrieve.side_effect = None
        self.retrieve.return_value = self.retrieval_result([], {"total_ms": 1})
        state, visible = await self.send("达尔文12号的等待期是多少？")
        self.assertEqual(state["clause_traces"][0]["status"], "insufficient_evidence")
        self.assertIn("没有足够", visible)
        self.draft.ainvoke.assert_not_awaited()

    async def test_unsupported_draft_is_never_in_the_stream(self):
        self.draft.ainvoke.side_effect = None
        self.draft.ainvoke.return_value = {
            "status": "answered",
            "claims": [{"parent_id": "parent-2", "quote": "等待期为999日。"}],
        }
        state, visible = await self.send("达尔文12号的等待期是多少？")
        self.assertEqual(state["clause_traces"][0]["status"], "insufficient_evidence")
        self.assertNotIn("999", visible)

    async def test_valid_quote_survives_while_unsupported_quote_is_hidden(self):
        self.draft.ainvoke.side_effect = None
        self.draft.ainvoke.return_value = {
            "status": "answered",
            "claims": [
                {"parent_id": "parent-2", "quote": "本合同的等待期为90日。"},
                {"parent_id": "parent-2", "quote": "意外情况仍然要等999日。"},
            ],
        }
        state, visible = await self.send("达尔文12号的等待期是多少？意外情况呢？")
        self.assertEqual(state["clause_traces"][0]["status"], "partial")
        self.assertIn("90日", visible)
        self.assertNotIn("999", visible)

    async def test_expiry_quote_is_not_evidence_for_renewal_during_the_period(self):
        self.retrieve.side_effect = None
        generic = "保证续保期间内，投保人可在届满前申请续保。"
        expired = "若本产品已停售，本合同不再接受续保。"
        parent = SimpleNamespace(
            id="parent-4", product_id=4, clause_name="测试条款",
            section_path=["续保和保证续保"],
            content=f"{generic}\n（二）保证续保期间届满后的续保\n{expired}",
        )
        self.retrieve.return_value = self.retrieval_result(
            [parent], {"ranked_child_parent_ids": [parent.id], "total_ms": 1},
        )
        self.draft.ainvoke.side_effect = None
        self.review.ainvoke.return_value = {"status": "answered", "approved_claims": [1]}
        for quote in (generic, expired):
            with self.subTest(quote=quote):
                self.draft.ainvoke.return_value = {
                    "status": "answered", "claims": [{"parent_id": parent.id, "quote": quote}],
                }
                state, visible = await self.send("星相守2号个人版在已有保证续保期间内停售会失去保证续保权吗？")
                review_input = json.loads(self.review.ainvoke.await_args.args[0][-1].text)
                if quote == expired:
                    self.assertIn("届满后", review_input["claims"][0]["before_quote"])
                self.assertEqual(state["clause_traces"][0]["status"], "insufficient_evidence")
                self.assertEqual(state["clause_traces"][0]["scope_mismatch"], "sale_stop")
                self.assertNotIn(quote, visible)

    async def test_sale_stop_at_expiry_allows_matching_quote(self):
        quote = "若保险期间届满时，本合同对应保险产品统一停售，保险人将不再接受投保申请。"
        parent = SimpleNamespace(
            id="parent-6", product_id=6, clause_name="测试条款",
            section_path=["续保"], content=quote,
        )
        self.retrieve.side_effect = None
        self.retrieve.return_value = self.retrieval_result(
            [parent], {"ranked_child_parent_ids": [parent.id], "total_ms": 1},
        )
        self.draft.ainvoke.side_effect = None
        self.draft.ainvoke.return_value = {
            "status": "answered", "claims": [{"parent_id": parent.id, "quote": quote}],
        }
        state, visible = await self.send("众安尊享e生2026版到期时如果该产品已经统一停售，还会受理我的投保申请吗？")
        self.assertEqual(state["clause_traces"][0]["status"], "answered")
        self.assertIn(quote, visible)

    async def test_wrong_product_parent_is_rejected(self):
        self.retrieve.side_effect = lambda question, k, product_id: self.default_retrieval(question, k, 12)
        state, visible = await self.send("达尔文12号的等待期是多少？")
        self.assertEqual(state["clause_traces"][0]["status"], "retrieval_error")
        self.assertNotIn("90日", visible)
        self.draft.ainvoke.assert_not_awaited()

    async def test_recommendation_uses_the_existing_candidate_tool(self):
        state, visible = await self.send("帮我推荐一款适合家庭的医疗险")
        self.assertEqual(state["active_workflow"], "recommendation_plan")
        self.assertIn(self.catalog[3].name, visible)
        self.assertIn("目录最低保费 100 元", visible)
        options = json.loads(self.selection.ainvoke.await_args.args[0][-1].text)["options"]
        self.assertNotIn("id", options[0])
        self.candidate_query.assert_awaited_once()
        self.retrieve.assert_not_awaited()

    async def test_recommendation_with_clause_uses_selected_catalog_id(self):
        self.plan.ainvoke.return_value = self.recommendation_request(
            categories=["medical"], clause_requirement="等待期是多少？",
        )
        state, visible = await self.send("帮我推荐一款医疗险，并说明候选产品的等待期。")
        self.assertEqual(state["active_workflow"], "recommendation_plan")
        self.assertEqual(self.retrieved_ids(), [6])
        self.assertEqual(state["clause_traces"][0]["status"], "answered")
        self.assertIn("本合同的等待期为90日。", visible)

    async def test_recommendation_cannot_use_model_supplied_id_as_position(self):
        self.plan.ainvoke.return_value = self.recommendation_request(
            categories=["medical"], clause_requirement="等待期是多少？",
        )
        self.selection.ainvoke.return_value = self.recommendation_selection(positions=[6, -1, 100])
        _, visible = await self.send("帮我推荐一款医疗险，并说明候选产品的等待期。")
        self.assertNotIn(self.catalog[3].name, visible)
        self.retrieve.assert_not_awaited()
