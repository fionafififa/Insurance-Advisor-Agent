import unittest

from app.modules.product.resolution import ProductMatch, match_products, select_pending_product


class ProductResolutionTest(unittest.TestCase):
    def setUp(self):
        self.catalog = (
            ProductMatch(3, "复星联合医联有盟重疾险", "active"),
            ProductMatch(4, "复星联合星相守2号长期医疗险（个人版）", "active"),
            ProductMatch(5, "复星联合星相守2号长期医疗险（转保版）", "inactive"),
            ProductMatch(6, "众安尊享e生百万医疗险2026版", "active"),
            ProductMatch(10, "太平洋小蜜蜂6号综合意外险", "active"),
            ProductMatch(11, "太平洋小蜜蜂6号玫瑰版综合意外险", "active"),
        )

    def test_short_names_and_explicit_variants_resolve(self):
        for text, expected_id in (
            ("纸质合同和电子保单不是同一天到，医联有盟的犹豫期从哪天算，有几天？", 3),
            ("星相守２号（个人版）是一张保单保20年吗？", 4),
            ("复星联合星相守2号转保版对应主条款保证续保几年？", 5),
            ("尊享Ｅ生 ２０２６是一年一续吗？", 6),
            ("买的是太平洋小蜜蜂6号标准版，我换工作了。", 10),
            ("小蜜蜂6号（玫瑰版）主条款怎么写？", 11),
        ):
            with self.subTest(text=text):
                result = match_products(text, self.catalog)
                self.assertEqual(result.status, "resolved")
                self.assertEqual(result.products[0].id, expected_id)

    def test_shared_alias_preserves_inactive_candidate(self):
        result = match_products("星相守2号怎么续保？", self.catalog)
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual([(p.id, p.status) for p in result.products], [(4, "active"), (5, "inactive")])
        self.assertEqual(match_products("小蜜蜂6号", self.catalog).products, self.catalog[-2:])

    def test_disjoint_mentions_remain_separate_candidates(self):
        result = match_products("星相守2号个人版和医联有盟有什么区别？", self.catalog)
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual([p.id for p in result.products], [3, 4])

    def test_numeric_suffix_and_bare_variant_are_not_product_names(self):
        for text in ("尊享e生20260是不是有等待期？", "个人版", "", "未知计划"):
            with self.subTest(text=text):
                result = match_products(text, self.catalog)
                self.assertEqual(result.status, "not_found")
                self.assertEqual(result.products, ())

    def test_pending_selection_is_limited_to_the_candidates(self):
        personal, transfer = self.catalog[1:3]
        self.assertEqual(select_pending_product("我买的是个人版。", (personal, transfer)), personal)
        self.assertEqual(select_pending_product("转保版", (personal, transfer)), transfer)
        self.assertIsNone(select_pending_product("个人版和转保版", (personal, transfer)))
        self.assertIsNone(select_pending_product("标准版", (personal, transfer)))
