"""Regression tests for GENTS direct greeting and product search routing."""
import unittest
from agent import _extract_product_request, _is_simple_greeting
from tools.product_lookup_tool import search_products_catalog


class DirectRoutingTests(unittest.TestCase):
    def test_greeting_does_not_need_llm(self):
        self.assertTrue(_is_simple_greeting("hi"))
        self.assertTrue(_is_simple_greeting("hello"))

    def test_one_razor_request_is_quantity_not_budget(self):
        self.assertEqual(_extract_product_request("koi ache razors do 1"), ("razor", 1, None))

    def test_seven_shaving_kits_request(self):
        self.assertEqual(_extract_product_request("koi achi shaving kits do 7 products", "t1"), ("shaving kit", 7, None))

    def test_more_products_followup_keeps_previous_category(self):
        from agent import _recent_product_searches, _product_search_lock
        with _product_search_lock:
            _recent_product_searches["t2"] = "shaving kit"
        self.assertEqual(_extract_product_request("chalo jitne de sakte ho roducts utne hi doo", "t2"), ("shaving kit", 8, None))

    def test_razor_search_only_returns_standalone_razors(self):
        result = search_products_catalog("razor", limit=8)
        self.assertGreaterEqual(result["count"], 1)
        self.assertTrue(all(item["is_standalone_razor"] for item in result["products"]))

    def test_shaving_kit_search_respects_requested_count(self):
        result = search_products_catalog("shaving kit", limit=7)
        self.assertEqual(result["count"], 7)
        self.assertTrue(all(item["category"] in {"shaving_kit", "travel_shaving_kit"} for item in result["products"]))


if __name__ == "__main__":
    unittest.main()
