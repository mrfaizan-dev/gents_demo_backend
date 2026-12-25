"""Smoke tests for the deterministic GENTS catalogue and company knowledge tools.

Run from the backend directory with: python -m unittest discover -s tests
"""

import json
import unittest

from tools.product_lookup_tool import search_gents_products
from tools.rag_tool import retrieve_company_knowledge
from tools.rewards_calculate_tool import calculate_gents_rewards


class GentsKnowledgeTests(unittest.TestCase):
    def test_five_step_ritual_returns_all_five_steps(self):
        result = retrieve_company_knowledge("Explain the five-step traditional GENTS shaving routine")
        for step in ("Soften", "Lather", "Shave", "Rinse", "Finish"):
            self.assertIn(step, result)

    def test_shipping_fee_does_not_invent_standard_rate(self):
        result = retrieve_company_knowledge("What is the shipping fee?")
        self.assertIn("over $20", result)
        self.assertIn("does not state the standard shipping fee", result)

    def test_returns_policy_is_retrieved(self):
        result = retrieve_company_knowledge("What is the return policy?")
        self.assertIn("30 days", result)
        self.assertIn("25%", result)
        self.assertIn("Dovo razors cannot be returned", result)


class GentsProductTests(unittest.TestCase):
    def test_beard_search_does_not_return_shaving_kits(self):
        result = json.loads(search_gents_products.invoke({"product_type": "beard kit", "limit": 8}))
        self.assertGreater(result["count"], 0)
        self.assertTrue(all(product["category"] == "beard_kit" for product in result["products"]))

    def test_budget_is_respected_and_variants_are_included(self):
        result = json.loads(search_gents_products.invoke({"product_type": "razor", "max_price_usd": 50, "limit": 8}))
        self.assertTrue(all(product["price_usd"] <= 50 for product in result["products"]))
        self.assertTrue(all("variants" in product for product in result["products"]))

    def test_empty_search_is_rejected(self):
        result = json.loads(search_gents_products.invoke({"product_type": "", "limit": 4}))
        self.assertEqual(result["count"], 0)
        self.assertIn("error", result)


class GentsRewardsTests(unittest.TestCase):
    def test_country_is_not_assumed(self):
        result = calculate_gents_rewards.invoke({"subtotal_usd": 65})
        self.assertIn("Please confirm", result)

    def test_us_rewards_thresholds(self):
        result = calculate_gents_rewards.invoke({"subtotal_usd": 65, "is_us_order": True})
        self.assertIn("Free US shipping", result)
        self.assertIn("25% off the order", result)
        self.assertIn("Free travel bag", result)
        self.assertNotIn("Free GENTS watch", result)


if __name__ == "__main__":
    unittest.main()
