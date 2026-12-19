import unittest

from wikitq_eval import exact_match_enhanced, extract_predicted_answer


class WikiTQDecimalTest(unittest.TestCase):
    def test_decimal_is_not_a_sentence_boundary(self):
        for response in ("Answer: 3.14", "Answer: 3.14. More text", "**Answer:** 3.14\n"):
            with self.subTest(response=response):
                prediction = extract_predicted_answer(response)
                self.assertEqual(exact_match_enhanced(prediction, "3.14"), 1)
                self.assertEqual(exact_match_enhanced(prediction, "3"), 0)

    def test_tagged_fraction_keeps_leading_point(self):
        prediction = extract_predicted_answer("<Answer>.75.</Answer>")
        self.assertEqual(exact_match_enhanced(prediction, "0.75"), 1)
        self.assertEqual(exact_match_enhanced(prediction, "75"), 0)

    def test_sentence_period_still_ends_answer(self):
        self.assertEqual(extract_predicted_answer("Answer: Paris. Explanation follows."), "Paris")
