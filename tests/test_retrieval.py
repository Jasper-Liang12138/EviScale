import unittest


class WeightedRetrieverConfigurationTests(unittest.TestCase):
    def test_disabled_channels_are_omitted_and_enabled_weights_are_normalized(self):
        from eviscale.retrieval import RetrievalChannel, WeightedRetriever

        retriever = WeightedRetriever(
            channels=(
                RetrievalChannel("semantic", 3.0, lambda query, item: 1.0),
                RetrievalChannel("visual", 1.0, lambda query, item: 1.0),
                RetrievalChannel(
                    "disabled",
                    100.0,
                    lambda query, item: (_ for _ in ()).throw(AssertionError("called")),
                    enabled=False,
                ),
            )
        )

        self.assertEqual(
            retriever.normalized_weights,
            {"semantic": 0.75, "visual": 0.25},
        )
        result = retriever.retrieve("query", ["item"])[0]
        self.assertEqual(result.channel_scores, {"semantic": 1.0, "visual": 1.0})

    def test_enabled_zero_weight_channel_is_excluded_without_running_scorer(self):
        from eviscale.retrieval import RetrievalChannel, WeightedRetriever

        def fail_if_called(query, item):
            raise AssertionError("zero-weight scorer was called")

        retriever = WeightedRetriever(
            channels=(
                RetrievalChannel("semantic", 1.0, lambda query, item: 0.5),
                RetrievalChannel("zero", 0.0, fail_if_called),
            )
        )

        self.assertEqual(retriever.normalized_weights, {"semantic": 1.0})
        result = retriever.retrieve("query", ["item"])[0]
        self.assertEqual(result.channel_scores, {"semantic": 0.5})

    def test_finite_huge_weights_are_normalized_without_overflow(self):
        from eviscale.retrieval import RetrievalChannel, WeightedRetriever

        retriever = WeightedRetriever(
            channels=(
                RetrievalChannel("semantic", 1e308, lambda query, item: 1.0),
                RetrievalChannel("visual", 1e308, lambda query, item: 0.0),
            )
        )

        self.assertEqual(
            retriever.normalized_weights,
            {"semantic": 0.5, "visual": 0.5},
        )
        self.assertEqual(retriever.retrieve("query", ["item"])[0].score, 0.5)

    def test_non_finite_aggregate_score_is_rejected(self):
        from eviscale.retrieval import RetrievalChannel, WeightedRetriever

        retriever = WeightedRetriever(
            channels=(
                RetrievalChannel("semantic", 1.0, lambda query, item: 1.0),
            )
        )
        retriever._normalized_weights["semantic"] = float("inf")

        with self.assertRaisesRegex(ValueError, "aggregate score must be finite"):
            retriever.retrieve("query", ["item"])


class WeightedRetrieverRankingTests(unittest.TestCase):
    def test_retrieve_combines_scores_and_keeps_input_order_for_ties(self):
        from eviscale.retrieval import RetrievalChannel, WeightedRetriever

        semantic = {"first": 0.8, "second": 0.8, "third": 0.4}
        visual = {"first": 0.2, "second": 0.2, "third": 1.0}
        retriever = WeightedRetriever(
            channels=(
                RetrievalChannel("semantic", 1.0, lambda query, item: semantic[item]),
                RetrievalChannel("visual", 1.0, lambda query, item: visual[item]),
            )
        )

        first_run = retriever.retrieve("query", ["first", "second", "third"])
        second_run = retriever.retrieve("query", ["first", "second", "third"])

        self.assertEqual([result.item for result in first_run], ["third", "first", "second"])
        self.assertEqual([result.rank for result in first_run], [1, 2, 3])
        self.assertEqual(first_run[0].score, 0.7)
        self.assertEqual(
            first_run[0].channel_scores,
            {"semantic": 0.4, "visual": 1.0},
        )
        self.assertEqual(first_run, second_run)
        self.assertEqual(
            [result.item for result in retriever.retrieve("query", ["first", "second", "third"], limit=2)],
            ["third", "first"],
        )


if __name__ == "__main__":
    unittest.main()
