import unittest
from dataclasses import replace

from experiments.metrics import compute_recovery_metrics
from experiments.run_controlled_sweeps import (
    build_controlled_scenarios,
    default_baseline_scenario,
    simulate_scenario,
)
from experiments.stats import compare_two_binary_groups


class ExperimentPipelineTest(unittest.TestCase):
    def test_build_controlled_scenarios_has_expected_count(self):
        scenarios = build_controlled_scenarios(default_baseline_scenario())
        self.assertEqual(len(scenarios), 20)

    def test_recovery_metrics_use_last_shock_as_reference(self):
        prices = [100.0] * 20 + [96.0, 96.0, 97.0, 98.0, 100.0, 100.5, 99.5, 100.2, 99.8, 100.1]
        metrics = compute_recovery_metrics(
            prices=prices,
            start_it=10,
            step=10,
            n_shocks=2,
            baseline_window=5,
            tolerance=0.02,
            hold_period=3,
        )

        self.assertTrue(metrics["recovered_flag"])
        self.assertEqual(metrics["last_shock_it"], 20)
        self.assertEqual(metrics["recovery_time_last_shock"], 3)

    def test_small_simulation_produces_run_level_metrics(self):
        scenario = replace(
            default_baseline_scenario(n_agents_total=12, n_iter=80, liquidity_volume=5.0),
            start_it=20,
            step=10,
            n_shocks=3,
            width=3,
            cash_change=-50.0,
            baseline_window=10,
            post_window=10,
            n_market_makers=1,
        )
        sim = simulate_scenario(scenario, seed=1)

        self.assertEqual(len(sim.info.prices), 80)
        self.assertEqual(sim.info.fixed_volume_spreads[-1]["volume"], 5.0)

    def test_binary_group_comparison_uses_fisher_for_small_counts(self):
        result = compare_two_binary_groups([1, 1, 0], [0, 0, 0])
        self.assertEqual(result["test_name"], "fisher_exact")
        self.assertGreater(result["odds_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
