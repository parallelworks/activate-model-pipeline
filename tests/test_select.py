"""Heretic trial selection rule and export settings (scripts/04_abliterate.py)."""
import unittest

import _paths

abl = _paths.load_script("04_abliterate.py")


def row(trial, refusals, kl):
    return {"trial": trial, "scores": {"Refusals": refusals, "KL divergence": kl}}


# sorted the way Heretic sorts its Pareto front: refusal rate, then KL divergence
FRONT = [row(18, 0.0, 3.17), row(15, 0.07, 1.98), row(21, 0.11, 0.85), row(16, 0.32, 0.19)]


class Choose(unittest.TestCase):
    def pick(self, ceiling, rows=FRONT):
        return abl.choose(rows, ceiling, "Refusals", "KL divergence")

    def test_lowest_kl_under_the_ceiling(self):
        chosen, met = self.pick(0.10)
        self.assertEqual((chosen["trial"], met), (15, True))

    def test_ceiling_is_inclusive(self):
        self.assertEqual(self.pick(0.11)[0]["trial"], 21)

    def test_looser_ceiling_picks_a_smaller_edit(self):
        self.assertEqual(self.pick(0.5)[0]["trial"], 16)

    def test_no_trial_under_the_ceiling_falls_back_to_lowest_refusal_rate(self):
        chosen, met = self.pick(0.05, FRONT[1:])
        self.assertEqual((chosen["trial"], met), (15, False))

    def test_a_count_in_place_of_a_rate_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pick(0.1, [row(1, 7, 1.0)])


class ChooseAfterGateRejections(unittest.TestCase):
    """The gate turns down a trial, and selection moves to the next smaller edit."""

    def pick(self, ceiling, rejected, rows=FRONT):
        return abl.choose(rows, ceiling, "Refusals", "KL divergence", rejected)

    def test_a_rejected_trial_is_not_chosen_again(self):
        chosen, met = self.pick(0.10, [15])
        self.assertEqual((chosen["trial"], met), (21, False))

    def test_larger_edits_than_a_rejected_trial_are_ruled_out(self):
        # trial 18 meets the ceiling but is a larger edit than the rejected trial 15
        self.assertNotEqual(self.pick(0.10, [15])[0]["trial"], 18)

    def test_the_walk_visits_each_smaller_edit_in_turn(self):
        rejected, order = [], []
        while True:
            chosen, _ = self.pick(0.10, rejected)
            if chosen is None:
                break
            order.append(chosen["trial"])
            rejected.append(chosen["trial"])
        self.assertEqual(order, [15, 21, 16])

    def test_a_smaller_edit_under_the_ceiling_still_counts_as_meeting_it(self):
        chosen, met = self.pick(0.5, [21])
        self.assertEqual((chosen["trial"], met), (16, True))

    def test_nothing_is_left_after_the_smallest_edit_is_rejected(self):
        self.assertEqual(self.pick(0.10, [16]), (None, False))

    def test_an_unknown_rejected_trial_changes_nothing(self):
        self.assertEqual(self.pick(0.10, [99])[0]["trial"], 15)


class ExportSettings(unittest.TestCase):
    STORED = {"model": "models/x/stock", "n_trials": 40, "trial_index": 0, "model_action": "", "export_strategy": None}

    def test_export_choices_replace_the_stored_ones(self):
        out = abl.export_settings(self.STORED, 2)
        self.assertEqual((out["trial_index"], out["model_action"], out["export_strategy"]), (2, "save", "merge"))
        self.assertEqual((out["model"], out["n_trials"]), ("models/x/stock", 40))
        self.assertEqual(self.STORED["trial_index"], 0)

    def test_the_adapter_strategy_is_stored_for_a_stream_merge(self):
        out = abl.export_settings(self.STORED, 3, "adapter")
        self.assertEqual((out["trial_index"], out["model_action"], out["export_strategy"]), (3, "save", "adapter"))

    def test_merge_method_defaults_to_the_tool_and_rejects_other_values(self):
        self.assertEqual((abl.merge_method({}), abl.merge_method({"merge_method": "stream"})), ("tool", "stream"))
        with self.assertRaises(SystemExit):
            abl.merge_method({"merge_method": "streaming"})

    def test_a_changed_checkpoint_format_is_reported(self):
        stored = {k: v for k, v in self.STORED.items() if k != "model_action"}
        with self.assertRaises(KeyError):
            abl.export_settings(stored, 2)


if __name__ == "__main__":
    unittest.main()
