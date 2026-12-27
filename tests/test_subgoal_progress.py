"""Regression coverage for sequential goals across reused episodes."""

import unittest
from unittest.mock import patch

from libero.libero.envs import TASK_MAPPING


class TestSubgoalProgress(unittest.TestCase):
    def test_overshoot_ends_at_episode_reset(self):
        # Exercise the real sequence evaluator without constructing a simulator.
        env = object.__new__(TASK_MAPPING["libero_kitchen_tabletop_manipulation"])
        env._overshot = False
        env.parsed_problem = {
            "goal_state": [["sequence", ["and", ["on", "bowl", "plate"]]]]
        }

        def hold(on_plate, frames):
            with patch.object(env, "_eval_predicate", return_value=on_plate):
                return [env._check_success(inc=True) for _ in range(frames)]

        env.reset_subgoal_progress()
        self.assertFalse(any(hold(False, 20)))
        self.assertTrue(hold(True, 10)[-1])

        # Losing the final goal for too long invalidates the rest of this episode.
        hold(False, 10)
        self.assertFalse(any(hold(True, 10)))

        env.reset_subgoal_progress()
        self.assertEqual(env._satisfied_subgoals, [])
        self.assertFalse(any(hold(False, 20)))
        self.assertTrue(hold(True, 10)[-1])
        self.assertEqual(len(env._satisfied_subgoals), 1)
