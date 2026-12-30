"""Tests for the results section layout."""

import unittest

import gradio as gr

from acestep.ui.gradio.interfaces.result import create_results_section


class ResultsSectionTests(unittest.TestCase):
    """Verify the sample players match the initial batch size."""

    def _visible_players(self, **kwargs):
        """Build the section and return the players a user would see."""
        with gr.Blocks():
            section = create_results_section(None, **kwargs)
        row_5_8 = section["audio_row_5_8"].visible
        return [
            i for i in range(1, 9)
            if section[f"audio_col_{i}"].visible and (i <= 4 or row_5_8)
        ]

    def test_visible_players_match_initial_batch_size(self):
        """Every supported batch size should show exactly that many players."""
        for size in range(1, 9):
            with self.subTest(size=size):
                self.assertEqual(
                    self._visible_players(initial_batch_size=size), list(range(1, size + 1))
                )

    def test_first_player_stays_visible_for_invalid_sizes(self):
        """Sizes below 1 should still show the first player."""
        for size in (0, -3):
            with self.subTest(size=size):
                self.assertEqual(self._visible_players(initial_batch_size=size), [1])

    def test_two_players_by_default(self):
        """Without an initial batch size the section should show two players."""
        self.assertEqual(self._visible_players(), [1, 2])


if __name__ == "__main__":
    unittest.main()
