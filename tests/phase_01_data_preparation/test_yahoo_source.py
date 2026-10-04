from __future__ import annotations

import unittest

from stock_predictor.phase_01_data_preparation.data.yahoo import _parse_chart_payload


class YahooSourceTests(unittest.TestCase):
    def test_parse_chart_payload_includes_adjusted_close(self) -> None:
        payload = {
            "chart": {
                "result": [
                    {
                        "timestamp": [1767225600],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [100.0],
                                    "high": [110.0],
                                    "low": [95.0],
                                    "close": [105.0],
                                    "volume": [1000],
                                }
                            ],
                            "adjclose": [{"adjclose": [104.5]}],
                        },
                    }
                ],
                "error": None,
            }
        }

        frame = _parse_chart_payload(payload, symbol="NVDA")

        self.assertEqual(frame.loc[0, "symbol"], "NVDA")
        self.assertEqual(frame.loc[0, "close"], 105.0)
        self.assertEqual(frame.loc[0, "adjusted_close"], 104.5)
        self.assertEqual(frame.loc[0, "amount"], 105000.0)


if __name__ == "__main__":
    unittest.main()
