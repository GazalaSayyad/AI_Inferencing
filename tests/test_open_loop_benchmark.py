import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from open_loop_benchmark import (
    completion_endpoint,
    parse_stream_event,
    percentile,
)


class TestOpenLoopBenchmark(unittest.TestCase):
    def test_requests_are_pinned_to_loopback_inference_endpoint(self):
        self.assertEqual(
            completion_endpoint(),
            "http://127.0.0.1:8000/v1/chat/completions",
        )

    def test_stream_usage_and_delta_are_parsed(self):
        content, completion_tokens = parse_stream_event(
            '{"choices":[{"delta":{"content":"hello"}}],'
            '"usage":{"completion_tokens":3}}'
        )
        self.assertEqual(content, "hello")
        self.assertEqual(completion_tokens, 3)

    def test_usage_only_stream_event_is_supported(self):
        content, completion_tokens = parse_stream_event(
            '{"choices":[],"usage":{"completion_tokens":4}}'
        )
        self.assertIsNone(content)
        self.assertEqual(completion_tokens, 4)

    def test_percentile_is_missing_when_there_are_no_samples(self):
        self.assertIsNone(percentile([], 0.95))


if __name__ == "__main__":
    unittest.main()
