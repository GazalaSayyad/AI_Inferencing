import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from open_loop_benchmark import parse_stream_event, percentile, validate_base_url


class TestOpenLoopBenchmark(unittest.TestCase):
    def test_loopback_endpoint_is_allowed_by_default(self):
        self.assertEqual(
            validate_base_url("http://localhost:8000/v1/"),
            "http://localhost:8000/v1",
        )

    def test_remote_endpoint_requires_explicit_host_allowlist(self):
        with self.assertRaises(ValueError):
            validate_base_url("https://inference.example/v1")
        self.assertEqual(
            validate_base_url(
                "https://inference.example/v1/",
                {"inference.example"},
            ),
            "https://inference.example/v1",
        )

    def test_rejects_non_http_urls_credentials_and_query_strings(self):
        invalid_urls = (
            "file:///etc/passwd",
            "http://user:password@localhost:8000/v1",
            "http://localhost:8000/v1?redirect=example",
        )
        for url in invalid_urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_base_url(url)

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
