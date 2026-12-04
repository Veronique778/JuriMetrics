import os
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.test import TestCase
from django.urls import reverse


class AiSummaryViewTests(TestCase):
    def test_missing_key_never_calls_openai(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), patch(
            "decisions.ai_views.requests.post"
        ) as openai_post:
            response = self.client.post(
                reverse("ai-summary"), {"q": "test query", "case_ids": ["1"]}
            )

        self.assertEqual(response.status_code, 503)
        self.assertContains(response, "OpenAI не підключений", status_code=503)
        openai_post.assert_not_called()

    def test_opt_in_sends_only_sanitized_official_source_excerpt(self):
        decision = SimpleNamespace(
            pk=1,
            source_url="https://od.reyestr.court.gov.ua/files/123",
            case_number="123/456/26",
            decision_date=date(2026, 1, 2),
            court_name="Demo court",
            full_text="raw court text",
            circumstances="",
        )
        api_response = MagicMock()
        api_response.json.return_value = {
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "Короткий огляд."}],
            }]
        }
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}),
            patch("decisions.ai_views.sanitize_public_text", return_value="[PERSON REDACTED] safe excerpt"),
            patch("decisions.ai_views.cache.add", return_value=True),
            patch("decisions.ai_views.CourtDecision.objects.select_related") as select_related,
            patch("decisions.ai_views.requests.post", return_value=api_response) as openai_post,
        ):
            select_related.return_value.filter.return_value.order_by.return_value = [decision]
            response = self.client.post(
                reverse("ai-summary"), {"q": "query", "case_ids": ["1"]}
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Короткий огляд.")
        sent = openai_post.call_args.kwargs["json"]
        self.assertFalse(sent["store"])
        self.assertIn("[PERSON REDACTED] safe excerpt", sent["input"])
        self.assertNotIn("raw court text", sent["input"])
