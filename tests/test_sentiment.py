"""
Unit tests for Sentiment Analysis API and preprocessing utilities
Run with: pytest tests/ -v
"""

import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocess import clean_text, map_sst_label, map_yelp_label, _make_synthetic_data


# ── Preprocessing Tests ───────────────────────────────────────────────────────
class TestPreprocessing:
    def test_clean_text_removes_url(self):
        assert "http" not in clean_text("Visit https://example.com for more info")

    def test_clean_text_removes_html(self):
        assert "<b>" not in clean_text("Hello <b>world</b>")

    def test_clean_text_collapses_whitespace(self):
        result = clean_text("Too   many     spaces")
        assert "  " not in result

    def test_clean_text_strips_quotes(self):
        result = clean_text('"This is quoted"')
        assert not result.startswith('"')

    def test_map_sst_label_positive(self):
        assert map_sst_label(1) == "positive"

    def test_map_sst_label_negative(self):
        assert map_sst_label(0) == "negative"

    def test_map_yelp_label(self):
        assert map_yelp_label(0) == "negative"
        assert map_yelp_label(2) == "neutral"
        assert map_yelp_label(4) == "positive"

    def test_synthetic_data_shape(self):
        df = _make_synthetic_data(300)
        assert isinstance(df, pd.DataFrame)
        assert "text" in df.columns
        assert "label" in df.columns
        assert len(df) > 0

    def test_synthetic_data_labels(self):
        df = _make_synthetic_data(300)
        assert set(df["label"].unique()).issubset({"positive", "negative", "neutral"})


# ── API Tests (mocked model) ──────────────────────────────────────────────────
class TestAPI:
    @pytest.fixture(autouse=True)
    def setup(self):
        """Mock the model so tests don't need actual weights."""
        import torch
        import torch.nn.functional as F

        mock_model = MagicMock()
        mock_logits = torch.tensor([[0.1, 0.2, 0.7]])
        mock_output = MagicMock()
        mock_output.logits = mock_logits
        mock_model.return_value = mock_output

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids":      torch.zeros(1, 128, dtype=torch.long),
            "attention_mask": torch.ones(1, 128, dtype=torch.long),
        }

        with patch("src.api.model", mock_model), \
             patch("src.api.tokenizer", mock_tokenizer), \
             patch("src.api.device", torch.device("cpu")):
            from src.api import app
            self.client = TestClient(app)
            yield

    def test_health_endpoint(self):
        response = self.client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_root_endpoint(self):
        response = self.client.get("/")
        assert response.status_code == 200
        assert "Sentiment Analysis API" in response.json()["message"]

    def test_predict_returns_sentiment(self):
        response = self.client.post("/predict", json={"text": "This is a great product!"})
        assert response.status_code == 200
        data = response.json()
        assert "sentiment" in data
        assert data["sentiment"] in ("positive", "negative", "neutral")
        assert 0 <= data["confidence"] <= 1

    def test_predict_returns_scores(self):
        response = self.client.post("/predict", json={"text": "Average experience."})
        assert response.status_code == 200
        scores = response.json()["scores"]
        assert set(scores.keys()) == {"positive", "negative", "neutral"}
        total = sum(scores.values())
        assert abs(total - 1.0) < 0.01

    def test_predict_empty_text_fails(self):
        response = self.client.post("/predict", json={"text": ""})
        assert response.status_code == 422  # Validation error

    def test_batch_predict(self):
        response = self.client.post("/predict/batch", json={
            "texts": ["Great!", "Terrible!", "It's okay."]
        })
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 3
        assert "total_time_ms" in data
