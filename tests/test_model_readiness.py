
import asyncio
import os
import unittest
from unittest.mock import MagicMock, patch

import app
from fastapi import HTTPException


class ModelLoadingTests(unittest.TestCase):
    """Test model loading and trained-weight readiness."""

    def setUp(self):
        self.cnn_mock = MagicMock()
        self.rnn_mocks = {
            "RNN": MagicMock(),
            "LSTM": MagicMock(),
            "GRU": MagicMock(),
        }

    def run_loader(self, missing=(), corrupted=()):
        """Run the loader with simulated files and mocked models."""

        missing = set(missing)
        corrupted = set(corrupted)

        def file_exists(path):
            filename = os.path.basename(path)
            if filename in missing:
                return False
            return filename != "scaler_bounds.npy"

        def load_weights(path, **kwargs):
            filename = os.path.basename(path)

            if filename in corrupted:
                raise RuntimeError("Simulated corrupted weights")

            return {"mock_weights": True}

        with (
            patch.object(app.os.path, "exists", side_effect=file_exists),
            patch.object(app.torch, "load", side_effect=load_weights),
            patch.object(
                app,
                "MedicalVisionCNN",
                return_value=self.cnn_mock
            ),
            patch.object(
                app,
                "MarketForecasterRNN",
                side_effect=lambda cell_type: self.rnn_mocks[cell_type]
            ),
        ):
            app.load_cached_models()

    def test_all_model_weights_load_successfully(self):
        self.run_loader()

        self.assertTrue(app.cnn_model_loaded)

        for cell_type in ("RNN", "LSTM", "GRU"):
            self.assertTrue(app.rnn_models_loaded[cell_type])

        self.assertTrue(app.models_ready)

    def test_missing_cnn_weights(self):
        self.run_loader(missing={"cnn_weights.pth"})

        self.assertFalse(app.cnn_model_loaded)
        self.assertFalse(app.models_ready)

    def test_missing_rnn_weights(self):
        self.run_loader(missing={"lstm_weights.pth"})

        self.assertTrue(app.cnn_model_loaded)
        self.assertTrue(app.rnn_models_loaded["RNN"])
        self.assertFalse(app.rnn_models_loaded["LSTM"])
        self.assertTrue(app.rnn_models_loaded["GRU"])
        self.assertFalse(app.models_ready)

    def test_corrupted_cnn_weights(self):
        self.run_loader(corrupted={"cnn_weights.pth"})

        self.assertFalse(app.cnn_model_loaded)
        self.assertFalse(app.models_ready)

    def test_corrupted_rnn_weights(self):
        self.run_loader(corrupted={"gru_weights.pth"})

        self.assertTrue(app.cnn_model_loaded)
        self.assertFalse(app.rnn_models_loaded["GRU"])
        self.assertFalse(app.models_ready)


class EndpointReadinessTests(unittest.TestCase):
    """Test that endpoints reject models without trained weights."""

    def setUp(self):
        app.cnn_model = MagicMock()
        app.cnn_model_loaded = False

        app.rnn_models = {
            "RNN": MagicMock(),
            "LSTM": MagicMock(),
            "GRU": MagicMock(),
        }

        app.rnn_models_loaded = {
            "RNN": True,
            "LSTM": True,
            "GRU": True,
        }

    def test_cnn_endpoint_rejects_unavailable_model(self):
        request = app.CNNClassifyRequest()

        with self.assertRaises(HTTPException) as context:
            asyncio.run(app.api_cnn_classify(request))

        self.assertEqual(context.exception.status_code, 503)

    def test_individual_rnn_endpoint_rejects_unavailable_model(self):
        app.rnn_models_loaded["LSTM"] = False

        request = app.RNNForecastRequest(cell_type="LSTM")

        with self.assertRaises(HTTPException) as context:
            asyncio.run(app.api_rnn_forecast(request))

        self.assertEqual(context.exception.status_code, 503)

    def test_compare_all_rejects_if_one_model_is_unavailable(self):
        app.rnn_models_loaded["GRU"] = False

        request = app.RNNForecastRequest(cell_type="COMPARE_ALL")

        with self.assertRaises(HTTPException) as context:
            asyncio.run(app.api_rnn_forecast(request))

        self.assertEqual(context.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
