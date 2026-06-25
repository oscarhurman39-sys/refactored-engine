"""
BaseModelWrapper — plug-in interface for any model backend.

Concrete wrappers:
  HFSentimentWrapper   — HuggingFace text classification (e.g. FinBERT)
  HFTimeSeriesWrapper  — HuggingFace time-series direction model (stub)
  RuleBasedWrapper     — wraps an existing rule-based signal function

To activate real HF inference:
  1. pip install transformers torch  (add to requirements.txt)
  2. Uncomment the from transformers import pipeline lines below
  3. Replace model_id with your fine-tuned model on HF Hub

PAPER-ONLY: predictions drive paper signals only, no live orders.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Any


class BaseModelWrapper(ABC):
    """
    Uniform inference interface for all model backends.

    Usage::

        class MySentimentModel(BaseModelWrapper):
            def load(self):
                from transformers import pipeline
                self._model = pipeline("text-classification", model=self.model_id)

            def predict(self, features):
                label = self._model(features["text"][:512])[0]
                return {"signal": "long" if label["label"] == "positive" else "flat",
                        "confidence": label["score"]}
    """

    def __init__(self, model_id: str):
        self.model_id  = model_id
        self._model: Any = None
        self._loaded   = False

    @abstractmethod
    def load(self) -> None:
        """Download / initialise the model. Called lazily on first predict."""
        ...

    @abstractmethod
    def predict(self, features: dict) -> dict:
        """
        Run inference.
        Returns: {signal, confidence, ...}
        signal ∈ {'long', 'flat', 'short'}
        confidence: float 0-1
        """
        ...

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    def safe_predict(self, features: dict) -> dict:
        """Predict with error guard — falls back to flat on any exception."""
        try:
            self.ensure_loaded()
            return self.predict(features)
        except Exception as exc:
            return {"signal": "flat", "confidence": 0.0, "error": str(exc)}


# ── Concrete wrappers ──────────────────────────────────────────────────────────

class HFSentimentWrapper(BaseModelWrapper):
    """
    HuggingFace sentiment classifier for news/headline scoring.

    Default model: ProsusAI/finbert  (financial sentiment)
    Outputs: positive → long, negative → short, neutral → flat

    To activate:
      pip install transformers sentencepiece
      Then remove the 'stub' block in load().
    """

    def __init__(self, model_id: str = "ProsusAI/finbert"):
        super().__init__(model_id)

    def load(self) -> None:
        # --- ACTIVATE: uncomment when transformers is installed ---------------
        # from transformers import pipeline
        # self._model = pipeline(
        #     "text-classification", model=self.model_id,
        #     truncation=True, max_length=512
        # )
        # ----------------------------------------------------------------------
        self._model = "stub"

    def predict(self, features: dict) -> dict:
        text = features.get("text", "")
        if not text or self._model == "stub":
            return {"signal": "flat", "confidence": 0.0, "source": "stub-finbert"}
        result = self._model(text)[0]
        label  = result["label"].lower()
        signal_map = {"positive": "long", "negative": "short", "neutral": "flat"}
        return {
            "signal":     signal_map.get(label, "flat"),
            "confidence": round(result["score"], 4),
            "source":     self.model_id,
        }


class HFTimeSeriesWrapper(BaseModelWrapper):
    """
    Stub for a HF time-series direction classifier.

    Replace load() with your fine-tuned OHLCV direction model:
      e.g. AutoModelForSequenceClassification from a model trained on
      lagged log-returns → {up, flat, down} classification.

    Example HF Hub models (once transformers is installed):
      'timesfm-1.0-200m'  (Google's time-series foundation model)
      or your own fine-tuned checkpoint.
    """

    def __init__(self, model_id: str = "placeholder/ohlcv-direction-v1"):
        super().__init__(model_id)

    def load(self) -> None:
        self._model = "stub"

    def predict(self, features: dict) -> dict:
        # Stub: pass through the rule-based signal unchanged
        return {
            "signal":     features.get("rule_signal", "flat"),
            "confidence": 0.50,
            "source":     "stub — replace with HF model",
        }


class RuleBasedWrapper(BaseModelWrapper):
    """
    Thin wrapper around an existing rule-based signal function.
    Satisfies the BaseModelWrapper interface so rule-based and HF
    agents share the same think() call site.
    """

    def __init__(self, fn: Callable, name: str = "rule-based"):
        super().__init__(name)
        self._fn = fn

    def load(self) -> None:
        self._model = self._fn  # nothing to download

    def predict(self, features: dict) -> dict:
        try:
            result = self._fn(features)
            if isinstance(result, dict):
                return result
            return {"signal": str(result), "confidence": 1.0, "source": "rule-based"}
        except Exception as exc:
            return {"signal": "flat", "confidence": 0.0, "error": str(exc)}
