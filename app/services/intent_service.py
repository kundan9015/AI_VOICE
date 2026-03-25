from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from app.core.config import BASE_DIR, settings


class IntentService:
    def __init__(self) -> None:
        self.model_dir = BASE_DIR / settings.model.intent_model_dir
        self.intent_descriptions = {
            "order_status": "customer asks to track or check current order status",
            "cancel_order": "customer wants to cancel an order",
            "refund_request": "customer asks for refund or money back",
            "subscription_issue": "customer has issue with subscription plan or renewal",
            "payment_issue": "customer reports payment failure or incorrect charge",
            "technical_support": "customer reports app or website technical problem",
            "account_update": "customer wants to update account profile or contact details",
            "shipping_delay": "customer complains delivery or shipment is delayed",
            "password_reset": "customer asks to reset or recover password",
            "speak_to_agent": "customer wants to talk to a human support agent",
        }
        self.intents = list(self.intent_descriptions.keys())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_transformer = self.model_dir.exists()
        self.zeroshot_pipe = None
        if self.use_transformer:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
            self.model.eval()
            self.id2label = self.model.config.id2label
            self.label_order = [self.id2label[idx] for idx in sorted(self.id2label.keys())]
        else:
            self.tokenizer = None
            self.model = None
            self.id2label = {}
            self.label_order = self.intents

    def predict(self, text: str) -> dict[str, object]:
        text = text.strip()
        if not text:
            return {"intent": "unknown", "confidence": 0.0, "scores": {}}

        if self.use_transformer:
            scores = self._predict_transformer_scores(text)
            best = max(scores, key=scores.get)
            return {"intent": best, "confidence": round(scores[best], 4), "scores": scores}

        zs_scores = self._predict_zeroshot_scores(text)
        best = max(zs_scores, key=zs_scores.get)
        return {"intent": best, "confidence": round(zs_scores[best], 4), "scores": zs_scores}

    def _predict_transformer_scores(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze().cpu()
        return {self.id2label[i]: float(probs[i]) for i in range(probs.shape[0])}

    def _predict_zeroshot_scores(self, text: str) -> dict[str, float]:
        if self.zeroshot_pipe is None:
            self.zeroshot_pipe = pipeline(
                task="zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=0 if torch.cuda.is_available() else -1,
            )
        candidate_labels = [self.intent_descriptions[key] for key in self.intents]
        out = self.zeroshot_pipe(text, candidate_labels=candidate_labels, multi_label=False)
        labels = out.get("labels", [])
        values = out.get("scores", [])
        description_to_intent = {v: k for k, v in self.intent_descriptions.items()}
        scores = {
            description_to_intent[label]: float(score)
            for label, score in zip(labels, values)
            if label in description_to_intent
        }
        for intent in self.intents:
            scores.setdefault(intent, 0.0)
        return scores
