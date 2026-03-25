from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import torch
from transformers import pipeline

from app.core.config import BASE_DIR, settings


class ResponseService:
    def __init__(self) -> None:
        self.device = 0 if torch.cuda.is_available() else -1
        self.intent_labels = {
            "order_status": "order status",
            "cancel_order": "order cancellation",
            "refund_request": "refund request",
            "subscription_issue": "subscription issue",
            "payment_issue": "payment issue",
            "technical_support": "technical support",
            "account_update": "account update",
            "shipping_delay": "shipping delay",
            "password_reset": "password reset",
            "speak_to_agent": "speak to human agent",
        }
        self.use_model = True
        try:
            self.pipe = pipeline(
                task="text2text-generation",
                model=settings.model.response_model_name,
                device=self.device,
            )
        except Exception:
            self.use_model = False

        self.order_data = self._load_order_data()

    def generate(self, intent: str, text: str) -> str:
        if intent == "unknown":
            return self.unknown_intent_response()

        order_row = self._find_order(text)
        if order_row is not None:
            return self._order_grounded_response(text, order_row)

        label = self.intent_labels.get(intent, "customer support request")
        if not self.use_model:
            return self._template(label)
        prompt = (
            "You are a customer support assistant. "
            "Write one short response in plain English. "
            "Stay in customer-support scope and ask only relevant details.\n"
            f"Intent: {label}\n"
            f"Customer: {text}\n"
            "Response:"
        )
        out = self.pipe(prompt, max_new_tokens=60, do_sample=False, num_beams=4)
        gen = " ".join(str(out[0].get("generated_text", "")).split())
        if self._low_quality(gen):
            return self._template(label)
        return gen[:260]

    def _order_grounded_response(self, user_text: str, row: dict[str, object]) -> str:
        order_context = (
            f"Order ID: {row.get('order_id', '')}\n"
            f"Status: {row.get('status', '')}\n"
            f"Last update: {row.get('last_update', '')}\n"
            f"ETA days: {row.get('eta_days', '')}\n"
            f"Payment state: {row.get('payment_state', '')}\n"
            f"Shipping partner: {row.get('shipping_partner', '')}"
        )
        if not self.use_model:
            return (
                f"Order {row.get('order_id', '')} is currently {row.get('status', '')}. "
                f"Last update: {row.get('last_update', '')}. "
                f"Estimated delivery in {row.get('eta_days', '')} day(s)."
            )

        prompt = (
            "You are a customer support assistant. Respond in English only. "
            "Use only the order details provided below and do not invent facts.\n"
            f"Customer message: {user_text}\n"
            f"Order details:\n{order_context}\n"
            "Reply in 1-2 short sentences."
        )
        out = self.pipe(prompt, max_new_tokens=70, do_sample=False, num_beams=4)
        gen = " ".join(str(out[0].get("generated_text", "")).split())
        if self._low_quality(gen) or self._looks_like_prompt_echo(gen):
            return (
                f"Order {row.get('order_id', '')} is currently {row.get('status', '')}. "
                f"Last update was {row.get('last_update', '')}. "
                f"Estimated delivery is in {row.get('eta_days', '')} day(s)."
            )
        return gen[:300]

    def _load_order_data(self) -> dict[str, dict[str, object]]:
        path = BASE_DIR / "data" / "order_dummy_dataset.csv"
        if not path.exists():
            return {}
        df = pd.read_csv(path)
        if "order_id" not in df.columns:
            return {}
        rows = {}
        for record in df.to_dict(orient="records"):
            order_id = str(record.get("order_id", "")).strip().upper()
            if order_id:
                rows[order_id] = record
        return rows

    def _find_order(self, text: str) -> dict[str, object] | None:
        m = re.search(r"\bORD-\d{5}\b", text.upper())
        if not m:
            return None
        return self.order_data.get(m.group(0))

    def _template(self, label: str) -> str:
        return (
            f"I can help with your {label}. "
            "Please share your order ID or registered email so I can assist you quickly."
        )

    def _low_quality(self, text: str) -> bool:
        if len(text) < 20:
            return True
        low = text.lower()
        if low.count("customer support assistant") > 1:
            return True
        words = low.split()
        return len(set(words)) < max(5, int(0.25 * len(words)))

    def _looks_like_prompt_echo(self, text: str) -> bool:
        low = text.lower()
        bad_markers = [
            "order details:",
            "reply in 1-2 short sentences",
            "customer message:",
            "payment state:",
            "shipping partner:",
        ]
        return any(marker in low for marker in bad_markers)

    def unknown_intent_response(self) -> str:
        return (
            "I could not confidently classify your request. "
            "Please share your order ID or registered email, or ask for a human agent."
        )

    def unclear_audio_response(self) -> str:
        return "I could not hear a clear question. Please try again in a quieter environment."
