from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from gigachat import GigaChat
from sqlalchemy.orm import Session

from app import models


class SearchAssistant:
    """
    Сервис взаимодействия с LLM для анализа намерений и генерации ответа.
    Использует OpenAI Chat Completion API в JSON-режиме.
    """

    def __init__(self, db: Session) -> None:
        self.db = db
        # Для MVP берём токен/credentials из переменных окружения.
        # Пример: GIGACHAT_TOKEN=... (как в вашем примере credentials=token)
        self.gigachat_token = os.getenv("GIGACHAT_TOKEN") or os.getenv("GIGACHAT_CREDENTIALS")
        self.gigachat_scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_CORP")
        self.gigachat_model = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")
        verify_ssl_raw = os.getenv("GIGACHAT_VERIFY_SSL_CERTS", "False")
        self.verify_ssl_certs = verify_ssl_raw.strip().lower() in ("1", "true", "yes", "y")

        self.client = (
            GigaChat(
                credentials=self.gigachat_token,
                verify_ssl_certs=self.verify_ssl_certs,
                scope=self.gigachat_scope,
                model=self.gigachat_model,
            )
            if self.gigachat_token
            else None
        )

    def analyze_intent(self, query: str) -> Tuple[str, Dict[str, Any]]:
        """
        Выполняет простое определение намерения по тексту запроса.

        Для MVP используем rule-based эвристику, при необходимости можно
        заменить на вызов LLM.
        """
        text = query.lower()

        if any(word in text for word in ["звонят", "код", "безопасность", "мошенник", "мошенники"]):
            return "fraud_alert", {}
        if "подписк" in text:
            return "subscription_management", {}
        if any(word in text for word in ["куда вложить", "инвест", "вложить"]):
            return "product_info", {}
        if any(word in text for word in ["куда ушли деньги", "расходы", "трати", "потратил"]):
            return "financial_analytics", {}

        return "quick_action", {}

    def _build_user_context(self, user: models.User) -> Dict[str, Any]:
        """
        Формирует базовый финансовый контекст пользователя для промпта LLM.
        """
        total_balance = sum(
            float(up.balance) for up in user.products if up.status == "active"
        )
        latest_transactions = sorted(
            user.transactions, key=lambda t: t.date, reverse=True
        )[:5]

        return {
            "user_name": user.name,
            "balance": total_balance,
            "transactions": [
                {
                    "amount": float(t.amount),
                    "category": t.category,
                    "merchant_name": t.merchant_name,
                    "date": t.date.isoformat(),
                    "description": t.description,
                }
                for t in latest_transactions
            ],
        }

    def _get_dialog_history(
        self, user_id: int, limit: Optional[int] = 10
    ) -> List[Dict[str, Any]]:
        """
        Возвращает последние сообщения диалога пользователя в формате,
        удобном для включения в промпт LLM.

        - limit > 0  — берём не более N последних сообщений;
        - limit == 0 — не передаём историю;
        - limit is None — берём всю доступную историю.
        """
        if limit == 0:
            return []

        query = (
            self.db.query(models.Message)
            .filter(models.Message.user_id == user_id)
            .order_by(models.Message.created_at.desc())
        )

        if isinstance(limit, int) and limit > 0:
            query = query.limit(limit)

        messages = query.all()

        # Возвращаем в хронологическом порядке
        return [
            {
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat(),
            }
            for m in reversed(messages)
        ]

    def generate_response(
        self,
        intent: str,
        user: models.User,
        query: str,
        extra_context: Optional[Dict[str, Any]] = None,
        history_limit: Optional[int] = 10,
    ) -> Dict[str, Any]:
        """
        Генерирует ответ с учётом намерения, данных пользователя и дополнительного контекста.

        Возвращает словарь с полями:
        - intent
        - response
        - action
        - insights
        """
        if intent == "fraud_alert":
            # Для fraud alert используем быстрый шаблон без LLM
            return {
                "intent": "fraud_alert",
                "response": (
                    "Никому не сообщайте коды из СМС и данные карты, даже если звонящий "
                    "представляется сотрудником банка. Прервите звонок и самостоятельно "
                    "перезвоните по номеру на обороте карты или в приложении."
                ),
                "action": {
                    "type": "deep_link",
                    "screen": "security_help",
                    "params": {},
                },
                "insights": ["Пользователь столкнулся с потенциальным мошенничеством"],
            }

        context = self._build_user_context(user)
        if extra_context:
            context.update(extra_context)

        dialog_history = self._get_dialog_history(user.id, limit=history_limit)
        context["dialog_history"] = dialog_history

        # Если отсутствует токен для GigaChat — возвращаем упрощённый ответ без LLM.
        if self.client is None:
            return {
                "intent": intent,
                "response": (
                    "Это упрощённый ответ без обращения к LLM. "
                    "Система определила намерение как: " + intent
                ),
                "action": {
                    "type": "none",
                    "screen": None,
                    "params": {},
                },
                "insights": ["Демо-режим без подключения к LLM"],
            }

        prompt = (
            "Ты финансовый ассистент СберБанка.\n"
            f"Пользователь: {context['user_name']}\n"
            f"Баланс: {context['balance']}\n"
            f"Последние транзакции: {json.dumps(context['transactions'], ensure_ascii=False)}\n\n"
            f"Дополнительный контекст: {json.dumps(extra_context or {}, ensure_ascii=False)}\n\n"
            f"История диалога (последние реплики): {json.dumps(context.get('dialog_history', []), ensure_ascii=False)}\n\n"
            f"Текущее намерение: {intent}\n\n"
            f'Запрос: "{query}"\n\n'
            "Проанализируй запрос и верни ОДИН JSON-объект строго в формате:\n"
            "{\n"
            '  \"intent\": \"тип намерения\",\n'
            '  \"response\": \"человекочитаемый ответ\",\n'
            '  \"action\": {\n'
            '    \"type\": \"deep_link|form|none\",\n'
            '    \"screen\": \"название экрана\",\n'
            '    \"params\": {}\n'
            "  },\n"
            '  \"insights\": [\"ключевые находки\"]\n'
            "}\n"
            "Важно: верни ТОЛЬКО JSON без пояснений, без markdown и без текста вокруг.\n"
        )

        # Библиотека gigachat возвращает текст; "JSON mode" как у OpenAI нет,
        # поэтому строго требуем JSON в промпте и парсим ответ с fallback.
        response = self.client.chat(prompt)
        content = response.choices[0].message.content if response and response.choices else ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # Fallback 1: попробуем вытащить первый JSON-объект из текста
            m = re.search(r"\{[\s\S]*\}", content)
            if m:
                try:
                    data = json.loads(m.group(0))
                except json.JSONDecodeError:
                    data = {}
            else:
                data = {}

            # Fallback 2: минимально валидная структура
            if not data:
                data = {
                    "intent": intent,
                    "response": content,
                    "action": {"type": "none", "screen": None, "params": {}},
                    "insights": [],
                }

        # Гарантируем наличие всех ключей
        data.setdefault("intent", intent)
        data.setdefault("response", "")
        data.setdefault("action", {"type": "none", "screen": None, "params": {}})
        data.setdefault("insights", [])

        return data


