from datetime import datetime, timedelta
from typing import List

from fastapi import FastAPI, Depends
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app import models, schemas
from app.database import get_db, init_db
from app.llm_service import SearchAssistant


def create_app() -> FastAPI:
    """
    Создаёт и настраивает экземпляр FastAPI приложения для MVP поискового ассистента.
    """
    app = FastAPI(title="Sber Search MVP", version="0.1.0")

    @app.on_event("startup")
    def on_startup() -> None:
        """
        Обработчик события запуска приложения.
        Создаёт таблицы в БД при первом старте.
        """
        init_db()

    @app.get("/health")
    async def health_check() -> dict:
        """
        Простой health-check endpoint для проверки работоспособности сервера.
        """
        return {"status": "ok"}

    @app.get("/api/users/{user_id}/transactions", response_model=List[schemas.TransactionRead])
    async def get_user_transactions(
        user_id: int, db: Session = Depends(get_db)
    ) -> List[schemas.TransactionRead]:
        """
        Возвращает историю транзакций пользователя.
        """
        result = db.execute(
            select(models.Transaction).where(models.Transaction.user_id == user_id)
        )
        transactions = result.scalars().all()
        return list(transactions)

    @app.get("/api/products", response_model=List[schemas.BankProductRead])
    async def get_products(db: Session = Depends(get_db)) -> List[schemas.BankProductRead]:
        """
        Возвращает список доступных банковских продуктов.
        """
        result = db.execute(select(models.BankProduct))
        products = result.scalars().all()
        return list(products)

    @app.post("/api/search", response_model=schemas.SearchResponse)
    async def search(
        payload: schemas.SearchRequest, db: Session = Depends(get_db)
    ) -> schemas.SearchResponse:
        """
        Главный поисковый endpoint ассистента.

        Помимо генерации ответа:
        - сохраняет запрос пользователя и ответ ассистента в БД;
        - при генерации ответа использует историю диалога пользователя.
        """
        user = db.get(models.User, payload.user_id)
        if not user:
            return schemas.SearchResponse(
                intent="unknown",
                response="Пользователь не найден.",
                action=schemas.SearchAction(type="none"),
                suggestions=[],
            )

        assistant = SearchAssistant(db)
        intent, intent_params = assistant.analyze_intent(payload.query)

        extra_context: dict = {}

        # Кейс 1: Анализ расходов за последние 30 дней
        if intent == "financial_analytics":
            since = datetime.utcnow() - timedelta(days=30)
            result = db.execute(
                select(
                    models.Transaction.category,
                    func.sum(models.Transaction.amount).label("total"),
                ).where(
                    models.Transaction.user_id == user.id,
                    models.Transaction.date >= since,
                ).group_by(models.Transaction.category)
            )
            stats = [
                {"category": row[0], "total": float(row[1])} for row in result.all()
            ]
            extra_context["spending_stats_30d"] = stats

        # Кейс 3: Управление подписками
        if intent == "subscription_management":
            subs = (
                db.execute(
                    select(models.Subscription).where(
                        models.Subscription.user_id == user.id,
                        models.Subscription.is_active.is_(True),
                    )
                )
                .scalars()
                .all()
            )
            monthly_total = sum(float(s.amount) for s in subs)
            extra_context["subscriptions"] = [
                {
                    "service_name": s.service_name,
                    "amount": float(s.amount),
                    "next_payment_date": s.next_payment_date.isoformat(),
                }
                for s in subs
            ]
            extra_context["subscriptions_monthly_total"] = monthly_total

        # Кейс 2: Подбор продукта — для MVP пусть LLM использует общий список продуктов,
        # а сумму можно попытаться вытащить из текста в будущем.
        if intent == "product_info":
            products = (
                db.execute(select(models.BankProduct))
                .scalars()
                .all()
            )
            extra_context["bank_products"] = [
                {
                    "name": p.name,
                    "type": p.type,
                    "description": p.description,
                    "interest_rate": float(p.interest_rate) if p.interest_rate is not None else None,
                }
                for p in products
            ]

        llm_result = assistant.generate_response(
            intent=intent,
            user=user,
            query=payload.query,
            extra_context={**intent_params, **extra_context},
            history_limit=payload.history_limit,
        )

        # Сохраняем сообщения в историю диалога
        user_message = models.Message(
            user_id=user.id,
            role="user",
            content=payload.query,
        )
        assistant_message = models.Message(
            user_id=user.id,
            role="assistant",
            content=llm_result.get("response", ""),
        )
        db.add_all([user_message, assistant_message])
        db.commit()

        # LLM может вернуть новый intent (например, "small_talk"), который не объявлен в схеме.
        # Для совместимости приводим его к одному из допустимых значений, иначе — "unknown".
        allowed_intents = {
            "financial_analytics",
            "product_info",
            "document_request",
            "fraud_alert",
            "subscription_management",
            "quick_action",
            "unknown",
        }
        raw_intent = llm_result.get("intent", intent)
        normalized_intent = raw_intent if raw_intent in allowed_intents else "unknown"

        return schemas.SearchResponse(
            intent=normalized_intent,
            response=llm_result.get("response", ""),
            action=schemas.SearchAction(**llm_result.get("action", {})),
            suggestions=llm_result.get("insights", []),
        )

    return app


app = create_app()


