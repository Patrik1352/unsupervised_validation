from __future__ import annotations

import random
from datetime import datetime, timedelta, date

from sqlalchemy.orm import Session

from app.database import SessionLocal
from app import models


def populate_mock_data(name="Анастасия", phone="+79990000001") -> None:
    """
    Заполняет базу данных моковыми данными для MVP:
    - 1 тестовый пользователь \"Алексей\"
    - 50 случайных транзакций за последние 3 месяца
    - 5 банковских продуктов
    - 3 активные подписки
    """
    db: Session = SessionLocal()
    try:
        # Проверяем, есть ли уже данные
        if db.query(models.User).count() == 0:
            return

        user = models.User(name=name, phone=phone)
        db.add(user)
        db.flush()

        # Банковские продукты
        products = [
            models.BankProduct(
                name="Дебетовая карта СберКарточка",
                type="карта",
                description="Основная дебетовая карта для повседневных расходов",
                interest_rate=0.0,
            ),
            models.BankProduct(
                name="Вклад Надёжный",
                type="вклад",
                description="Классический вклад с фиксированной ставкой",
                interest_rate=7.5,
            ),
            models.BankProduct(
                name="Кредит наличными",
                type="кредит",
                description="Потребительский кредит на любые цели",
                interest_rate=15.9,
            ),
            models.BankProduct(
                name="Накопительный счёт",
                type="вклад",
                description="Гибкий счёт с процентом на остаток",
                interest_rate=5.0,
            ),
            models.BankProduct(
                name="Инвестиционный счёт",
                type="инвестиции",
                description="Долгосрочные инвестиции в ценные бумаги",
                interest_rate=None,
            ),
        ]
        db.add_all(products)
        db.flush()

        # Продукты пользователя
        user_products = [
            models.UserProduct(
                user_id=user.id,
                product_id=products[0].id,
                balance=35000.0,
                status="active",
            ),
            models.UserProduct(
                user_id=user.id,
                product_id=products[3].id,
                balance=150000.0,
                status="active",
            ),
        ]
        db.add_all(user_products)

        # Случайные транзакции
        categories = ["еда", "транспорт", "рестораны", "подписки", "развлечения"]
        merchants = {
            "еда": ["Пятёрочка", "Перекрёсток", "Магнит"],
            "транспорт": ["Яндекс Такси", "Метро", "Мосгортранс"],
            "рестораны": ["KFC", "McDonald's", "Шоколадница"],
            "подписки": ["Spotify", "Yandex Plus", "Netflix"],
            "развлечения": ["Кинотеатр", "Steam", "Квеструм"],
        }

        now = datetime.utcnow()
        for _ in range(50):
            days_ago = random.randint(0, 90)
            txn_date = now - timedelta(days=days_ago)
            category = random.choice(categories)
            merchant = random.choice(merchants[category])
            amount = round(random.uniform(100, 5000), 2)

            txn = models.Transaction(
                user_id=user.id,
                amount=amount,
                category=category,
                merchant_name=merchant,
                date=txn_date,
                description=f"Покупка в {merchant}",
            )
            db.add(txn)

        # Подписки
        subscriptions = [
            models.Subscription(
                user_id=user.id,
                service_name="Spotify",
                amount=169.0,
                next_payment_date=date.today() + timedelta(days=10),
                is_active=True,
            ),
            models.Subscription(
                user_id=user.id,
                service_name="Yandex Plus",
                amount=299.0,
                next_payment_date=date.today() + timedelta(days=5),
                is_active=True,
            ),
            models.Subscription(
                user_id=user.id,
                service_name="Netflix",
                amount=999.0,
                next_payment_date=date.today() + timedelta(days=20),
                is_active=True,
            ),
        ]
        db.add_all(subscriptions)

        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


