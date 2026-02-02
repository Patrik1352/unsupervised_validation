from __future__ import annotations

from datetime import datetime, date
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class UserBase(BaseModel):
    """Базовые поля пользователя."""

    name: str
    phone: str


class UserCreate(UserBase):
    """Схема создания пользователя (для будущего расширения)."""


class UserRead(UserBase):
    """Схема чтения пользователя."""

    id: int

    class Config:
        from_attributes = True


class TransactionBase(BaseModel):
    """Базовая схема транзакции."""

    amount: float
    category: str
    merchant_name: Optional[str] = None
    date: datetime
    description: Optional[str] = None


class TransactionRead(TransactionBase):
    """Схема чтения транзакции."""

    id: int
    user_id: int

    class Config:
        from_attributes = True


class BankProductBase(BaseModel):
    """Базовая схема банковского продукта."""

    name: str
    type: str
    description: Optional[str] = None
    interest_rate: Optional[float] = None


class BankProductRead(BankProductBase):
    """Схема чтения банковского продукта."""

    id: int

    class Config:
        from_attributes = True


class UserProductRead(BaseModel):
    """Схема банковского продукта пользователя."""

    id: int
    user_id: int
    product_id: int
    balance: float
    status: str

    class Config:
        from_attributes = True


class SubscriptionRead(BaseModel):
    """Схема подписки пользователя."""

    id: int
    user_id: int
    service_name: str
    amount: float
    next_payment_date: date
    is_active: bool

    class Config:
        from_attributes = True


class SearchRequest(BaseModel):
    """Тело запроса для /api/search."""

    query: str = Field(..., description="Текст запроса пользователя на естественном языке.")
    user_id: int = Field(..., description="Идентификатор пользователя.")
    history_limit: Optional[int] = Field(
        10,
        ge=0,
        le=50,
        description=(
            "Сколько последних сообщений диалога передавать в LLM-контекст. "
            "Если None — используется вся доступная история."
        ),
    )


class SearchAction(BaseModel):
    """Описание рекомендуемого действия для клиента."""

    type: Literal["deep_link", "form", "none"] = "none"
    screen: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Структурированный ответ для поискового ассистента."""

    intent: Literal[
        "financial_analytics",
        "product_info",
        "document_request",
        "fraud_alert",
        "subscription_management",
        "quick_action",
        "unknown",
    ]
    response: str
    action: SearchAction
    suggestions: List[str] = Field(default_factory=list)


class MessageRead(BaseModel):
    """Сообщение в истории диалога."""

    id: int
    user_id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime

    class Config:
        from_attributes = True
