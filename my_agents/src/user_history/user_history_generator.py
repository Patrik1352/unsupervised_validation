#!/usr/bin/env python3
"""

"""

from typing import List, Optional
import os
print(os.getcwd())
from ..config import (
    GIGACHAT_TOKEN,
    GIGACHAT_MODEL,
    GIGACHAT_VERIFY_SSL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT
)

from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

def history_to_str(history: list[Messages]) -> str:
    """
    Переводит историю общения чата из List[Messages]
    """
    history_str = ""
    for massage in history:
        if massage.role == MessagesRole.USER:
            history_str+=f"Пользователь: {massage.content}"
        elif massage.role == MessagesRole.ASSISTANT:
            history_str+=f"Ассистент: {massage.content}"
    return history_str


def summarize_history(description_user: str, history: list[Messages]) -> str:
    """
    history: list of chat snippets (each snippet is one conversation or chunk)
    returns list of subjective first-person summaries
    """
    giga = GigaChat(
            credentials=GIGACHAT_TOKEN,
            model=GIGACHAT_MODEL,
            verify_ssl_certs=GIGACHAT_VERIFY_SSL,
            timeout=LLM_TIMEOUT
        )
    
    history_str = history_to_str(history)

    system = (
        "Твоя задача - суммаризировать историю общения пользователя по этому кейсу "
        "от лица самого пользователя. Будь предвзят и субъективен, как обычный человек. "
        "Ты можешь забыть некоторые детали."
    )
    prompt = f"""Описнание пользователя (то есть тебя): {description_user}.
    Проанализуй твое общение с системой, суммаризируй:
    {history_str}"""

    resp = giga.chat(
            Chat(
                messages=[
                    Messages(role=MessagesRole.SYSTEM, content=system),
                    Messages(role=MessagesRole.USER, content=prompt),
                ]
            )
        )
    return resp.choices[0].message.content
