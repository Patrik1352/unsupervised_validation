#!/usr/bin/env python3
"""
Быстрый запуск интервью с использованием конфигурационного файла
"""

import os
import sys
from datetime import datetime

try:
    import ..config
except ImportError:
    print("Ошибка: файл config.py не найден!")
    print("Скопируйте config.example.py в config.py и настройте параметры")
    sys.exit(1)

from customer_development_agent import (
    CustomerDevelopmentInterview,
    get_persona_by_name
)


def main():
    """Запуск интервью с настройками из config.py"""
    
    print("="*60)
    print("ЗАПУСК CUSTOMER DEVELOPMENT ИНТЕРВЬЮ")
    print("="*60)
    
    # Получение персон
    expert1 = get_persona_by_name(config.DEFAULT_EXPERT_1)
    expert2 = get_persona_by_name(config.DEFAULT_EXPERT_2)
    user = get_persona_by_name(config.DEFAULT_USER_PERSONA)
    
    if not expert1 or not expert2 or not user:
        print("Ошибка: не удалось найти одну или несколько персон")
        sys.exit(1)
    
    print(f"Эксперт 1: {expert1['name']}")
    print(f"Эксперт 2: {expert2['name']}")
    print(f"Пользователь: {user['name']}")
    print(f"Модель: {config.GIGACHAT_MODEL}")
    print("="*60)
    
    # Создание интервью
    interview = CustomerDevelopmentInterview(
        api_token=config.GIGACHAT_TOKEN,
        expert1_persona=expert1,
        expert2_persona=expert2,
        user_persona=user,
        user_history=config.DEFAULT_USER_HISTORY,
        start_message=config.START_MESSAGE,
        verify_ssl=config.VERIFY_SSL_CERTS,
        scope=config.GIGACHAT_SCOPE,
        model=config.GIGACHAT_MODEL
    )
    
    # Запуск интервью
    print("\nНачинаем интервью...\n")
    interview.run_interview(
        max_iterations=config.MAX_ITERATIONS,
        verbose=True
    )
    
    # Сохранение лога
    os.makedirs(config.LOG_OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(
        config.LOG_OUTPUT_DIR,
        f"{config.LOG_FILE_PREFIX}_{timestamp}.json"
    )
    interview.save_log(log_filename)
    
    print("\n" + "="*60)
    print("ИНТЕРВЬЮ ЗАВЕРШЕНО")
    print("="*60)
    print(f"Лог сохранен в: {log_filename}")


if __name__ == '__main__':
    main()
