"""
Общие утилиты для агентов анализа целевой аудитории.
"""
import json
import logging
import os
from datetime import datetime
from typing import Optional


def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """Настраивает систему логирования с выводом в файл и консоль.
    
    Args:
        log_dir: Директория для сохранения логов
        
    Returns:
        Настроенный logger
    """
    # Создаем директорию для логов, если её нет
    os.makedirs(log_dir, exist_ok=True)
    
    # Формат логов
    log_format = '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    
    # Имя файла лога с текущей датой
    log_filename = f"{log_dir}/audience_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    # Настраиваем root logger
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def extract_json_from_response(content: str, logger: Optional[logging.Logger] = None) -> str:
    """Извлекает JSON из ответа LLM, удаляя markdown блоки если они есть.
    
    Args:
        content: Сырой контент ответа от LLM
        logger: Опциональный logger для отладки
        
    Returns:
        Очищенный JSON-строку
    """
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
        if logger:
            logger.debug("Извлечен JSON из markdown блока")
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()
        if logger:
            logger.debug("Извлечен JSON из code блока")
    
    return content


def parse_json_response(response_content: str, logger: Optional[logging.Logger] = None) -> list:
    """Парсит JSON из ответа LLM с обработкой ошибок.
    
    Args:
        response_content: Сырой контент ответа от LLM
        logger: Опциональный logger для логирования
        
    Returns:
        Распарсенный JSON (список или словарь)
        
    Raises:
        json.JSONDecodeError: Если JSON невалидный
    """
    try:
        content = extract_json_from_response(response_content, logger)
        return json.loads(content)
    except json.JSONDecodeError as e:
        if logger:
            logger.error(f"✗ Ошибка парсинга JSON: {str(e)}")
            logger.debug(f"Проблемный контент:\n{content}")
        raise
