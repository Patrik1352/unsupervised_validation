"""
Базовые функции и классы для агентов анализа целевой аудитории.
"""
import json
import logging
import operator
from datetime import datetime
from typing import TypedDict, Annotated, List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_gigachat import GigaChat
from langchain_core.messages import HumanMessage, SystemMessage
import os
print(os.getcwd())
from ..config import (
    GIGACHAT_TOKEN,
    GIGACHAT_MODEL,
    GIGACHAT_VERIFY_SSL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
    MAX_WORKERS,
    SEGMENT_JSON_SCHEMA,
    USER_PROFILE_JSON_SCHEMA,
)
from ..utils.utils import parse_json_response


# Определяем состояние графа
class AgentState(TypedDict):
    """Состояние агента для LangGraph."""
    business_task: str
    count_segments: int
    analysis: str
    input_segments: str
    segments: List[dict]
    history_chats: List[str]
    user_profiles: List[dict]
    messages: Annotated[list, operator.add]


class BaseAudienceAgent:
    """Базовый класс для агентов анализа целевой аудитории."""
    
    def __init__(self, logger: logging.Logger):
        """Инициализирует базовый агент.
        
        Args:
            logger: Logger для логирования
        """
        self.logger = logger
        self.llm = self._init_llm()
    
    def _init_llm(self) -> GigaChat:
        """Инициализирует модель GigaChat.
        
        Returns:
            Настроенный экземпляр GigaChat
        """
        self.logger.info(f"Инициализация модели LLM: {GIGACHAT_MODEL}")
        llm = GigaChat(
            credentials=GIGACHAT_TOKEN,
            model=GIGACHAT_MODEL,
            verify_ssl_certs=GIGACHAT_VERIFY_SSL,
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT
        )
        self.logger.info("GigaChat модель успешно инициализирована")
        return llm
    
    def get_user_profile(self, segment: dict, business_analysis: str) -> dict:
        """Создает детальный профиль пользователя для одного сегмента.
        
        Args:
            segment: Словарь с данными сегмента
            business_analysis: Анализ бизнес-задачи для контекста
            
        Returns:
            Словарь с профилем пользователя или ошибкой
        """
        segment_name = segment.get('название_сегмента', 'Unknown')
        self.logger.info(f"Создание профиля для сегмента: {segment_name}")
        
        prompt = f"""Создай полное описание КОНКРЕТНОГО пользователя для сегмента:

Сегмент: {json.dumps(segment, ensure_ascii=False)}
Контекст бизнес-задачи: {business_analysis}

Создай реалистичную персону со следующими характеристиками:
- имя и фамилия (реалистичные)
- возраст (конкретное число)
- пол
- семейное положение и наличие детей
- город проживания (конкретный город)
- доход (конкретная сумма или диапазон)
- образование и специальность
- место работы и должность
- интересы и хобби
- ценности и жизненные приоритеты
- образ жизни (типичный день)
- основная проблема, которую хочет решить с помощью данного продукта
- эмоциональное состояние при обращении к продукту
- уровень доверия к технологиям/бренду
- поведенческие паттерны в контексте продукта
- история попыток решить проблему ранее
- триггеры для принятия решения о покупке

Ответь в формате JSON с этими полями.
"""
        
        try:
            messages = [
                SystemMessage(
                    content=f"Ты эксперт по созданию персон (buyer personas) в маркетинге. "
                           f"Создавай детальные, реалистичные профили в JSON формате: {USER_PROFILE_JSON_SCHEMA}"
                ),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            self.logger.debug(f"Получен ответ для сегмента {segment_name}, длина: {len(response.content)}")
            
            user_profile = parse_json_response(response.content, self.logger)
            user_profile['segment_name'] = segment_name
            
            user_name = user_profile.get('имя_фамилия', user_profile.get('имя', 'Unknown'))
            self.logger.info(f"✓ Профиль создан: {user_name} ({segment_name})")
            
            return user_profile
            
        except Exception as e:
            self.logger.error(f"✗ Ошибка создания профиля для {segment_name}: {str(e)}")
            return {
                "segment_name": segment_name,
                "error": str(e),
                "raw_response": response.content if 'response' in locals() else None
            }
    
    def process_segments_parallel(self, state: AgentState) -> AgentState:
        """Обрабатывает все сегменты параллельно.
        
        Args:
            state: Текущее состояние агента
            
        Returns:
            Обновленное состояние с профилями пользователей
        """
        self.logger.info("=" * 80)
        self.logger.info("ЭТАП 3: Создание профилей пользователей (параллельная обработка)")
        self.logger.info("=" * 80)
        
        segments = state['segments']
        analysis = state['analysis']
        user_profiles = []
        
        self.logger.info(f"Запуск параллельной обработки для {len(segments)} сегментов")
        max_workers = min(len(segments), MAX_WORKERS)
        self.logger.info(f"Максимальное количество потоков: {max_workers}")
        
        start_time = datetime.now()
        
        # Параллельная обработка с ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Запускаем все задачи
            future_to_segment = {
                executor.submit(self.get_user_profile, segment, analysis): segment
                for segment in segments
            }
            
            self.logger.info(f"Отправлено {len(future_to_segment)} задач в пул потоков")
            
            # Собираем результаты по мере готовности
            completed = 0
            for future in as_completed(future_to_segment):
                segment = future_to_segment[future]
                completed += 1
                
                try:
                    profile = future.result()
                    user_profiles.append(profile)
                    segment_name = segment.get('название_сегмента', 'Unknown')
                    self.logger.info(f"[{completed}/{len(segments)}] ✓ Профиль создан: {segment_name}")
                except Exception as e:
                    segment_name = segment.get('название_сегмента', 'Unknown')
                    self.logger.error(f"[{completed}/{len(segments)}] ✗ Ошибка: {segment_name} - {str(e)}")
                    user_profiles.append({
                        "segment_name": segment_name,
                        "error": str(e)
                    })
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        self.logger.info(f"Параллельная обработка завершена за {duration:.2f} секунд")
        successful = len([p for p in user_profiles if 'error' not in p])
        self.logger.info(f"✓ Успешно создано профилей: {successful}/{len(segments)}")
        
        if any('error' in p for p in user_profiles):
            failed = [p['segment_name'] for p in user_profiles if 'error' in p]
            self.logger.warning(f"Профили с ошибками: {', '.join(failed)}")
        
        return {
            **state,
            "user_profiles": user_profiles,
            "messages": [{"role": "profiles", "content": f"Создано {len(user_profiles)} профилей пользователей"}]
        }
    
    def process_segments_batch(self, state: AgentState) -> AgentState:
        """Обрабатывает сегменты одним батчем в одном запросе.
        
        Args:
            state: Текущее состояние агента
            
        Returns:
            Обновленное состояние с профилями пользователей
        """
        self.logger.info("=" * 80)
        self.logger.info("ЭТАП 3: Создание профилей пользователей (батч обработка)")
        self.logger.info("=" * 80)
        
        segments = state['segments']
        self.logger.info(f"Создание {len(segments)} профилей одним запросом")
        
        segments_json = json.dumps(segments, ensure_ascii=False, indent=2)
        
        prompt = f"""Создай детальные профили пользователей для КАЖДОГО из следующих сегментов:

Сегменты: {segments_json}

Контекст бизнес-задачи: {state['analysis']}

Для каждого сегмента создай ОДНУ реалистичную персону со следующими характеристиками:
- имя и фамилия
- возраст (конкретное число)
- пол
- семейное положение и наличие детей
- город проживания
- доход (конкретная сумма)
- образование и специальность
- место работы и должность
- интересы и хобби
- ценности и жизненные приоритеты
- образ жизни (типичный день)
- эмоциональное состояние
- уровень доверия к технологиям
- поведенческие паттерны
- основная проблема - четко опиши с какой проблемой обращается этот клиент в приложение
- история попыток решить проблему

Ответь JSON-массивом профилей (один профиль на каждый сегмент).
"""
        
        self.logger.info("Отправка батч-запроса к GigaChat...")
        start_time = datetime.now()
        
        try:
            messages = [
                SystemMessage(content="Ты эксперт по созданию buyer personas. Отвечай только валидным JSON-массивом."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            self.logger.info(f"Получен ответ от GigaChat за {duration:.2f} секунд")
            self.logger.info(f"Длина ответа: {len(response.content)} символов")
            
            user_profiles = parse_json_response(response.content, self.logger)
            self.logger.info(f"✓ Успешно распарсено профилей: {len(user_profiles)}")
            
            for i, profile in enumerate(user_profiles, 1):
                name = profile.get('имя_фамилия', profile.get('имя', 'Unknown'))
                self.logger.info(f"  Профиль {i}: {name}")
            
        except json.JSONDecodeError as e:
            self.logger.error(f"✗ Ошибка парсинга JSON: {str(e)}")
            user_profiles = []
        except Exception as e:
            self.logger.error(f"✗ Ошибка батч обработки: {str(e)}", exc_info=True)
            user_profiles = []
        
        self.logger.info("✓ Этап 3 завершен")
        
        return {
            **state,
            "user_profiles": user_profiles,
            "messages": [{"role": "profiles", "content": f"Создано {len(user_profiles)} профилей"}]
        }
