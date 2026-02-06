from enum import IntEnum
from typing import Optional, Dict, Any, List
import logging
from dataclasses import dataclass

from ..config import (
    USER_PROFILE_JSON_SCHEMA,
    GIGACHAT_MODEL,
    GIGACHAT_SCOPE,
    LLM_TEMPERATURE,
    GIGACHAT_VERIFY_SSL,
    GIGACHAT_TOKEN,
    LLM_TIMEOUT,
    ALL_USER_FEATURES,
    MAX_LEN_DIALOG
)
from langchain_gigachat import GigaChat
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from ..utils.utils import parse_json_response

# Настройка логирования
logger = logging.getLogger(__name__)


class UserLevel(IntEnum):
    """Уровни характеристик пользователя"""
    LOW = 0
    MEDIUM = 1
    HIGH = 2


@dataclass
class UserHyperparams:
    """Гиперпараметры поведения пользователя"""
    talkativeness: UserLevel = UserLevel.MEDIUM
    correctness: UserLevel = UserLevel.MEDIUM
    persistence: UserLevel = UserLevel.MEDIUM

    def to_dict(self) -> Dict[str, int]:
        return {
            "разговорчивость": self.talkativeness,
            "корректность": self.correctness,
            "настойчивость": self.persistence
        }


class LLMClientFactory:
    """Фабрика для создания LLM-клиентов"""
    
    @staticmethod
    def create_main_client() -> GigaChat:
        """Создает основной LLM-клиент"""
        return GigaChat(
            credentials=GIGACHAT_TOKEN,
            model=GIGACHAT_MODEL,
            verify_ssl_certs=GIGACHAT_VERIFY_SSL,
            temperature=0.9,
            timeout=LLM_TIMEOUT,
            max_tokens=50
        )
    
    @staticmethod
    def create_lite_client() -> GigaChat:
        """Создает легкий LLM-клиент для простых задач"""
        return GigaChat(
            credentials=GIGACHAT_TOKEN,
            model='GigaChat-2',
            verify_ssl_certs=GIGACHAT_VERIFY_SSL,
            temperature=0.9,
            timeout=LLM_TIMEOUT,
            max_tokens=50
        )


class PromptTemplates:
    """Шаблоны промптов для LLM"""
    
    @staticmethod
    def get_problem_extraction_prompt() -> str:
        return "Ты эксперт по анализу профилей и поиска проблематики продуктов. Сформулируй проблему в 1 предложение."
    
    @staticmethod
    def get_problem_question(description_user: str, business_task: str) -> str:
        return (
            f"Определи с какой проблемой может обратиться данный пользователь с учетом описания бизнес задачи."
            f"\n### Описание пользователя:\n{description_user}\n"
            f"\n### Описание бизнес задачи продукта:\n{business_task}"
        )
    
    @staticmethod
    def get_user_role_prompt(description_user: str, problem: str, business_task: str, hyperparams_text: str) -> str:
        return f"""Ты — {description_user}.
У тебя есть такие особенности: {hyperparams_text}.
Твоя проблема: {problem}. Твоя задача максимально реалистично отыграть роль этого пользователя.

Сейчас ты пишешь в чат сервиса: {business_task}.

ПРАВИЛА ОТВЕТА:
- Пиши как живой человек в мессенджере: кратко, отрывисто, без лишних вежливостей.
- Не пересказывай свою биографию. Ты просто клиент, которому что-то нужно.
- Особенности: {ALL_USER_FEATURES}"""
    
    @staticmethod
    def get_hyperparams_analysis_prompt() -> str:
        return """Ты эксперт по анализу пользователей. 
Твоя задача — оценить описание пользователя по трем метрикам: разговорчивость, корректность и настойчивость.
Для каждой метрики используй шкалу от 0 до 2.

Ответ выводи строго в формате JSON:
{
    "разговорчивость": int,
    "корректность": int,
    "настойчивость": int
}"""
    
    @staticmethod
    def get_hyperparams_question(description_user: str) -> str:
        return f"""Проанализируй следующее описание пользователя: "{description_user}"

Используй следующие критерии для оценки:

1. разговорчивость:
- 0: Низкий уровень - пишет очень мало слов, максимум 3 слова за раз, чаще 1 слово
- 1: Средний уровень - пишет немного слов, максимум 5 слов за раз
- 2: Высокий уровень - пишет полностью свою проблему, максимум 10 слов за раз

2. корректность:
- 0: Совершенно не знает сервис, допускает ошибки в терминологии, неправильно называет функции
- 1: Частично знает сервис, знает базовые функции, изредка ошибается в терминологии
- 2: Хорошо знает сервис, не ошибается в названиях функций и терминологии

3. настойчивость:
- 0: Низкая степень настойчивости, быстро теряет интерес (хватает на ~5 запросов)
- 1: Средняя степень настойчивости, пытается решить проблему (хватает на ~10 запросов)
- 2: Высокая степень настойчивости, долго пытается решить проблему (хватает на ~15 запросов)"""
    
    @staticmethod
    def get_dialog_end_check_prompt() -> str:
        return """Твоя задача определить, закончено ли общение пользователя и системы.
        
Ответь строго в формате JSON:
{
    "dialog_ended": true/false,
    "reason": "краткое объяснение"
}

Критерии окончания диалога:
- Пользователь благодарит ("Спасибо", "Благодарю")
- Система сообщает об ожидании ("Ожидайте", "Ищу информацию")
- Проблема пользователя полностью решена
- Пользователь явно завершает диалог ("До свидания", "Всё понятно")"""


class DialogManager:
    """Управление историей диалога"""
    
    def __init__(self, max_length: int = MAX_LEN_DIALOG):
        self.messages: List[BaseMessage] = []
        self.max_length = max_length
    
    def add_system_message(self, content: str) -> None:
        """Добавляет системное сообщение"""
        self.messages.append(SystemMessage(content=content))
    
    def add_user_message(self, content: str) -> None:
        """Добавляет сообщение от пользователя (симулятора)"""
        self.messages.append(AIMessage(content=content))
    
    def add_assistant_message(self, content: str) -> None:
        """Добавляет сообщение от ассистента (системы)"""
        self.messages.append(HumanMessage(content=content))
    
    def get_history_text(self) -> str:
        """Возвращает историю диалога в текстовом формате"""
        text = ""
        for msg in self.messages:
            if isinstance(msg, AIMessage):
                text += f"Пользователь: {msg.content}\n"
            elif isinstance(msg, HumanMessage) and not msg.content.startswith("Ответь на это сообщение"):
                text += f"Ассистент: {msg.content}\n"
        return text
    
    def get_message_count(self) -> int:
        """Возвращает количество сообщений в диалоге"""
        return len(self.messages)
    
    def is_max_length_reached(self) -> bool:
        """Проверяет, достигнута ли максимальная длина диалога"""
        return len(self.messages) >= self.max_length


class UserSimulator:
    """Симулятор поведения пользователя"""
    
    def __init__(
        self, 
        description_user: str, 
        business_task: str, 
        hyperparams: Optional[Dict[str, Any]] = None
    ):
        # Валидация входных данных
        if not description_user or not description_user.strip():
            raise ValueError("description_user не может быть пустым")
        if not business_task or not business_task.strip():
            raise ValueError("business_task не может быть пустым")
        
        self.description_user = description_user.strip()
        self.business_task = business_task.strip()
        
        # Создание LLM-клиентов
        self.llm = LLMClientFactory.create_main_client()
        self.lite_llm = LLMClientFactory.create_lite_client()
        
        # Инициализация состояния
        self.problem: Optional[str] = None
        self.hyperparams_obj: Optional[UserHyperparams] = None
        self.hyperparams_text: str = ""
        self.is_dialog_ended: bool = False
        
        # Менеджер диалога
        self.dialog_manager = DialogManager()
        
        # Обработка гиперпараметров
        if hyperparams:
            self._process_provided_hyperparams(hyperparams)
        
        logger.info(f"UserSimulator инициализирован для: {description_user[:50]}...")
    
    def _process_provided_hyperparams(self, hyperparams: Dict[str, Any]) -> None:
        """Обрабатывает предоставленные гиперпараметры"""
        try:
            talkativeness = self._parse_level(hyperparams.get('разговорчивость', 1))
            correctness = self._parse_level(hyperparams.get('корректность', 1))
            persistence = self._parse_level(hyperparams.get('настойчивость', 1))
            
            self.hyperparams_obj = UserHyperparams(
                talkativeness=talkativeness,
                correctness=correctness,
                persistence=persistence
            )
            self._build_hyperparams_text()
            self._set_max_dialog_length()
            
        except Exception as e:
            logger.error(f"Ошибка при обработке гиперпараметров: {e}")
            raise ValueError(f"Некорректные гиперпараметры: {e}")
    
    def _parse_level(self, value: Any) -> UserLevel:
        """Парсит уровень из различных форматов"""
        if isinstance(value, int):
            return UserLevel(value)
        elif isinstance(value, str):
            mapping = {
                '0': UserLevel.LOW, 'низкая': UserLevel.LOW, 'низкий': UserLevel.LOW,
                '1': UserLevel.MEDIUM, 'средняя': UserLevel.MEDIUM, 'средний': UserLevel.MEDIUM,
                '2': UserLevel.HIGH, 'высокая': UserLevel.HIGH, 'высокий': UserLevel.HIGH
            }
            return mapping.get(value.lower(), UserLevel.MEDIUM)
        return UserLevel.MEDIUM
    
    def _build_hyperparams_text(self) -> None:
        """Формирует текстовое описание гиперпараметров"""
        if not self.hyperparams_obj:
            return
        
        text_parts = []
        
        # Разговорчивость
        if self.hyperparams_obj.talkativeness == UserLevel.LOW:
            text_parts.append("У тебя низкий уровень разговорчивости: пишешь очень мало слов, максимум 3 слова за раз, чаще 1 слово.")
        elif self.hyperparams_obj.talkativeness == UserLevel.MEDIUM:
            text_parts.append("У тебя средний уровень разговорчивости: пишешь немного слов, максимум 5 слов за раз.")
        else:
            text_parts.append("У тебя высокий уровень разговорчивости: пишешь полностью свою проблему, максимум 10 слов за раз.")
        
        # Корректность
        if self.hyperparams_obj.correctness == UserLevel.LOW:
            text_parts.append("Ты совершенно не знаешь сервис, допускаешь ошибки в терминологии, неправильно называешь функции.")
        elif self.hyperparams_obj.correctness == UserLevel.MEDIUM:
            text_parts.append("Ты частично знаешь сервис, знаешь базовые функции. Изредка можешь ошибиться в терминологии.")
        else:
            text_parts.append("Ты хорошо знаешь сервис. Не ошибаешься в названиях функций и терминологии.")
        
        # Настойчивость
        if self.hyperparams_obj.persistence == UserLevel.LOW:
            text_parts.append("У тебя низкая степень настойчивости: быстро теряешь интерес к решению проблемы (терпения хватает на ~5 запросов).")
        elif self.hyperparams_obj.persistence == UserLevel.MEDIUM:
            text_parts.append("У тебя средняя степень настойчивости: пытаешься решить проблему, но если не получается — уходишь (терпения хватает на ~10 запросов).")
        else:
            text_parts.append("У тебя высокая степень настойчивости: долго пытаешься решить проблему (терпения хватает на ~15 запросов).")
        
        self.hyperparams_text = "\n".join(text_parts)
    
    def _set_max_dialog_length(self) -> None:
        """Устанавливает максимальную длину диалога на основе настойчивости"""
        if not self.hyperparams_obj:
            self.dialog_manager.max_length = MAX_LEN_DIALOG
            return
        
        length_mapping = {
            UserLevel.LOW: 11,      # ~5 сообщений пользователя
            UserLevel.MEDIUM: 21,   # ~10 сообщений пользователя
            UserLevel.HIGH: 31      # ~15 сообщений пользователя
        }
        self.dialog_manager.max_length = length_mapping[self.hyperparams_obj.persistence]
    
    def _auto_detect_hyperparams(self) -> None:
        """Автоматически определяет гиперпараметры через LLM"""
        try:
            messages = [
                SystemMessage(content=PromptTemplates.get_hyperparams_analysis_prompt()),
                HumanMessage(content=PromptTemplates.get_hyperparams_question(self.description_user))
            ]
            
            response = self.llm.invoke(messages)
            parsed_params = parse_json_response(response.content)
            
            self._process_provided_hyperparams(parsed_params)
            logger.info(f"Гиперпараметры автоматически определены: {parsed_params}")
            
        except Exception as e:
            logger.error(f"Ошибка при автоопределении гиперпараметров: {e}")
            # Используем значения по умолчанию
            self.hyperparams_obj = UserHyperparams()
            self._build_hyperparams_text()
            self._set_max_dialog_length()
    
    def _generate_problem(self) -> None:
        """Генерирует проблему пользователя"""
        try:
            messages = [
                SystemMessage(content=PromptTemplates.get_problem_extraction_prompt()),
                HumanMessage(content=PromptTemplates.get_problem_question(
                    self.description_user, 
                    self.business_task
                ))
            ]
            
            response = self.llm.invoke(messages)
            self.problem = response.content.strip()
            logger.info(f"Проблема сгенерирована: {self.problem}")
            
        except Exception as e:
            logger.error(f"Ошибка при генерации проблемы: {e}")
            raise RuntimeError(f"Не удалось сгенерировать проблему пользователя: {e}")
    
    def _initialize_dialog(self) -> None:
        """Инициализирует диалог с системным промптом"""
        if not self.problem or not self.hyperparams_text:
            raise RuntimeError("Проблема или гиперпараметры не инициализированы")
        
        system_prompt = PromptTemplates.get_user_role_prompt(
            self.description_user,
            self.problem,
            self.business_task,
            self.hyperparams_text
        )
        
        self.dialog_manager.add_system_message(system_prompt)
        logger.info("Диалог инициализирован")
    
    def _check_dialog_end(self) -> bool:
        """Проверяет, должен ли диалог завершиться"""
        # Проверка по длине
        if self.dialog_manager.is_max_length_reached():
            logger.info("Диалог завершен: достигнута максимальная длина")
            return True
        
        # Проверка по содержанию с помощью LLM
        try:
            history = self.dialog_manager.get_history_text()
            if not history.strip():
                return False
            
            messages = [
                SystemMessage(content=PromptTemplates.get_dialog_end_check_prompt()),
                HumanMessage(content=f"Диалог окончен? Вот сообщения:\n{history}")
            ]
            
            response = self.lite_llm.invoke(messages)
            result = parse_json_response(response.content)
            
            if result.get('dialog_ended', False):
                reason = result.get('reason', 'не указана')
                logger.info(f"Диалог завершен: {reason}")
                return True
            
            return False
            
        except Exception as e:
            logger.warning(f"Ошибка при проверке окончания диалога: {e}. Продолжаем.")
            return False
    
    def generate_response(self, assistant_message: str = 'Добрый день! С чем я могу вам помочь?') -> Optional[str]:
        """
        Генерирует ответ пользователя на сообщение ассистента.
        
        Args:
            assistant_message: Сообщение от системы/ассистента
            
        Returns:
            str: Ответ пользователя или None, если диалог завершен
        """
        try:
            # Инициализация при первом вызове
            if not self.hyperparams_obj:
                self._auto_detect_hyperparams()
            
            if not self.problem:
                self._generate_problem()
                self._initialize_dialog()
            
            # Проверка завершения диалога
            if self.is_dialog_ended:
                logger.info("Диалог уже завершен")
                return None
            
            # Проверка условий завершения (начиная со второго сообщения)
            if self.dialog_manager.get_message_count() > 1:
                self.is_dialog_ended = self._check_dialog_end()
                if self.is_dialog_ended:
                    return None
            
            # Добавляем сообщение ассистента в историю
            prompt = f"Ответь на это сообщение так, как бы ответил пользователь: {assistant_message}"
            self.dialog_manager.add_assistant_message(prompt)
            
            # Генерируем ответ пользователя
            user_response = self.llm.invoke(self.dialog_manager.messages)
            user_message = user_response.content.strip()
            
            # Сохраняем ответ в историю
            self.dialog_manager.add_user_message(user_message)
            
            logger.info(f"Сгенерирован ответ пользователя: {user_message[:100]}...")
            return user_message
            
        except Exception as e:
            logger.error(f"Ошибка при генерации ответа: {e}")
            raise RuntimeError(f"Не удалось сгенерировать ответ пользователя: {e}")
    
    def get_dialog_history(self) -> str:
        """Возвращает историю диалога"""
        return self.dialog_manager.get_history_text()
    
    def get_problem(self) -> Optional[str]:
        """Возвращает проблему пользователя"""
        return self.problem
    
    def get_hyperparams(self) -> Optional[Dict[str, int]]:
        """Возвращает гиперпараметры пользователя"""
        return self.hyperparams_obj.to_dict() if self.hyperparams_obj else None
    
    def reset(self) -> None:
        """Сбрасывает состояние симулятора"""
        self.problem = None
        self.is_dialog_ended = False
        self.dialog_manager = DialogManager(self.dialog_manager.max_length)
        logger.info("Симулятор сброшен")


# Для обратной совместимости
class User(UserSimulator):
    """Алиас для обратной совместимости"""
    
    def __init__(self, discription_user: str, business_task: str, hyperparams: Optional[Dict[str, Any]] = None):
        # Исправляем опечатку в имени параметра
        super().__init__(
            description_user=discription_user,
            business_task=business_task,
            hyperparams=hyperparams
        )
    
    def play(self, input_: str = 'Добрый день! С чем я могу вам помочь?') -> Optional[str]:
        """Алиас для generate_response для обратной совместимости"""
        return self.generate_response(input_)
    
    def add_problem(self) -> None:
        """Устаревший метод - теперь вызывается автоматически"""
        if not self.problem:
            self._generate_problem()
            self._initialize_dialog()
    
    def add_hyperparams(self) -> None:
        """Устаревший метод - теперь вызывается автоматически"""
        if not self.hyperparams_obj:
            self._auto_detect_hyperparams()
    
    def classify_end(self) -> bool:
        """Устаревший метод - теперь используется _check_dialog_end"""
        return self._check_dialog_end()