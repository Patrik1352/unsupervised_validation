"""
Конфигурация для агентов анализа целевой аудитории.
"""
import os
from dotenv import load_dotenv

# Загружаем переменные окружения из корня проекта
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env_path = os.path.join(project_root, '.env')
load_dotenv(env_path)

# Настройки GigaChat
GIGACHAT_TOKEN = os.getenv("GIGACHAT_TOKEN") or os.getenv("GIGACHAT_CREDENTIALS")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_CORP")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")
GIGACHAT_VERIFY_SSL = os.getenv("GIGACHAT_VERIFY_SSL_CERTS", "False").lower() == "true"

# Параметры LLM
LLM_TEMPERATURE = 0.7
LLM_TIMEOUT = 100000

# Параметры параллельной обработки
MAX_WORKERS = 5  # Максимальное количество потоков для параллельной обработки

# Лимиты
MIN_SEGMENTS = 1
MAX_SEGMENTS = 10
DEFAULT_SEGMENTS = 3
MAX_LEN_DIALOG = 21

# Форматы JSON для промптов
SEGMENT_JSON_SCHEMA = '''{"название_сегмента": "string",
"возраст": "string",
"пол": "string",
"доход": "string",
"образование": "string",
"интересы": ["string"],
"ценности": ["string"],
"образ_жизни": "string",
"боли_и_потребности": ["string"],
"поведенческие_паттерны": ["string"],
"приоритет": "string"
}'''

USER_PROFILE_JSON_SCHEMA = '''{"имя_фамилия": "string",
"возраст": "integer",
"пол": "string",
"семейное_положение_наличие_детей": "string",
"город": "string",
"доход": "string",
"должность": "string",
"образование": "string",
"место_работы": "string",
"интересы_и_хобби": ["string"],
"ценности": ["string"],
"образ_жизни": "string",
"основная_проблема": "string",
"эмоциональное_состояние": "string",
"отношение_к_технологиям": "string",
"попытки_решения_проблемы": "string",
"триггеры_покупки": ["string"],
"сегмент": "string"
}'''


ALL_USER_FEATURES = """Пользователи никогда не пишут полностью свои проблемы, так как они могут не знать сервис, могут быть не осведомлены о всех аспектах продуката или им может быть просто лень прописывать полностью свою проблему.
Общаються они обычно короткими сообщениями.
Пример:
Как не надо:
	Ч: Как перевести деньги между физлицами без комиссии
Как надо:
	Ч: Перевод
	А: Вы хотите перевели денежные средства?
	Ч: Да
	А: Перевод будете осуществить физлицу или юрлицу 
	Ч: Физлицу
	А: Перевести можно по номеру карты
	Ч: Как перевести без комиссии
"""


# Настройки интервью
MAX_ITERATIONS = 50
DEFAULT_EXPERT_1 = "Боб Вудворд"
DEFAULT_EXPERT_2 = "Андерсон Купер"
DEFAULT_USER_PERSONA = "Владимир Познер"

# История пользователя по умолчанию
DEFAULT_USER_HISTORY = """
Я работаю журналистом уже 30 лет. 
Сталкиваюсь с проблемой организации больших массивов информации и фактчекинга.
Пробовал различные инструменты, но ничего полностью не решает мою задачу.
"""

# Начальное сообщение менеджера
START_MESSAGE = "Здравствуйте! Спасибо, что согласились поговорить с нами. Расскажите, пожалуйста, как вы сейчас решаете задачу организации информации?"

# Настройки логирования
LOG_OUTPUT_DIR = "logs"
LOG_FILE_PREFIX = "interview"
