"""
Агент для анализа целевой аудитории на основе истории чатов.
"""
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from datetime import datetime

from .utils import setup_logging, parse_json_response
from .config import SEGMENT_JSON_SCHEMA
from .base_agent import BaseAudienceAgent, AgentState

logger = setup_logging()
agent = BaseAudienceAgent(logger)


def segment_audience(state: AgentState) -> AgentState:
    """Создает сегменты целевой аудитории на основе истории сообщений."""
    
    logger.info("=" * 80)
    logger.info("ЭТАП 2: Сегментация аудитории")
    logger.info("=" * 80)
    logger.info(f"Требуется создать сегментов: {state['count_segments']}")
    
    prompt = f"""На основе анализа бизнес-задачи определи сегменты целевой аудитории. Определи {state['count_segments']} сегментов.

Анализ: {state['analysis']}

Для каждого сегмента укажи в формате JSON:
- название сегмента
- демографические характеристики (возраст, пол, доход, образование)
- психографические характеристики (интересы, ценности, образ жизни)
- болевые точки и потребности
- поведенческие паттерны
- приоритетность сегмента (высокая/средняя/низкая)

Ответь ТОЛЬКО валидным JSON-массивом без дополнительных комментариев.
"""
    
    # Добавляем информацию о истории чатов
    add_prompt = (
        f"Свой ответ составь ТОЛЬКО на основе этих переданных тебе примеров диалогов клиентов. "
        f"Проанализируй данный диалог и определи сегмент клиента, который мог написать эти сообщения. "
        f"Вот сообщения: {state['history_chats']}."
    )
    prompt = prompt + "\n\n" + add_prompt
    
    logger.info("Отправка запроса к GigaChat для сегментации...")
    
    try:
        messages = [
            SystemMessage(
                content=f"Ты эксперт по сегментации и профилированию целевой аудитории. "
                       f"Отвечай только валидным JSON. Формат JSON: {SEGMENT_JSON_SCHEMA}"
            ),
            HumanMessage(content=prompt)
        ]
        
        response = agent.llm.invoke(messages)
        logger.info(f"Получен ответ от GigaChat, длина: {len(response.content)} символов")
        
        # Парсим JSON из ответа
        try:
            segments = parse_json_response(response.content, logger)
            logger.info(f"✓ Успешно распарсено сегментов: {len(segments)}")
            
            for i, segment in enumerate(segments, 1):
                segment_name = segment.get('название_сегмента', 'Без названия')
                logger.info(f"  Сегмент {i}: {segment_name}")
                
        except Exception as e:
            logger.error(f"✗ Ошибка парсинга JSON: {str(e)}")
            segments = []
        
        result = {
            **state,
            "segments": segments,
            "messages": [{"role": "segmentation", "content": response.content}]
        }
        
        logger.info("✓ Этап 2 завершен успешно")
        return result
        
    except Exception as e:
        logger.error(f"✗ Ошибка на этапе сегментации: {str(e)}", exc_info=True)
        raise


def create_audience_agent(use_parallel: bool = True):
    """Создает и компилирует LangGraph агента.
    
    Args:
        use_parallel: True для параллельной обработки, False для батча
        
    Returns:
        Скомпилированный граф агента
    """
    
    logger.info("Создание графа агента...")
    logger.info(f"Режим обработки: {'Параллельный' if use_parallel else 'Батч'}")
    
    workflow = StateGraph(AgentState)
    
    # Добавляем узлы
    workflow.add_node("segment", segment_audience)
    
    # Выбираем способ обработки сегментов
    if use_parallel:
        workflow.add_node("create_profiles", agent.process_segments_parallel)
    else:
        workflow.add_node("create_profiles", agent.process_segments_batch)
    
    # Определяем маршруты
    workflow.set_entry_point("segment")
    workflow.add_edge("segment", "create_profiles")
    workflow.add_edge("create_profiles", END)
    
    logger.info("✓ Граф агента успешно создан")
    
    return workflow.compile()


def run_audience_analysis(
    history_chats: list = None,
    business_task: str = ' ',
    count_segments: int = None,
    use_parallel: bool = True
) -> dict:
    """
    Запускает анализ целевой аудитории на основе истории чатов.
    
    Args:
        history_chats: Список сообщений из истории чатов (одно сообщение на элемент)
        business_task: Описание бизнес-задачи (опционально)
        count_segments: Количество сегментов (если не указано, берется из длины history_chats)
        use_parallel: True для параллельной обработки, False для батча
    
    Returns:
        Словарь с результатами анализа
    """
    history_chats = history_chats or []
    
    # Ограничение: одна история сообщений = один сегмент = один персонаж
    if count_segments is None:
        count_segments = len(history_chats)
    
    logger.info("\n" + "=" * 80)
    logger.info("ЗАПУСК АНАЛИЗА ЦЕЛЕВОЙ АУДИТОРИИ")
    logger.info("=" * 80)
    logger.info(f"Количество сегментов: {count_segments}")
    logger.info(f"Режим обработки: {'Параллельный' if use_parallel else 'Батч'}")
    logger.info(f"Длина бизнес-задачи: {len(business_task)} символов")
    
    start_time = datetime.now()
    
    try:
        agent_graph = create_audience_agent(use_parallel=use_parallel)
        
        initial_state: AgentState = {
            "business_task": business_task,
            "count_segments": count_segments,
            "analysis": "",  # В этом агенте анализ не используется
            "input_segments": "",
            "history_chats": history_chats,
            "segments": [],
            "user_profiles": [],
            "messages": []
        }
        
        logger.info("Запуск агента...")
        result = agent_graph.invoke(initial_state)
        
        end_time = datetime.now()
        total_duration = (end_time - start_time).total_seconds()
        
        logger.info("\n" + "=" * 80)
        logger.info("АНАЛИЗ ЗАВЕРШЕН УСПЕШНО")
        logger.info("=" * 80)
        logger.info(f"Общее время выполнения: {total_duration:.2f} секунд")
        logger.info(f"Создано сегментов: {len(result.get('segments', []))}")
        logger.info(f"Создано профилей: {len(result.get('user_profiles', []))}")
        
        return result
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error("ОШИБКА ВЫПОЛНЕНИЯ АНАЛИЗА")
        logger.error("=" * 80)
        logger.error(f"Тип ошибки: {type(e).__name__}")
        logger.error(f"Сообщение: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    business_task = """
    Мы разрабатываем мобильное приложение для медитации и майндфулнес практик.
    Приложение включает:
    - Управляемые медитации от 5 до 30 минут
    - Программы для снижения стресса и улучшения сна
    - Трекинг прогресса и статистику
    - Персонализированные рекомендации на основе AI
    - Премиум подписку за 599 руб/месяц
    
    Цель: привлечь 100,000 активных пользователей в первый год.
    """
    
    import json
    
    print("🔍 Запуск анализа целевой аудитории...\n")
    print("Выберите режим обработки:")
    print("1. Параллельная обработка (быстрее, больше API вызовов)")
    print("2. Батч обработка (медленнее, один API вызов)")
    
    # Для примера используем параллельную обработку
    result = run_audience_analysis(
        business_task=business_task,
        history_chats=["Привет, хочу начать медитировать", "Какой курс посоветуете?"],
        use_parallel=True
    )
    
    print("\n" + "=" * 80)
    print("АНАЛИЗ БИЗНЕС-ЗАДАЧИ")
    print("=" * 80)
    print(result.get('analysis', 'N/A'))
    
    print("\n" + "=" * 80)
    print("СЕГМЕНТЫ АУДИТОРИИ")
    print("=" * 80)
    print(json.dumps(result['segments'], ensure_ascii=False, indent=2))
    
    print("\n" + "=" * 80)
    print("ПРОФИЛИ ПОЛЬЗОВАТЕЛЕЙ")
    print("=" * 80)
    print(json.dumps(result['user_profiles'], ensure_ascii=False, indent=2))
