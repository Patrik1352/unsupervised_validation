"""
Gradio-интерфейс для агентов анализа целевой аудитории из src.
В зависимости от выбранного типа ввода вызывается нужный агент.
"""
import json
import os
import sys

# Чтобы load_dotenv в модулях src искал .env в корне проекта
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

# Импортируем функции запуска каждого агента под разными именами
from src.create_users import run_audience_analysis as run_agent_from_scratch
from src.create_user_on_target_auditoru import run_audience_analysis as run_agent_from_audience
from src.create_user_on_history_chat import run_audience_analysis as run_agent_from_chat_history
from src.config import MIN_SEGMENTS, MAX_SEGMENTS, DEFAULT_SEGMENTS

# Типы агентов: (подпись в UI, значение в логику) — Gradio передаёт в функцию второй элемент
AGENT_CHOICES = [
    ("По бизнес-задаче (с нуля)", "from_scratch"),
    ("По описанию целевой аудитории", "from_audience"),
    ("По истории чатов", "from_chat"),
]


def validate_segments_count(count: int) -> int:
    """Валидирует и нормализует количество сегментов.
    
    Args:
        count: Исходное количество сегментов
        
    Returns:
        Нормализованное количество сегментов в допустимом диапазоне
    """
    if count is None:
        return DEFAULT_SEGMENTS
    return max(MIN_SEGMENTS, min(MAX_SEGMENTS, int(count)))


def validate_business_task(task: str, required: bool = True) -> tuple[bool, str]:
    """Валидирует бизнес-задачу.
    
    Args:
        task: Текст бизнес-задачи
        required: Обязательно ли поле
        
    Returns:
        Кортеж (валидно, сообщение об ошибке)
    """
    task = (task or "").strip()
    if required and not task:
        return False, "⚠ Укажите бизнес-задачу."
    return True, task


def validate_input_segments(segments: str) -> tuple[bool, str]:
    """Валидирует описание сегментов.
    
    Args:
        segments: Текст описания сегментов
        
    Returns:
        Кортеж (валидно, сообщение об ошибке)
    """
    segments = (segments or "").strip()
    if not segments:
        return False, "⚠ Укажите описание сегментов/целевой аудитории."
    return True, segments


def validate_history_chats(history_text: str) -> tuple[bool, list | str]:
    """Валидирует историю чатов.
    
    Args:
        history_text: Текст истории чатов (одно сообщение на строку)
        
    Returns:
        Кортеж (валидно, список сообщений или сообщение об ошибке)
    """
    lines = [s.strip() for s in (history_text or "").strip().split("\n") if s.strip()]
    if not lines:
        return False, "⚠ Введите историю сообщений (одно сообщение на строку)."
    return True, lines


def format_result(result: dict) -> str:
    """Форматирует результат работы агента для отображения.
    
    Args:
        result: Словарь с результатами анализа
        
    Returns:
        Отформатированная строка для отображения
    """
    parts = []
    
    if result.get("analysis"):
        parts.append("## Анализ бизнес-задачи\n" + result["analysis"])
    
    if result.get("segments"):
        parts.append("\n## Сегменты аудитории\n" + json.dumps(
            result["segments"], ensure_ascii=False, indent=2
        ))
    
    if result.get("user_profiles"):
        parts.append("\n## Профили пользователей\n" + json.dumps(
            result["user_profiles"], ensure_ascii=False, indent=2
        ))
    
    if not parts:
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    return "\n".join(parts)


def run_agent(
    agent_type: str,
    business_task: str,
    count_segments: int,
    input_segments: str,
    history_chats_text: str,
    use_parallel: bool,
) -> str:
    """Выбирает и запускает нужного агента по agent_type, возвращает результат для отображения.
    
    Args:
        agent_type: Тип агента ("from_scratch", "from_audience", "from_chat")
        business_task: Описание бизнес-задачи
        count_segments: Количество сегментов
        input_segments: Описание сегментов (для from_audience)
        history_chats_text: История чатов (для from_chat)
        use_parallel: Использовать параллельную обработку
        
    Returns:
        Отформатированная строка с результатами или сообщение об ошибке
    """
    # Валидация и нормализация входных данных
    count_segments = validate_segments_count(count_segments)
    
    try:
        if agent_type == "from_scratch":
            # Валидация бизнес-задачи
            is_valid, task_or_error = validate_business_task(business_task, required=True)
            if not is_valid:
                return task_or_error
            
            result = run_agent_from_scratch(
                business_task=task_or_error,
                count_segments=count_segments,
                use_parallel=use_parallel,
            )
            
        elif agent_type == "from_audience":
            # Валидация бизнес-задачи и сегментов
            is_valid_task, task_or_error = validate_business_task(business_task, required=True)
            if not is_valid_task:
                return task_or_error
            
            is_valid_segments, segments_or_error = validate_input_segments(input_segments)
            if not is_valid_segments:
                return segments_or_error
            
            result = run_agent_from_audience(
                input_segments=segments_or_error,
                business_task=task_or_error,
                count_segments=count_segments,
                use_parallel=use_parallel,
            )
            
        elif agent_type == "from_chat":
            # Валидация истории чатов
            is_valid_history, history_or_error = validate_history_chats(history_chats_text)
            if not is_valid_history:
                return history_or_error
            
            # Бизнес-задача опциональна для этого типа
            is_valid_task, task_or_error = validate_business_task(business_task, required=False)
            if not is_valid_task:
                task_or_error = " "
            
            result = run_agent_from_chat_history(
                history_chats=history_or_error,
                business_task=task_or_error,
                count_segments=len(history_or_error),  # Один сегмент на сообщение
                use_parallel=use_parallel,
            )
        else:
            return "⚠ Выберите тип агента."
        
        return format_result(result)
        
    except Exception as e:
        error_type = type(e).__name__
        error_message = str(e)
        return f"❌ Ошибка: {error_type}: {error_message}"


def build_interface():
    """Создает и возвращает Gradio интерфейс."""
    with gr.Blocks(title="Агенты целевой аудитории", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            "# Агенты анализа целевой аудитории\n"
            "Выберите тип ввода — будет запущен соответствующий агент из `src`."
        )
        
        agent_type = gr.Radio(
            choices=AGENT_CHOICES,
            value="from_scratch",
            label="Тип агента",
            info="От выбора зависят поля ниже и логика запуска.",
        )
        
        business_task = gr.Textbox(
            label="Бизнес-задача",
            placeholder="Опишите продукт/сервис и целевую задачу...",
            lines=5,
        )
        
        with gr.Row():
            count_segments = gr.Number(
                label="Количество сегментов",
                value=DEFAULT_SEGMENTS,
                minimum=MIN_SEGMENTS,
                maximum=MAX_SEGMENTS,
                precision=0,
            )
            use_parallel = gr.Radio(
                choices=[("Параллельно (быстрее)", True), ("Батч (один запрос)", False)],
                value=True,
                label="Режим обработки",
                info="Параллельно (быстрее) / Батч (один запрос).",
            )
        
        input_segments = gr.Textbox(
            label="Описание сегментов / целевой аудитории",
            placeholder="Текстовое описание сегментов или типов клиентов...",
            lines=4,
            visible=False,
        )
        
        history_chats_text = gr.Textbox(
            label="История сообщений (одно сообщение на строку)",
            placeholder="Сообщение 1\nСообщение 2\n...",
            lines=6,
            visible=False,
        )
        
        def toggle_fields(choice):
            """Показывает/скрывает поля в зависимости от типа агента."""
            return (
                gr.update(visible=choice == "from_audience"),
                gr.update(visible=choice == "from_chat"),
            )
        
        agent_type.change(
            fn=toggle_fields,
            inputs=[agent_type],
            outputs=[input_segments, history_chats_text],
        )
        
        out = gr.Markdown(label="Результат")
        
        run_btn = gr.Button("Запустить агента", variant="primary")
        run_btn.click(
            fn=run_agent,
            inputs=[
                agent_type,
                business_task,
                count_segments,
                input_segments,
                history_chats_text,
                use_parallel,
            ],
            outputs=out,
        )
        
        gr.Markdown(
            "---\n"
            "**Типы агентов:**\n"
            "- **По бизнес-задаче (с нуля)** — полный пайплайн: анализ → сегменты → профили (`create_users`).\n"
            "- **По описанию целевой аудитории** — вы задаёте сегменты текстом, агент их формализует и строит профили (`create_user_on_target_auditoru`).\n"
            "- **По истории чатов** — по списку сообщений из диалогов строится один сегмент и один профиль на каждое сообщение (`create_user_on_history_chat`).\n"
        )
    return app


if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="0.0.0.0", server_port=7860)
