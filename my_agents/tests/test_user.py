"""
Unit-тесты для улучшенного кода UserSimulator
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import AIMessage

from user_refactored import (
    UserSimulator,
    UserLevel,
    UserHyperparams,
    DialogManager,
    LLMClientFactory,
    PromptTemplates,
    User
)


class TestUserLevel:
    """Тесты для enum UserLevel"""
    
    def test_user_level_values(self):
        assert UserLevel.LOW == 0
        assert UserLevel.MEDIUM == 1
        assert UserLevel.HIGH == 2


class TestUserHyperparams:
    """Тесты для dataclass UserHyperparams"""
    
    def test_default_values(self):
        params = UserHyperparams()
        assert params.talkativeness == UserLevel.MEDIUM
        assert params.correctness == UserLevel.MEDIUM
        assert params.persistence == UserLevel.MEDIUM
    
    def test_custom_values(self):
        params = UserHyperparams(
            talkativeness=UserLevel.HIGH,
            correctness=UserLevel.LOW,
            persistence=UserLevel.MEDIUM
        )
        assert params.talkativeness == UserLevel.HIGH
        assert params.correctness == UserLevel.LOW
        assert params.persistence == UserLevel.MEDIUM
    
    def test_to_dict(self):
        params = UserHyperparams(
            talkativeness=UserLevel.HIGH,
            correctness=UserLevel.LOW,
            persistence=UserLevel.MEDIUM
        )
        result = params.to_dict()
        assert result == {
            "разговорчивость": 2,
            "корректность": 0,
            "настойчивость": 1
        }


class TestDialogManager:
    """Тесты для DialogManager"""
    
    def test_initialization(self):
        manager = DialogManager(max_length=10)
        assert manager.max_length == 10
        assert len(manager.messages) == 0
    
    def test_add_system_message(self):
        manager = DialogManager()
        manager.add_system_message("Тестовое системное сообщение")
        assert len(manager.messages) == 1
        assert manager.messages[0].content == "Тестовое системное сообщение"
    
    def test_add_user_message(self):
        manager = DialogManager()
        manager.add_user_message("Привет!")
        assert len(manager.messages) == 1
    
    def test_add_assistant_message(self):
        manager = DialogManager()
        manager.add_assistant_message("Чем могу помочь?")
        assert len(manager.messages) == 1
    
    def test_get_history_text(self):
        manager = DialogManager()
        manager.add_user_message("Тестовый запрос")
        manager.add_assistant_message("Тестовый ответ")
        
        history = manager.get_history_text()
        assert "Пользователь: Тестовый запрос" in history
        assert "Ассистент: Тестовый ответ" in history
    
    def test_get_message_count(self):
        manager = DialogManager()
        assert manager.get_message_count() == 0
        
        manager.add_user_message("1")
        assert manager.get_message_count() == 1
        
        manager.add_assistant_message("2")
        assert manager.get_message_count() == 2
    
    def test_is_max_length_reached(self):
        manager = DialogManager(max_length=2)
        assert not manager.is_max_length_reached()
        
        manager.add_user_message("1")
        assert not manager.is_max_length_reached()
        
        manager.add_assistant_message("2")
        assert manager.is_max_length_reached()


class TestPromptTemplates:
    """Тесты для PromptTemplates"""
    
    def test_problem_extraction_prompt(self):
        prompt = PromptTemplates.get_problem_extraction_prompt()
        assert "эксперт" in prompt.lower()
        assert "проблем" in prompt.lower()
    
    def test_problem_question(self):
        question = PromptTemplates.get_problem_question("Описание", "Задача")
        assert "Описание" in question
        assert "Задача" in question
    
    def test_user_role_prompt(self):
        prompt = PromptTemplates.get_user_role_prompt(
            "Тестовый пользователь",
            "Проблема",
            "Бизнес-задача",
            "Параметры"
        )
        assert "Тестовый пользователь" in prompt
        assert "Проблема" in prompt
        assert "Бизнес-задача" in prompt
    
    def test_hyperparams_analysis_prompt(self):
        prompt = PromptTemplates.get_hyperparams_analysis_prompt()
        assert "JSON" in prompt
        assert "разговорчивость" in prompt
    
    def test_dialog_end_check_prompt(self):
        prompt = PromptTemplates.get_dialog_end_check_prompt()
        assert "JSON" in prompt
        assert "dialog_ended" in prompt


class TestUserSimulator:
    """Тесты для основного класса UserSimulator"""
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_initialization_valid_input(self, mock_lite, mock_main):
        """Тест успешной инициализации с валидными данными"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        simulator = UserSimulator(
            description_user="Тестовый пользователь",
            business_task="Тестовая задача"
        )
        
        assert simulator.description_user == "Тестовый пользователь"
        assert simulator.business_task == "Тестовая задача"
        assert simulator.problem is None
        assert not simulator.is_dialog_ended
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_initialization_empty_description(self, mock_lite, mock_main):
        """Тест с пустым описанием пользователя"""
        with pytest.raises(ValueError, match="description_user не может быть пустым"):
            UserSimulator(description_user="", business_task="Задача")
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_initialization_empty_business_task(self, mock_lite, mock_main):
        """Тест с пустой бизнес-задачей"""
        with pytest.raises(ValueError, match="business_task не может быть пустым"):
            UserSimulator(description_user="Пользователь", business_task="")
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_parse_level_from_int(self, mock_lite, mock_main):
        """Тест парсинга уровня из int"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        simulator = UserSimulator("Тест", "Тест")
        
        assert simulator._parse_level(0) == UserLevel.LOW
        assert simulator._parse_level(1) == UserLevel.MEDIUM
        assert simulator._parse_level(2) == UserLevel.HIGH
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_parse_level_from_string(self, mock_lite, mock_main):
        """Тест парсинга уровня из строки"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        simulator = UserSimulator("Тест", "Тест")
        
        assert simulator._parse_level("низкая") == UserLevel.LOW
        assert simulator._parse_level("средняя") == UserLevel.MEDIUM
        assert simulator._parse_level("высокая") == UserLevel.HIGH
        assert simulator._parse_level("0") == UserLevel.LOW
        assert simulator._parse_level("1") == UserLevel.MEDIUM
        assert simulator._parse_level("2") == UserLevel.HIGH
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_process_provided_hyperparams(self, mock_lite, mock_main):
        """Тест обработки предоставленных гиперпараметров"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        hyperparams = {
            'разговорчивость': 2,
            'корректность': 0,
            'настойчивость': 1
        }
        
        simulator = UserSimulator("Тест", "Тест", hyperparams=hyperparams)
        
        assert simulator.hyperparams_obj.talkativeness == UserLevel.HIGH
        assert simulator.hyperparams_obj.correctness == UserLevel.LOW
        assert simulator.hyperparams_obj.persistence == UserLevel.MEDIUM
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_set_max_dialog_length(self, mock_lite, mock_main):
        """Тест установки максимальной длины диалога"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        # Низкая настойчивость
        simulator = UserSimulator("Тест", "Тест", {'настойчивость': 0})
        assert simulator.dialog_manager.max_length == 11
        
        # Средняя настойчивость
        simulator = UserSimulator("Тест", "Тест", {'настойчивость': 1})
        assert simulator.dialog_manager.max_length == 21
        
        # Высокая настойчивость
        simulator = UserSimulator("Тест", "Тест", {'настойчивость': 2})
        assert simulator.dialog_manager.max_length == 31
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_generate_response_basic(self, mock_lite, mock_main):
        """Тест базовой генерации ответа"""
        # Создаем моки
        mock_llm = Mock()
        mock_main.return_value = mock_llm
        mock_lite.return_value = Mock()
        
        # Настраиваем ответы LLM
        mock_response_problem = Mock()
        mock_response_problem.content = "Тестовая проблема"
        
        mock_response_user = Mock()
        mock_response_user.content = "Привет!"
        
        mock_llm.invoke.side_effect = [mock_response_problem, mock_response_user]
        
        # Создаем симулятор с гиперпараметрами (чтобы не вызывать LLM для их определения)
        simulator = UserSimulator(
            "Тест", 
            "Тест",
            hyperparams={'разговорчивость': 1}
        )
        
        # Генерируем ответ
        response = simulator.generate_response("Добрый день!")
        
        assert response == "Привет!"
        assert simulator.problem == "Тестовая проблема"
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_generate_response_dialog_ended(self, mock_lite, mock_main):
        """Тест генерации ответа когда диалог завершен"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        simulator = UserSimulator("Тест", "Тест", {'разговорчивость': 1})
        simulator.is_dialog_ended = True
        
        response = simulator.generate_response("Привет")
        assert response is None
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_get_methods(self, mock_lite, mock_main):
        """Тест методов получения данных"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        simulator = UserSimulator(
            "Тест", 
            "Тест",
            hyperparams={'разговорчивость': 2}
        )
        simulator.problem = "Тестовая проблема"
        
        assert simulator.get_problem() == "Тестовая проблема"
        
        params = simulator.get_hyperparams()
        assert params['разговорчивость'] == 2
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_reset(self, mock_lite, mock_main):
        """Тест сброса симулятора"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        simulator = UserSimulator("Тест", "Тест", {'разговорчивость': 1})
        simulator.problem = "Проблема"
        simulator.is_dialog_ended = True
        simulator.dialog_manager.add_user_message("Тест")
        
        simulator.reset()
        
        assert simulator.problem is None
        assert not simulator.is_dialog_ended
        assert simulator.dialog_manager.get_message_count() == 0


class TestUserBackwardCompatibility:
    """Тесты обратной совместимости с классом User"""
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_user_class_exists(self, mock_lite, mock_main):
        """Тест что класс User доступен"""
        mock_main.return_value = Mock()
        mock_lite.return_value = Mock()
        
        user = User(
            discription_user="Тест",  # Намеренная опечатка для совместимости
            business_task="Тест"
        )
        
        assert user.description_user == "Тест"
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    def test_play_method(self, mock_lite, mock_main):
        """Тест метода play для обратной совместимости"""
        mock_llm = Mock()
        mock_main.return_value = mock_llm
        mock_lite.return_value = Mock()
        
        mock_response_problem = Mock()
        mock_response_problem.content = "Проблема"
        
        mock_response_user = Mock()
        mock_response_user.content = "Ответ"
        
        mock_llm.invoke.side_effect = [mock_response_problem, mock_response_user]
        
        user = User(
            discription_user="Тест",
            business_task="Тест",
            hyperparams={'разговорчивость': 1}
        )
        
        response = user.play("Привет")
        assert response == "Ответ"


# Интеграционные тесты
class TestIntegration:
    """Интеграционные тесты"""
    
    @patch('user_refactored.LLMClientFactory.create_main_client')
    @patch('user_refactored.LLMClientFactory.create_lite_client')
    @patch('user_refactored.parse_json_response')
    def test_full_dialog_flow(self, mock_parse, mock_lite, mock_main):
        """Тест полного потока диалога"""
        # Настройка моков
        mock_llm = Mock()
        mock_llm_lite = Mock()
        mock_main.return_value = mock_llm
        mock_lite.return_value = mock_llm_lite
        
        # Проблема
        mock_problem = Mock()
        mock_problem.content = "Хочу заказать еду"
        
        # Ответы пользователя
        mock_resp1 = Mock()
        mock_resp1.content = "Пиццу"
        
        mock_resp2 = Mock()
        mock_resp2.content = "Спасибо!"
        
        mock_llm.invoke.side_effect = [mock_problem, mock_resp1, mock_resp2]
        
        # Проверка окончания диалога
        mock_end_check = Mock()
        mock_end_check.content = '{"dialog_ended": true, "reason": "Пользователь поблагодарил"}'
        mock_llm_lite.invoke.return_value = mock_end_check
        
        mock_parse.return_value = {"dialog_ended": True, "reason": "Пользователь поблагодарил"}
        
        # Создание симулятора
        simulator = UserSimulator(
            "Студент",
            "Доставка еды",
            hyperparams={'разговорчивость': 1, 'настойчивость': 0}
        )
        
        # Диалог
        response1 = simulator.generate_response("Что хотите заказать?")
        assert response1 == "Пиццу"
        
        response2 = simulator.generate_response("Принято!")
        # Может быть либо "Спасибо!", либо None если диалог завершился
        assert response2 in ["Спасибо!", None]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
