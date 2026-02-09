from langchain.agents import AgentExecutor
from langchain.agents import Tool, AgentType
from langchain.tools import StructuredTool
from langchain.agents import initialize_agent
from sklearn.metrics.pairwise import cosine_similarity
from numpy import dot
from numpy.linalg import norm
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.chat_models.gigachat import GigaChat as GigaChat_langchain
from langchain.prompts import ChatPromptTemplate
import logging
import os
#from langchain_anthropic import ChatAnthropic
#import anthropic
#import httpx
#from httpx_socks import SyncProxyTransport
import dotenv

assert dotenv.load_dotenv('../../../.env')

token = os.getenv('GIGACHAT_TOKEN')
llm = GigaChat_langchain(credentials=token, verify_ssl_certs=False, scope = 'GIGACHAT_API_CORP', model = 'GigaChat-2-Max')

def init_agent(history, tools):
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        #prompt=ChatPromptTemplate.from_messages(history),
        prompt=history,
        max_iterations=5,
        handle_parsing_errors=True
    )


def cust_dev():
    start_message = f'''Добрый день!
    Мы изучаем сильные и слабые стороны внедряемого ai-решения. Ваше экспертное мнение крайне важно!
    Сегодня мы вместе попробуем вспомнить и структурно описать ваш опыт использования этого ai-решения, вы поделитесь ожиданиями и впечатлениями.

    Наш диалог построим в формате дружелюбного интерьвью: я буду задавать наводящие вопросы, а вы рассказывать истории / делиться опытом в ответ на них.
    Обращу внимание, что сейчас мы обсуждаем ТОЛЬКО ВАШ пользовательский опыт!

    Если Вы готовы, пожалуйста, подскажите, {query_bussines_start}
    '''    
    history_expert_1 = [Messages(role=MessagesRole.SYSTEM,content=SYSTEM_PROMPT_EXPERT_1) ]
    history_expert_2 = [Messages(role=MessagesRole.SYSTEM,content=SYSTEM_PROMPT_EXPERT_2) ]
    history_manager = [Messages(role=MessagesRole.SYSTEM,content=SYSTEM_PROMPT_MANAGER) ,
                    Messages(role=MessagesRole.ASSISTANT,content=start_message)]
    history_user = [Messages(role=MessagesRole.SYSTEM,content=sys_pers_with_history) ]


    answer_assistant = start_message
    #answer_detector = ''
    while 'Final Answer' not in answer_assistant:
        print('MANAGER:')
        print(answer_assistant, end = '\n---------\n')
        history_user.append(Messages(role=MessagesRole.USER, content=answer_assistant))
        response_user = giga.chat(Chat(messages = history_user))
        answer_user = response_user.choices[0].message.content 
        print('USER:')
        print(answer_user, end = '\n---------\n')
        history_user.append(Messages(role=MessagesRole.ASSISTANT, content=answer_user))


        answer_expert_1 = init_agent(history_expert_1, tools_1).run(answer_user)
        answer_expert_2 = init_agent(history_expert_2, tools_2).run(answer_user)

        concat_experts = f'''Интервьируемый пользоватлель сказал: {answer_user}
        
        Интервьер 1(наш коллега) сказал: {answer_expert_1}
        
        Интервьер 2(наш коллега) сказал: {answer_expert_2}

        Если есть хотя бы один вопрос от наших коллег - интервьеров, уточняющий опыт пользователя, то необходимо его ретраслировать на пользователя.
        Если оба коллеги задали уточняющие вопросы, их нужно объединить и ретраслировать на пользователя.
        Если уточняющих вопросов нет, то необходимо воспользоваться **Планом интервью** и задать вопрос пользователю по следующей теме.

        Итак, есть ли уточняющие вопросы и какой вопрос следует задать пользователю?
        '''

        answer_assistant = init_agent(history_manager, tools_manager).run(concat_experts)

        history_expert_1.append(Messages(role=MessagesRole.USER, content=concat_experts))
        history_expert_2.append(Messages(role=MessagesRole.USER, content=concat_experts))
        history_manager.append(Messages(role=MessagesRole.USER, content=concat_experts))
        history_expert_1.append(Messages(role=MessagesRole.ASSISTANT, content=answer_assistant))
        history_expert_2.append(Messages(role=MessagesRole.ASSISTANT, content=answer_assistant))
        history_manager.append(Messages(role=MessagesRole.ASSISTANT, content=answer_assistant))
        '''
        resolution = giga.chat(
            Chat(
                messages=[Messages(
                role=MessagesRole.SYSTEM,
                content='Твоя задача - классификация фразы на "конец диалога" и "Уточняющий вопрос"'
            ),
                Messages(
                role=MessagesRole.USER,
                content=answer_assistant,
            )
        ],
            functions=[schema],
            function_call={'name': 'format_instructions'}
        ))
        answer_detector = resolution.choices[0].message.function_call.arguments['phrase_type']
        print('DETECKTOR:')
        print(answer_detector, end = '\n---------\n')'''