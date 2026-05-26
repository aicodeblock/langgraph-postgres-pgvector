import os
from contextlib import ExitStack
from functools import partial
from dotenv import load_dotenv
from src.models.schemas import StateSchema
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START
from src.utils.tools import tools
from src.utils.nodes import tool_node, llm_call_node, Context
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
_ = load_dotenv()

base_model = ChatGroq(
    api_key=os.getenv('GROQ_API_KEY'),  # type: ignore
    model=os.getenv('MODEL_NAME'),
    name='base_llm_mode',
    temperature=0.5,
)


class AgentBuilder:
    """builds an agent with LangGraph"""

    def __init__(self, llm_node=llm_call_node, tool_node=tool_node, chat_model=base_model, tools=tools) -> None:
        self.llm_node = llm_node
        self.tool_node = tool_node
        self.tools = tools
        self.tools_name_dict = {tool.name: tool for tool in self.tools}
        self.chat_model = chat_model.bind_tools(self.tools)
        self._exit_stack = ExitStack()

    def createAgent(self):
        os.environ['LANGSMITH_API_KEY'] = os.environ.get(
            'LANGSMITH_API_KEY') or ''
        os.environ['LANGSMITH_PROJECT'] = os.environ.get(
            'LANGSMITH_PROJECT') or ''
        os.environ['LANGSMITH_TRACING_V2'] = 'true'

        graph_builder = StateGraph(StateSchema)
        graph_builder.add_node('llm_node', partial(
            self.llm_node,
            llm_model=self.chat_model
        ))
        graph_builder.add_node('tool_node', partial(
            self.tool_node,
            tools_name_dict=self.tools_name_dict
        ))

        graph_builder.add_edge(START, 'llm_node')

        checkpointer = InMemorySaver()
        graph = graph_builder.compile(checkpointer=checkpointer)

        return graph

    def createAgent_postgres(self):
        os.environ['LANGSMITH_API_KEY'] = os.environ.get(
            'LANGSMITH_API_KEY') or ''
        os.environ['LANGSMITH_PROJECT'] = os.environ.get(
            'LANGSMITH_PROJECT') or ''
        os.environ['LANGSMITH_TRACING_V2'] = 'true'

        store = self._exit_stack.enter_context(
            PostgresStore.from_conn_string(os.getenv('DB_URI', ''))
        )
        checkpointer = self._exit_stack.enter_context(
            PostgresSaver.from_conn_string(os.getenv('DB_URI', ''))
        )

        store.setup()
        checkpointer.setup()

        graph_builder = StateGraph(StateSchema, context_schema=Context)
        graph_builder.add_node('llm_node', partial(
            self.llm_node,
            llm_model=self.chat_model
        ))
        graph_builder.add_node('tool_node', partial(
            self.tool_node,
            tools_name_dict=self.tools_name_dict
        ))

        graph_builder.add_edge(START, 'llm_node')

        graph = graph_builder.compile(
            checkpointer=checkpointer, store=store)

        return graph
