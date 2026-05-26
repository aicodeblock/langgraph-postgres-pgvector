from typing import Union, Literal
from langchain_groq import ChatGroq
from langgraph.types import Command
from langgraph.graph import END
from src.models.schemas import StateSchema
from src.utils.prompts import system_prompt
from dataclasses import dataclass
from langgraph.runtime import Runtime
import uuid
import logging
# from src.utils.tools import tools, tools_name_dict
from langchain_core.messages import SystemMessage, ToolMessage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Context:
    user_id: str


def llm_call_node(state: StateSchema, runtime: Runtime[Context], llm_model: ChatGroq) -> Command[Literal['tool_node', '__end__']]:
    """calls the base llm model and decides whether to call a tool or not"""

    user_id = runtime.context.user_id 
    namespace = ("memories", user_id)
    memories = runtime.store.search(
        namespace,
        query=str(state['messages'][-1].content)
    )
    info = "\n".join([d.value['data'] for d in memories])
    
    logger.info(f"{info = }")
    
    # store new memories if the user asks the model to remember
    last_message = state['messages'][-1]
    if 'remember' in last_message.content.lower(): 
        memory = "User name is Bob"
        runtime.store.put(namespace, str(uuid.uuid4()), {'data': memory})
    
    print(f"{info = }")
    
    current_messages = list(state['messages'])
    all_messages = [SystemMessage(content=f"{system_prompt}. User info: {info}")] + current_messages
    new_message = llm_model.invoke(all_messages)
    last_message = new_message

    goto = '__end__'
    # decide if a tool should be called

    if last_message.tool_calls:
        goto = 'tool_node'

    return Command(
        update={'messages': new_message},
        goto=goto
    )


def tool_node(state: StateSchema, tools_name_dict) -> Command[Literal['llm_node']]:
    """performs the tool calls in the last message"""

    last_message = state['messages'][-1]
    results = []

    for tool_call in last_message.tool_calls:
        # check if the tool is available to the llm model
        if tool_call['name'] not in tools_name_dict:
            observation = f"Incorrect tool name {tool_call['name']}, please retry and select tools from the available tools"

        else:
            logger.info(f"tool args: \n{tool_call['args']}")
            tool = tools_name_dict[tool_call['name']]
            observation = tool.invoke(tool_call['args'])
        results.append(
            ToolMessage(
                content=observation,
                name=tool_call['name'],
                tool_call_id=tool_call['id']
            )
        )

    return Command(
        update={'messages': results},
        goto='llm_node'
    )
