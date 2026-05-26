from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages


class StateSchema(TypedDict):
    """The state/schema of the graph"""

    messages: Annotated[Sequence[BaseMessage], add_messages]
