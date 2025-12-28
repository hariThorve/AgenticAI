# defining tools and models
import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from typing import TypedDict, Annotated, Literal
import operator
load_dotenv()



model=init_chat_model(
    "gemini-2.0-flash",
    model_provider="google_genai",
    api_key=os.getenv("GOOGLE_GENERATIVE_AI")
)

# creating tools

@tool
def multiply(a: int, b: int)-> int:
    """
    Multiply `a` and `b`
    Args: 
        a: First argument
        b: Second argument
    """

    return a*b

@tool
def divide(a:int, b:int) -> int:
    """
    Divide `a` and `b`
    Args: 
        a: First argument
        b: Second argument
    """
    return a/b


# Augment llm with tools

tools = [multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

# Defining state
# graph state is used to store messages and number of llm calls

class Messages(TypedDict):
    messages: Annotated[list[AnyMessage],operator.add]
    llm_calls: int

# Declare model node
# model node is used to call llm and decide whether to call llm or not 

def llm_call(state: dict):
    return {
        "messages":[
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="You are a helpful assistant tasked with performing arithmetic on a set of inputs."
                    )
                ] + state["messages"]
            )
        ], 
        "llm_calls": state.get('llm_calls', 0)+1
    }

# Define tool Nodes
# used to call tools and return results

def tool_node(state:dict):
    """Perform the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

# Defining end logic
# The conditional edge function is used to route to the tool node or end based upon whether the LLM made a tool call.
def should_continue(state: Messages) -> Literal["tool_node", END]: # either call tool_node or End
    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END
