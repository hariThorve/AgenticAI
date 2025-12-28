# defining tools and models
import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, SystemMessage
from typing import TypedDict, Annotated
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


