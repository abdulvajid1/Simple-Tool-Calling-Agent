from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_model import OpenAIGPT
from langchain.tools import tool
from typing import Annotated
from langchain_core.messages import HumanMessage, AnyMessage, ToolMessage
from langgraph.graph import add_messages
from langgraph.prebuilt import tools_condition
import uuid

model = OpenAIGPT()

# Tools
@tool
def calculate(expression: str) -> int:
    """Arithematic calculation of expression
    expression: mathematical expression in python language
    eg: "(15 - 5) / 100*10"
    This method can calculate """
    
    return eval(expression)

func_map = {
    'calculate': calculate,
}

model_with_tool = model.bind_tools([calculate])    


class State(MessagesState):
    pass    

def chat_node(state):
    messages = state['messages']
    response = model_with_tool.invoke(messages)
    return {'messages': response}

def tool_execute(state: State):
    last_message = state['messages'][-1]
    json_tool = last_message.tool_calls[0]
    func_name = json_tool.get('name')
    args = json_tool.get('args')
    function = func_map[func_name]
    tool_output = function.invoke(input=args)
    return {'messages': [ToolMessage(f"{tool_output}", tool_call_id=f"{uuid.uuid4()}")]}


graph = StateGraph(State)

graph.add_node('chat_node', chat_node)
graph.add_node('tool_node', tool_execute)
graph.set_entry_point('chat_node')
graph.add_conditional_edges('chat_node', tools_condition, path_map={'tools': 'tool_node', '__end__': END})
graph.add_edge('tool_node', 'chat_node')
graph.set_finish_point('chat_node')

graph = graph.compile()


if __name__ == '__main__': 
    for msg in  graph.invoke({'messages': HumanMessage(input('enter user prompt'))})['messages']:
        msg.pretty_print()