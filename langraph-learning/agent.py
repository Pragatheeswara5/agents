from langgraph.graph import MessagesState, StateGraph, START, END
from dotenv import load_dotenv
import os
from openai import OpenAI
from tools import multiply, subtract, add, divide
import json
from langchain_core.messages import AIMessage
from langgraph.prebuilt import ToolNode, tools_condition
# from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import HumanMessage

state = MessagesState(messages=[])

load_dotenv()

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key=os.getenv("OLLAMA_API_KEY")
)

tools = [
    {
        "type":"function",
        "function": {
            "name":"multiply",
            "description":"Multiply two numbers",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number"},
                    "b":{"type":"number"}
                },
                "required":["a", "b"]
            }
        }
    },
    {
        "type":"function",
        "function": {
            "name":"subtract",
            "description":"Subtract second number from first number",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number"},
                    "b":{"type":"number"}
                },
                "required":["a", "b"]
            }
        }
    },
    {
        "type":"function",
        "function": {
            "name":"add",
            "description":"Add two numbers",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number"},
                    "b":{"type":"number"}
                },
                "required":["a", "b"]
            }
        }
    },
    {
        "type":"function",
        "function": {
            "name":"divide",
            "description":"Divide two numbers",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number"},
                    "b":{"type":"number"}
                },
                "required":["a", "b"]
            }
        }
    }
]

class AgentState(MessagesState):
    user_name: str
    interests: Annotated[list[str], operator.add]
    task_status: str
    next_step: str
    task_completed: bool
    workflow: str
    retry_count: int

def chatbot(state: AgentState):
    
    messages = []
    
    messages.insert(
        0,
        {
            "role": "system",
            "content": """
            You are a helpful AI agent.
            
            When a tool returns error:
            1) Analyze why the tool failed.
            2) Do not repeat the same operation if the error is permanent.
            3) Retry only is the error is temporary and retrying is safe.
            4) Never invent a successful result.
            5) Explain the problem clearly to the user.
            """
        }
    )

    for msg in state["messages"]:
        if msg.type == "human":
            messages.append({
                "role": "user",
                "content": msg.content
            })

        elif msg.type == "ai":
            if msg.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["args"])
                            }
                        }
                        for call in msg.tool_calls
                    ]
                })
            else:
                messages.append({
                    "role": "assistant",
                    "content": msg.content or ""
                })

        elif msg.type == "tool":
            messages.append({
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": str(msg.content)
            })
        
    if state["workflow"] == "math":
        selected_tools = tools
    else:
        selected_tools = None
        
    if selected_tools:  
        response = client.chat.completions.create(
            model="qwen3.5:4b",
            messages = messages,
            tools=tools,
            tool_choice="auto"
            )
    else:
        response = client.chat.completions.create(
            model="qwen3.5:4b",
            messages=messages
        )
    assistant_message = response.choices[0].message
    
    if assistant_message.tool_calls:
        return {
            "messages": [
                AIMessage(
                    content=assistant_message.content or "",
                    tool_calls=[
                        {
                            "name":call.function.name,
                            "args":json.loads(call.function.arguments),
                            "id":call.id,
                        }
                        for call in assistant_message.tool_calls
                    ]
                )
            ]
            
        }
    else:
        return {
            "messages": [
                AIMessage(content=assistant_message.content or "")
            ]
        }
        
available_tools = [multiply, add, subtract, divide]

def retry_handler(state: AgentState):
    current_count = state.get("retry_count", 0)
    new_count = current_count + 1
    
    print(f"Retry count: {new_count}")

    return {"retry_count": new_count}

def route_after_node(state: AgentState):
    return state["next_step"]

def handle_tool_errors(error: Exception) -> str:
    return f"Tool execution failed: {str(error)}"

math_tool_node = ToolNode([multiply, add, subtract, divide], handle_tool_errors=handle_tool_errors)

def guarded_tool_node(state: AgentState):
    if state.get("workflow") != "math":
        raise PermissionError(
            "Math tools are only available on the math workflow"
        )
    
    return math_tool_node.invoke(state)

def route_request(state: AgentState):
    if state.get("task_completed", False):
        return "end"
    
    last_user_message = next(
        msg.content.lower()
        for msg in reversed(state["messages"])
        if isinstance(msg, HumanMessage)
    )
    
    if any(
        word in last_user_message
        for word in ["calculate", "multiply", "add", "subtract", "divide"]
    ):
        return "math"

    return "general"

def math_node(state: AgentState):
    print("Math node executed")
    return {
        "workflow": "math"
        }

def general_node(state: AgentState):
    print("General node executed")
    return {
        "workflow" : "general"
        }

graph_builder = StateGraph(AgentState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("math_node", math_node)
graph_builder.add_node("general_node", general_node)
graph_builder.add_node("tools", guarded_tool_node)

graph_builder.add_conditional_edges(
    START,
    route_request,
    {
        "math" : "math_node",
        "general" : "general_node"
    }
)

graph_builder.add_edge("math_node", "chatbot")
graph_builder.add_edge("general_node", "chatbot")

graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")

with SqliteSaver.from_conn_string("agent_memory.sqlite") as checkpointer:
    
    graph = graph_builder.compile(
        checkpointer=checkpointer
    )

    config = {
        "configurable": {
            "thread_id": "guard_test_15"
        }
    }
    
    result = graph.invoke(
        {
            "messages": [
                {"role": "user", "content": "Divide 20 by 0 using the divide tool."}
            ],
            "user_name": "",
            "interests": [],
            "task_status": "",
            "next_step": "",
            "task_completed": False,
            "workflow": ""
        },
        config=config
    )

    print(result["messages"][-1].content)