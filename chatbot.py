from dotenv import load_dotenv
load_dotenv()
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


# --- State Definition ---
class State(TypedDict):
    messages: Annotated[list, add_messages]


# --- System Prompt ---
SYSTEM_PROMPT = SystemMessage(content="""You are a helpful, friendly, and intelligent AI assistant.
You provide clear, accurate, and concise responses.
You remember the context of the conversation and refer to it when relevant.
If you don't know something, you say so honestly.""")


# --- LLM ---
def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7, streaming=True)


# --- Chatbot Node ---
def chatbot_node(state: State):
    llm = get_llm()
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# --- Build Graph ---
def build_graph():
    graph_builder = StateGraph(State)
    graph_builder.add_node("chatbot", chatbot_node)
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)
    return graph_builder.compile()


graph = build_graph()


# --- Public function used by Streamlit ---
def chat(user_input: str, history: list) -> str:
    messages = []
    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))
    messages.append(HumanMessage(content=user_input))

    result = graph.invoke({"messages": messages})
    return result["messages"][-1].content
