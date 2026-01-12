import os
from dotenv import load_dotenv
from typing import Literal, TypedDict, Annotated

# LangChain / LangGraph imports
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

# Import local modules
from src.rag import get_retriever
from src.tools import mock_lead_capture

# Load API Keys
load_dotenv()

# 1. SETUP THE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest", 
    temperature=0,
    max_retries=3,
    request_timeout=30
)

# 2. DEFINE THE STATE
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str

# 3. DEFINE THE NODES

def detect_intent_node(state: AgentState):
    """
    Analyzes the user's message + context to determine intent.
    """
    messages = state["messages"]
    last_user_msg = messages[-1].content
    
    # CONTEXT CHECK: Did the bot just ask for lead info?
    if len(messages) > 1:
        last_bot_msg = messages[-2]
        # Handle list-based content from Gemini
        bot_content = ""
        if isinstance(last_bot_msg.content, str):
            bot_content = last_bot_msg.content
        elif isinstance(last_bot_msg.content, list):
            for block in last_bot_msg.content:
                if isinstance(block, dict) and "text" in block:
                    bot_content += block["text"]
        
        if isinstance(last_bot_msg, AIMessage):
            keywords = ["name", "email", "platform", "details"]
            if any(k in bot_content.lower() for k in keywords):
                return {"intent": "high_intent"}

    # Standard classification
    prompt = f"""
    You are an intent classifier for AutoStream (video editing SaaS).
    Classify the user's message into EXACTLY one of these 3 categories:
    1. "greeting" (Hi, hello, how are you)
    2. "inquiry" (Pricing, features, resolution, policies, refund)
    3. "high_intent" (I want to buy, sign me up, interested in pro plan, providing my name/email)

    User Message: "{last_user_msg}"
    
    Output ONLY the category name.
    """
    response = llm.invoke(prompt)
    intent = response.content.strip().lower()
    
    # Cleanup strictness
    if "high_intent" in intent: intent = "high_intent"
    elif "inquiry" in intent: intent = "inquiry"
    else: intent = "greeting"
    
    # --- DEBUG PRINT REMOVED FOR CLEAN OUTPUT ---
    return {"intent": intent}

def rag_response_node(state: AgentState):
    query = state["messages"][-1].content
    retriever = get_retriever()
    docs = retriever.invoke(query)
    context = "\n".join([d.page_content for d in docs])
    
    prompt = f"""
    You are a helpful support agent for AutoStream. 
    Answer the user's question using ONLY the context below.
    
    Context:
    {context}
    
    User Question: {query}
    """
    response = llm.invoke(prompt)
    return {"messages": [response]}

def lead_capture_node(state: AgentState):
    llm_with_tools = llm.bind_tools([mock_lead_capture])
    
    sys_msg = SystemMessage(content="""
    You are a sales closer for AutoStream. 
    Review the conversation history.
    
    YOUR GOAL: Collect Name, Email, and Creator Platform.
    
    1. If the user just provided the info, IMMEDIATELY call the 'mock_lead_capture' tool.
    2. If info is missing, ask for it clearly.
    3. Do NOT thank them yet, just call the tool if ready.
    """)
    
    messages = [sys_msg] + state["messages"]
    
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def greeting_node(state: AgentState):
    return {"messages": [AIMessage(content="Hi there! Welcome to AutoStream. I can help you with pricing, features, or getting started with our Pro plan.")]}

# 4. DEFINE THE GRAPH
workflow = StateGraph(AgentState)

workflow.add_node("detect_intent", detect_intent_node)
workflow.add_node("rag_handler", rag_response_node)
workflow.add_node("lead_capture", lead_capture_node)
workflow.add_node("greeting", greeting_node)
workflow.add_node("execute_tool", ToolNode([mock_lead_capture]))

workflow.set_entry_point("detect_intent")

def router(state: AgentState):
    intent = state["intent"]
    if intent == "high_intent":
        return "lead_capture"
    elif intent == "inquiry":
        return "rag_handler"
    else:
        return "greeting"

workflow.add_conditional_edges(
    "detect_intent",
    router,
    {"lead_capture": "lead_capture", "rag_handler": "rag_handler", "greeting": "greeting"}
)

def tool_check(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "execute_tool"
    return END

workflow.add_conditional_edges("lead_capture", tool_check)
workflow.add_edge("execute_tool", "lead_capture")
workflow.add_edge("rag_handler", END)
workflow.add_edge("greeting", END)

app = workflow.compile()