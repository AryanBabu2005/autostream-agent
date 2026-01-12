# AutoStream AI Agent 

A conversational AI agent built for **AutoStream** (a fictional SaaS company) that qualifies leads and answers product questions using RAG (Retrieval-Augmented Generation).

## Features
- **Intent Recognition:** Distinguishes between casual greetings, product inquiries, and high-intent buying signals.
- **RAG-Powered:** Answers questions about pricing and policies using a local knowledge base.
- **Lead Capture Tool:** Collects Name, Email, and Platform from interested users and executes a mock CRM function.
- **Context Awareness:** Maintains conversation state to handle multi-turn data collection.

## Tech Stack
- **Language:** Python 3.12
- **Orchestration:** LangGraph (Stateful Agent)
- **LLM:** Google Gemini 2.0 Flash (via `langchain-google-genai`)
- **Vector Store:** ChromaDB (Local RAG)

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd autostream-agent

**Why LangGraph?**
I chose LangGraph over standard LangChain chains or AutoGen because this specific workflow requires strict control over state transitions.

**Cyclic Workflow:** The "Lead Capture" phase is a loop. The agent must repeatedly check if it has all three required pieces of information (Name, Email, Platform). If data is missing, it loops back to ask again. LangGraph handles these cycles natively, whereas linear chains cannot.

**State Persistence:** The AgentState object allows us to persist context (e.g., "The user just said they want to buy") across multiple turns, preventing the bot from forgetting the goal mid-conversation.

**Explicit Routing:** We use conditional edges to route "Inquiries" to RAG and "High Intent" to the Lead Capture node, ensuring the bot never searches the database when it should be closing a sale.

**WhatsApp Integration Strategy**
To deploy this agent on WhatsApp, I would use the Meta Cloud API (WhatsApp Business API) with a Webhook architecture:

**Endpoint:** Host the agent (e.g., using FastAPI or Flask) on a server (AWS/Render).

**Webhook:** Configure a Webhook URL in the Meta Developer Portal. When a user sends a message on WhatsApp, Meta sends a JSON POST request to this URL.

**Processing:**

The generic main.py loop is replaced by an API endpoint (/webhook).

The incoming user ID (phone number) is used as the thread_id in LangGraph to maintain separate conversation states for different users.

**Response:** The agent processes the input, and the response is sent back via an HTTP POST request to the https://graph.facebook.com/v17.0/{phone_number_id}/messages endpoint.

# Conceptual Webhook Logic
@app.post("/webhook")
async def receive_whatsapp(request: Request):
    data = await request.json()
    user_msg = data['entry'][0]['changes'][0]['value']['messages'][0]['text']['body']
    user_phone = data['entry'][0]['changes'][0]['value']['messages'][0]['from']
    
    # Run Agent with specific thread_id for this user
    response = agent.invoke({"messages": [user_msg]}, config={"configurable": {"thread_id": user_phone}})
    
    # Send response back to WhatsApp API
    send_whatsapp_message(user_phone, response['messages'][-1].content)
    return {"status": "success"}

## 🎥 Demo Video
[Click here to watch the demo video](https://drive.google.com/file/d/1xIQxHqeyLHTrjzm_1I53Uoo3ukZnJIzp/view?usp=sharing)