import sys
from src.agent import app
from langchain_core.messages import HumanMessage

def main():
    print("=========================================")
    print(" AutoStream AI Agent (Type 'q' to quit)")
    print("=========================================")
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["q", "quit", "exit"]:
                print("Goodbye!")
                break
            
            inputs = {"messages": [HumanMessage(content=user_input)]}
            
            for output in app.stream(inputs, config={"recursion_limit": 10}):
                for key, value in output.items():
                    if "messages" in value:
                        last_msg = value["messages"][-1]
                        
                        # --- CLEANER PRINT LOGIC ---
                        content_to_print = ""
                        
                        # Case A: Standard String
                        if isinstance(last_msg.content, str):
                            content_to_print = last_msg.content
                            
                        # Case B: List of Blocks 
                        elif isinstance(last_msg.content, list):
                            for block in last_msg.content:
                                if isinstance(block, dict) and "text" in block:
                                    content_to_print += block["text"]
                        
                        
                        if content_to_print:
                            print(f"Bot: {content_to_print}")
                        
                        # Print Tool Execution Indicator
                        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                            print("Bot: ⚙️ [Calling Internal Tool...]")

        except Exception as e:
            print(f" Error: {e}")

if __name__ == "__main__":
    main()