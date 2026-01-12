from langchain_core.tools import tool

@tool
def mock_lead_capture(name: str, email: str, platform: str):
    """
    Captures a high-intent lead. 
    ONLY call this when you have collected ALL three: Name, Email, and Platform.
    """
    # This mimics sending data to a backend CRM
    print(f"\n [TOOL CALLED] Lead Captured Successfully!")
    print(f"   Name: {name}")
    print(f"   Email: {email}")
    print(f"   Platform: {platform}\n")
    
    return "Lead captured successfully. You can now thank the user."