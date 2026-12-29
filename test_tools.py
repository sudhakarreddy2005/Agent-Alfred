
from tools import get_tools

tools = get_tools()

for tool in tools:
    print(f"\nTool: {tool.name}")
    print(f"Description: {tool.description}")


# Test web search
web_tool = tools[0]
print("\n--- WEB SEARCH TEST ---")
print(web_tool(query="Ada Lovelace biography"))


# Test weather
weather_tool = tools[1]
print("\n--- WEATHER TEST ---")
print(weather_tool(city="Hyderabad"))


# Test Hugging Face Hub
hub_tool = tools[2]
print("\n--- HUGGING FACE HUB TEST ---")
print(hub_tool(model_id="google/gemma-2-2b"))
