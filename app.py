
import re

from smolagents import CodeAgent, LiteLLMModel
from prompt_toolkit import PromptSession

from retriever import load_guest_dataset
from tools import get_tools


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

model = LiteLLMModel(
    model_id="ollama_chat/qwen2.5:3b",
    api_base="http://127.0.0.1:11434",
    num_ctx=8192
)


# ============================================================
# 2. LOAD TOOLS
# ============================================================

print("\nLoading Alfred's tools...")

guest_tool = load_guest_dataset()
external_tools = get_tools()

# Find tools by their registered names.
web_tool = next(
    tool for tool in external_tools
    if tool.name == "web_search"
)

weather_tool = next(
    tool for tool in external_tools
    if tool.name == "weather_search"
)

huggingface_tool = next(
    tool for tool in external_tools
    if tool.name == "huggingface_hub_search"
)

all_tools = [guest_tool] + external_tools

print("All tools loaded successfully.")


# ============================================================
# 3. AGENT INSTRUCTIONS
# ============================================================

AGENT_RULES = """
You are Alfred, a reliable AI assistant.

GENERAL:
- Give clear, accurate and natural answers.
- Use registered tools when external information is required.
- Never invent factual information.
- Never pretend a failed tool call succeeded.
- Inspect actual tool results before answering.
- Do not unnecessarily repeat tool calls.
- Do not use eval() to interpret tool results.

GUEST DATABASE:
- Use guest_info_retriever for guest-related questions.
- Its output is a structured object.
- Check status before accessing guest details.
- Successful guest details are inside the guest field.
- Guest fields: name, relation, description and email.
- Do not invent missing information.

WEATHER:
- Use weather_search for weather questions.
- Use its returned values directly.

HUGGING FACE:
- Use huggingface_hub_search for model statistics.
- Check status before accessing other fields.
- Never invent model statistics.

WEB SEARCH:
- Use web_search for general internet research.
- Summarise actual retrieved results only.
- Do not invent search results.

MULTI-TOOL:
- Inspect all available evidence.
- Keep information from different sources distinct.
- Explain relationships only when supported by evidence.
- Explain when information is unavailable.
"""


# ============================================================
# 4. CREATE GENERAL AGENT
# ============================================================

agent = CodeAgent(
    tools=all_tools,
    model=model,
    max_steps=5,
    verbosity_level=0
)


# ============================================================
# 5. CONVERSATION CONTEXT
# ============================================================

last_guest = None


# ============================================================
# 6. GUEST RESPONSE FORMATTER
# ============================================================

def format_guest_answer(query, result):

    global last_guest

    if not isinstance(result, dict):
        return "Unexpected response from the guest database."

    if result.get("status") != "success":
        return result.get(
            "message",
            "No matching guest information found."
        )

    guest = result.get("guest", {})

    if not guest:
        return "Guest information is unavailable."

    last_guest = guest

    name = guest.get("name", "Unknown")
    relation = guest.get("relation", "Not specified")
    description = guest.get("description", "")
    email = guest.get("email", "Not available")

    query = query.lower()

    if any(word in query for word in [
        "invention", "invented", "patent", "patented"
    ]):
        return (
            f"{name}'s recorded information: {description}"
        )

    if any(word in query for word in [
        "relationship", "relation", "friend"
    ]):
        return (
            f"{name} is your {relation}.\n"
            f"{description}\n"
            f"Email: {email}"
        )

    return (
        f"Name: {name}\n"
        f"Relationship: {relation}\n"
        f"Description: {description}\n"
        f"Email: {email}"
    )


# ============================================================
# 7. GUEST QUESTION DETECTION
# ============================================================

def is_guest_question(query):

    keywords = [
        "guest",
        "friend",
        "university friend",
        "mathematics",
        "mathematician",
        "ada lovelace",
        "nikola tesla",
        "guest database",
        "guest information"
    ]

    query = query.lower()

    return any(word in query for word in keywords)


# ============================================================
# 8. GUEST FOLLOW-UP DETECTION
# ============================================================

def is_guest_follow_up(query):

    phrases = [
        "his invention",
        "her invention",
        "their invention",
        "his new invention",
        "her new invention",
        "his email",
        "her email",
        "their email",
        "his relationship",
        "her relationship",
        "what did he invent",
        "what did she invent",
        "what is his new invention",
        "what is her new invention",
        "tell me more about him",
        "tell me more about her",
        "who is he",
        "who is she"
    ]

    query = query.lower().strip()

    return any(phrase in query for phrase in phrases)


# ============================================================
# 9. GUEST FOLLOW-UP HANDLER
# ============================================================

def answer_guest_follow_up(query):

    if last_guest is None:
        return (
            "I don't have a previously retrieved guest. "
            "Please specify the guest."
        )

    name = last_guest.get("name", "The guest")
    relation = last_guest.get("relation", "Not specified")
    description = last_guest.get("description", "")
    email = last_guest.get("email", "Not available")

    query = query.lower()

    if any(word in query for word in [
        "invention", "invented", "patent", "create"
    ]):

        if "wireless energy transmission system" in description.lower():
            return (
                f"{name}'s recorded invention is a wireless "
                f"energy transmission system."
            )

        return f"Guest record: {description}"

    if "email" in query:
        return f"{name}'s email is {email}."

    if "relationship" in query:
        return f"{name} is your {relation}."

    return f"{name}: {description}"


# ============================================================
# 10. MULTI-TOOL REQUEST DETECTION
# ============================================================

def is_multi_tool_request(query):

    query = query.lower()

    guest_intent = any(word in query for word in [
        "guest",
        "friend",
        "database",
        "nikola tesla",
        "ada lovelace"
    ])

    web_intent = any(word in query for word in [
        "search the web",
        "web search",
        "search online",
        "recent developments",
        "latest developments",
        "internet search",
        "online research",
        "web findings"
    ])

    return guest_intent and web_intent


# ============================================================
# 11. MULTI-TOOL ORCHESTRATOR
# ============================================================

def run_multi_tool_request(query):

    global last_guest

    print("\n[Alfred] Retrieving guest information...")

    # Step 1: Identify guest.
    if "tesla" in query.lower():
        guest_query = "Dr. Nikola Tesla"

    elif "ada" in query.lower() or "lovelace" in query.lower():
        guest_query = "Ada Lovelace"

    else:
        guest_query = query

    # Step 2: Execute guest retrieval.
    try:
        guest_result = guest_tool(query=guest_query)

    except Exception as error:
        guest_result = {
            "status": "error",
            "message": str(error)
        }

    print("[Alfred] Guest retrieval completed.")

    # Step 3: Execute web search independently.
    print("[Alfred] Searching the web...")

    web_query = (
        "Recent developments in wireless energy transmission, "
        "wireless power transfer research and technology"
    )

    try:
        web_result = web_tool(query=web_query)

    except Exception as error:
        web_result = f"Web search failed: {str(error)}"

    print("[Alfred] Web search completed.")

    # Step 4: Validate guest evidence.
    if (
        not isinstance(guest_result, dict)
        or guest_result.get("status") != "success"
    ):
        guest_section = (
            "Guest database information unavailable: "
            + str(guest_result)
        )
        guest = None

    else:
        guest = guest_result.get("guest", {})
        last_guest = guest

        guest_section = (
            f"Name: {guest.get('name', 'Not available')}\n"
            f"Relationship: {guest.get('relation', 'Not available')}\n"
            f"Recorded description: "
            f"{guest.get('description', 'Not available')}"
        )

    # Step 5: Validate web evidence.
    if not isinstance(web_result, str) or not web_result.strip():
        web_section = "No usable web search results were returned."
    else:
        web_section = web_result.strip()

    # Step 6: Construct evidence-based response.
    output = [
        "MULTI-TOOL RESEARCH RESULTS",
        "",
        "1. GUEST DATABASE FINDINGS",
        guest_section,
        "",
        "2. WEB SEARCH FINDINGS",
        web_section,
        "",
        "3. RELATIONSHIP BETWEEN THE FINDINGS"
    ]

    if guest is not None and isinstance(web_result, str) and web_result.strip():

        description = guest.get("description", "")

        if "wireless energy transmission" in description.lower():

            output.append(
                "Both the guest record and the web search concern "
                "wireless energy transmission. The guest record "
                "describes a claimed patent, while the web results "
                "describe broader research and developments in "
                "wireless power technologies. They share the same "
                "general subject, but the available evidence does "
                "not establish that the guest's recorded invention "
                "is the same as any of the technologies in the "
                "web results. The patent claim has not been "
                "independently verified by this search."
            )

        else:
            output.append(
                "The available guest and web information should "
                "be considered separately. The search results do "
                "not establish a specific technical connection."
            )

    else:
        output.append(
            "A complete comparison is not possible because one "
            "or more information sources were unavailable."
        )

    return "\n".join(output)


# ============================================================
# 12. TERMINAL CHAT LOOP
# ============================================================

session = PromptSession()

exit_pattern = re.compile(
    r"^(?:ex+i+t+|qu+i+t+|by+e+)$",
    re.IGNORECASE
)

print("\n" + "=" * 55)
print("Alfred is ready. Type 'exit' to quit.")
print("=" * 55 + "\n")


while True:

    try:

        query = session.prompt("You: ").strip()

        if exit_pattern.fullmatch(query):
            print("\nAlfred: Goodbye!")
            break

        if not query:
            continue

        # ROUTE 1: MULTI-TOOL REQUEST
        if is_multi_tool_request(query):

            response = run_multi_tool_request(query)

        # ROUTE 2: GUEST FOLLOW-UP
        elif is_guest_follow_up(query) and last_guest is not None:

            response = answer_guest_follow_up(query)

        # ROUTE 3: DIRECT GUEST QUESTION
        elif is_guest_question(query):

            guest_result = guest_tool(query=query)

            response = format_guest_answer(
                query,
                guest_result
            )

        # ROUTE 4: GENERAL AGENT
        else:

            task = f"""
{AGENT_RULES}

USER REQUEST:
{query}
"""

            response = agent.run(
                task,
                reset=False
            )

        print("\nAlfred:", response, "\n")

    except KeyboardInterrupt:

        print("\nAlfred: Goodbye!")
        break

    except EOFError:

        print("\nAlfred: Goodbye!")
        break

    except Exception as error:

        print("\nAgent error:", str(error), "\n")
