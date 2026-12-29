
from retriever import load_guest_dataset


guest_tool = load_guest_dataset()

test_queries = [
    "Dr. Nikola Tesla",
    "Who is my old university friend?",
    "Which guest is interested in wireless energy?",
    "Tell me about a guest who works in mathematics."
]

for query in test_queries:
    print("\n" + "=" * 60)
    print("QUERY:", query)
    print("=" * 60)

    result = guest_tool(query=query)

    if result["status"] == "success":
        guest = result["guest"]

        print("Name:", guest["name"])
        print("Relation:", guest["relation"])
        print("Description:", guest["description"])
        print("Email:", guest["email"])
    else:
        print(result)
