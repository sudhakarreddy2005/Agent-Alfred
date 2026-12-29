from smolagents import InferenceClientModel
import os

model = InferenceClientModel(
    token=os.getenv("HF_TOKEN")
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Reply with: Alfred is ready."
            }
        ]
    }
]

response = model(messages)

print(response)