
import os
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": (
                "Return a JSON object with keys recommendation and rationale. "
                "The CNN predicts ANOMALY with probability 0.218 and threshold "
                "0.205. Isolation Forest predicts NORMAL with decision score "
                "0.087 and threshold 0.0. Recommend UNCERTAIN because the "
                "detectors disagree. Keep the rationale under 30 words."
            ),
        }
    ],
    reasoning_effort="low",
    max_completion_tokens=2048,
    response_format={"type": "json_object"},
)

choice = response.choices[0]
message = choice.message

print("Finish reason:", choice.finish_reason)
print("Usage:", response.usage)
print("Content:", repr(message.content))
print("Reasoning:", repr(getattr(message, "reasoning", None)))
