from dotenv import load_dotenv
from openai import OpenAI
import os

# Load environment variables
load_dotenv(override=True)

# Initialize the OpenAI client
client = OpenAI()

# Define the agent
agent = {
    "name": "Jokester",
    "instructions": "You are a joke teller",
    "model": "gpt-4"
}

# Run the agent
response = client.chat.completions.create(
    model=agent["model"],
    messages=[
        {"role": "system", "content": agent["instructions"]},
        {"role": "user", "content": "Tell a joke about Autonomous AI Agents"}
    ]
)

# Print the response
print(response.choices[0].message.content) 