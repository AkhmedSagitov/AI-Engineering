
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("API_KEY")

if not api_key:
    raise ValueError("API_KEY not found. Check your .env file!")

llm = ChatAnthropic(
    model="claude-sonnet-5-5",
    anthropic_api_key=api_key
)

# Create prompt template
chat_prompt_template = ChatPromptTemplate.from_messages([
    ("human", "Make up a funny company name for a company that produces {product}")
])

# Create chain  "|" binding
chain = chat_prompt_template | llm

# Define topic
topic = "Dance"


# Invoke chain
response = chain.invoke({"product": topic})

# Extract only text blocks
funnyCompanyName = "\n".join(
    block["text"]
    for block in response.content
    if block["type"] == "text"
)

# Print result
print("\n\033[1m Make up a funny company name for the topic " + topic)
print("-" * 50)
print('\033[0m' + funnyCompanyName)
