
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

# Initialize Claude
llm = ChatAnthropic(
    model="claude-sonnet-4-5",
    anthropic_api_key=api_key,
    temperature=0.7
)

# Create prompt template
chat_prompt_template = ChatPromptTemplate.from_messages([
    ("human", "Make up a funny company name for a company that produces {product}")
])

# Create chain
chain = chat_prompt_template | llm

# Define topic
topic = "Dance"

# Invoke chain
response = chain.invoke({"product": topic})

# Print result
print("\n\033[1m Make up a funny company name for the topic " + topic)
print("-" * 50)
print('\033[0m' + response.content)
