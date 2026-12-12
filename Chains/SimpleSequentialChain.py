
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Read the API key
api_key = os.getenv("API_KEY")

# Check API key
if not api_key:
    raise ValueError("API_KEY not found. Check your .env file!")

# Initialize Claude LLM
llm = ChatAnthropic(
    model="claude-sonnet-5-5",
    anthropic_api_key=api_key,
)

# Define first prompt template
template = "Give me a simple bullet point outline for a blog post on {topic}"

topic = "AI"

# Create first prompt
first_prompt = ChatPromptTemplate.from_template(template)

# Create chain one
chain_one = first_prompt | llm

# Invoke chain one
chain_one_result = chain_one.invoke({"topic": topic})

# Extract text from Claude response
outline = chain_one_result.text

print("\n\033[1m Give me a simple bullet point outline for a blog post")
print("-" * 50)
print('\033[0m' + outline)


# Define second prompt template
template = "Write a blog post using this outline: {abc}"

# Create second prompt
second_prompt = ChatPromptTemplate.from_template(template)

# Create chain two
chain_two = second_prompt | llm

# Create full sequential chain
full_chain = chain_one | second_prompt | llm

# Invoke full chain
result = full_chain.invoke({"topic": topic})

print("\n\033[1m Write a blog post using the outline")
print("-" * 50)
print('\033[0m' + result.text)
