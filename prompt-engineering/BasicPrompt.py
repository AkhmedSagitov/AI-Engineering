
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("API_KEY")

# Check API key
if not api_key:
    raise ValueError("API_KEY not found. Check your .env file!")

llm = ChatAnthropic(
    model="claude-sonnet-5-5",
    anthropic_api_key=api_key
)

# Create prompt template
basic_template = """
You are a professional customer support assistant.
Reply professionally, politely, and empathetically.
Offer a helpful solution.

Customer message:
{customer_message}
"""

basic_prompt = PromptTemplate.from_template(basic_template)

# Create LangChain chain
basic_chain = basic_prompt | llm

# Invoke the chain
result = basic_chain.invoke({
    "customer_message": "My delivery is two hours late. I want a refund!"
})

# Print response
print(result.content)
