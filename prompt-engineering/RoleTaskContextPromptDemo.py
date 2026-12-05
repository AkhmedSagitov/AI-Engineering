
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate

# Load environment variables from .env file
load_dotenv()

# Read the Claude API key
api_key = os.getenv("API_KEY")

if not api_key:
    raise ValueError("API_KEY not found. Check your .env file!")

# Initialize Claude LLM
llm = ChatAnthropic(
    model="claude-sonnet-5-5",
    anthropic_api_key=api_key
)

# Define prompt template
role_context_template = """
You are a highly professional customer support specialist
at a premium tech company.

Your goal is to address the customer's concerns
while maintaining a calm and helpful demeanor.

Customer Message: {customer_message}

Please provide a response that:
1. Acknowledges the customer's feelings.
2. Addresses their concerns professionally.
3. Offers concrete solutions.
4. Ends with a positive note.
"""

# Create PromptTemplate
role_context_prompt = PromptTemplate(
    input_variables=["customer_message"],
    template=role_context_template
)

# Create LangChain chain
role_context_chain = role_context_prompt | llm

# Customer message
customer_message = """
I've been waiting for 2 hours for your delivery
and it still hasn't arrived!

This is absolutely unacceptable!
I paid extra for express delivery and this
is what I get?

I want my money back immediately!
"""

# Execute chain
result = role_context_chain.invoke({
    "customer_message": customer_message
})

# Print Claude response
print(result.content)
