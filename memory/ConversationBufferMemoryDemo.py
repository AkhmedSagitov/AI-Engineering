#pip install langchain_anthropic

from langchain_anthropic import ChatAnthropic
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferMemory
from dotenv import load_dotenv
import os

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

# Memory to LLM
memory= ConversationBufferMemory()

conversation=ConversationChain(memory=memory, 
                  llm=llm,
                  verbose=True)

print(conversation.predict(input="Hi, my name is Axmed"))

print(conversation.predict(input="I'm doing well! Just having a conversation with an AI."))

print(conversation.predict(input="what is AI?"))

print(conversation.predict(input="what is my name?"))