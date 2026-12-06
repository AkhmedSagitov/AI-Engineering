#pip install langchain_anthropic

from langchain_anthropic import ChatAnthropic
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferWindowMemory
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
memory = ConversationBufferWindowMemory( k=1, return_messages=True)

memory.save_context({"input": "hi"}, {"output": "whats up"})
memory.save_context({"input": "not much you"}, {"output": "not much"})
memory.load_memory_variables({})

memory= ConversationBufferWindowMemory(k=1)

conversation=ConversationChain(memory=memory, 
                  llm=llm,
                  verbose=True)

print(conversation.predict(input="Hi, this is Axmed?"))
print(conversation.predict(input="2*2 is 4"))
print(conversation.predict(input="what is my name"))
