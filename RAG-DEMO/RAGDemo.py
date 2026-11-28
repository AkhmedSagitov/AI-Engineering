from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
import os


# Read the key
api_key = os.getenv('API_KEY')

os.environ["ANTHROPIC_API_KEY"] =api_key


# Step 1: Sample document
print("\nStep 1: Preparing our document")
print("-" * 50)



document = """
Меня зовут Ахмед. Мне 31 год. Я программист и интересуюсь
современными технологиями, искусственным интеллектом и
разработкой программного обеспечения.

Я родом из города Шурчи, Узбекистан. В настоящее время
я живу в Ганновере, Германия.

Моя профессиональная деятельность связана с программированием.
Я изучаю Python, искусственный интеллект, машинное обучение
и большие языковые модели (LLM).

Мне интересно создавать интеллектуальные приложения,
разрабатывать чат-ботов и работать с технологиями RAG
(Retrieval-Augmented Generation).

Я хочу совершенствовать свои навыки программирования,
получать новые знания и развиваться как специалист
в области искусственного интеллекта.

В свободное время я интересуюсь новыми технологиями,
изучаю программирование и работаю над собственными
проектами.

Моя цель — стать опытным специалистом в области
искусственного интеллекта и разработки программного
обеспечения.
"""



print("Document loaded. Length:", len(document), "characters")
print("\nPreview of the document:")
print(document[:200], "...\n")



# Step 2: Text Chunking
print("\nStep 2: Chunking the document")
print("-" * 50)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ". ", " "]
)

chunks = text_splitter.split_text(document)

print(f"Document has been split into {len(chunks)} chunks.")
print("\nExample chunks:")
for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk)
    print("-" * 30)



# Step 3: Initialize Embeddings
print("\nStep 3: Creating embeddings")
print("-" * 50)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded:", embeddings.model_name)
print("This model will convert text chunks into numerical vectors")

# OpenAI embeddings:
# embeddings = OpenAIEmbeddings()



# Step 4: Create and populate vector store
print("\nStep 4: Creating vector store")
print("-" * 50)

# Create vector store
vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Vector store created with following details:")
print(f"- Number of texts: {len(chunks)}")
print(f"- Embedding dimension: {len(embeddings.embed_query('test'))}")
print(f"- Database location: ./chroma_db")


# Step 5: Similarity Search Example
print("\nStep 5: Testing similarity search")
print("-" * 50)

query = "What is reinforcement learning?"
results = vectorstore.similarity_search(query, k=2)

print(f"Query: {query}")
print("\nTop 2 most relevant chunks:")

for i, doc in enumerate(results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)
    print("-" * 30)

# Step 6: Set up RAG with Anthropic Claude
print("\nStep 6: Setting up RAG pipeline")
print("-" * 50)

print("Using Anthropic Claude model with the provided API key")

# Initialize the LLM with Anthropic Claude
llm = ChatAnthropic(
    model="claude-sonnet-5-5",
    anthropic_api_key=api_key
)

# OpenAI:
# if "OPENAI_API_KEY" in os.environ:
#     llm = OpenAI(
#         model_name="gpt-4",
#         temperature=0.5
#     )

# HuggingFace:
# if "HUGGINGFACEHUB_API_TOKEN" in os.environ:
#     llm = HuggingFaceHub(
#         repo_id="google/flan-t5-small",
#         model_kwargs={"temperature": 0.5, "max_length": 512}
#     )

# Create the RAG pipeline
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever()
)


questions = [
    "Расскажи кратко об Ахмеде.",
    "Какой у Ахмеда профессиональный опыт и интересы?",
    "Как связаны его интерес к Python и искусственному интеллекту?",
    "Сравни место его рождения и нынешнее место жительства.",
    "Какие профессиональные цели преследует Ахмед?"
]


print("\nAsking questions to our RAG system:")

for question in questions:
    print("\nQuestion:", question)
    try:
        answer = qa_chain.invoke(question)
        print("Answer:", answer)
    except Exception as e:
        print("Error getting answer:", str(e))