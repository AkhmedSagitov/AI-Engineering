from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://www.google.com/")

data = loader.load()

print(data)