from langchain_community.document_loaders import PyPDFLoader

# Load PDF file
loader = PyPDFLoader("SamplePDFFile.pdf")

# Load and split PDF into pages
pages = loader.load_and_split()

# Check data type
print(type(pages))

# Print first page document
print(pages[0])

# Print first page content
print(pages[0].page_content)

# Print second page content
print(pages[1].page_content)
