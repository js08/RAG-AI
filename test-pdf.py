from langchain_community.document_loaders import PyPDFLoader

# Load only Page 421 (0-indexed page 420 in pypdf/PyPDFLoader—check nearby index if needed)
pages = PyPDFLoader("2020-2021-graduate-bulletin.pdf").load()
print(pages[421].page_content)