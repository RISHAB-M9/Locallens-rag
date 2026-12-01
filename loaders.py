from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader,TextLoader

pdf_loader = DirectoryLoader(
    path="DATA",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
)

txt_loader = DirectoryLoader(
    path="DATA",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)


pdf_docs = pdf_loader.load()
txt_docs = txt_loader.load()


print("PDF pages:", len(pdf_docs))
print("TXT files:", len(txt_docs))


print(pdf_docs[0].page_content[:300])
print(pdf_docs[0].metadata)