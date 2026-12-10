from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

loader = PyPDFLoader("data.pdf")
texts = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200).split_documents(loader.load())

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")
retriever = InMemoryVectorStore.from_documents(
    texts, embeddings).as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="llama3.2", temperature=0.5)

prompt = ChatPromptTemplate.from_template("""Answer the question based on the following context:
{context}

Question: {question}
Answer:""")

qa_chain = (
    {"context": retriever | (lambda docs: "\n\n".join(
        d.page_content for d in docs)), "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("System ready! Ask a question (type 'exit' to quit):")
while True:
    query = input("\nYour question: ")
    if query.lower() == 'exit':
        break
    print("Answer:", qa_chain.invoke(query))
