import os
from dotenv import load_dotenv

# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_cohere import CohereEmbeddings,ChatCohere
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS

# load_dotenv()
loader=TextLoader("Data/data.txt")
data=loader.load()

text_splitter=RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=45)
docs=text_splitter.split_documents(data)
embeddings = CohereEmbeddings(
    model="embed-english-v3.0")

vector=FAISS.from_documents(docs,embeddings)

retriever=vector.as_retriever(search_kwargs={"k":2})
llm=ChatOllama(model="phi3")


llm=ChatOllama(model="phi3")


prompt = ChatPromptTemplate.from_template("""
You are an AI assistant. 
Answer the question using ONLY the provided context.

Context: {context}
Question: {input} """)

question_answer_chain = create_stuff_documents_chain(llm, prompt)
chain = create_retrieval_chain(retriever, question_answer_chain)



while True:
    query=input("Ask question: ")
    if query.lower()=="exit":
        break
    result=chain.invoke({'input':query})
    print(result)
    print(result['answer'])