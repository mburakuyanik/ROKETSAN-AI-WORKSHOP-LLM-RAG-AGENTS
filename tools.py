import os

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag import retriever, chain as rag_chain

load_dotenv()

general_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
general_prompt = ChatPromptTemplate.from_messages([
    ("system", "Sen genel soruları cevaplayan bir yapay zeka asistanısın."),
    ("human", "{question}"),
])
general_chain = general_prompt | general_model | StrOutputParser()

@tool
def general_question_tool(question: str) -> str:
    """Genel bilgi, günlük hayat, yazılım, teknoloji, yemek, eğitim ve
    MIL-STD teknik dokümanları ile alakası OLMAYAN kullanıcı soruları için bu aracı kullan."""
    response = general_chain.invoke({"question": question})
    return response

@tool
def mil_std_rag_tool(question: str) -> str:
    """RKT-MIL-STD-001 teknik dokümanı ile ilgili sorular için bu aracı kullan.
    Çalışma sıcaklığı, depolama sıcaklığı, nem, titreşim, mekanik şok, irtifa,
    güç gereksinimleri ve test kriterleri gibi konular için kullan."""
    documents = retriever.invoke(question)
    context = "\n\n".join(document.page_content for document in documents)
    response = rag_chain.invoke({"context": context, "question": question})
    return response
