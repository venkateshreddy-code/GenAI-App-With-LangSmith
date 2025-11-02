import os
from dotenv import load_dotenv

from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Langsmith (optional)
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "Ollama-Demo")

# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond to the question asked"),
    ("user", "Question:{question}")
])

# Streamlit UI
st.title("LangChain Demo With Gemma Model")
input_text = st.text_input("What question do you have in mind?")

# Ollama model (you can change to gemma3:4b if that's what you downloaded)
llm = Ollama(model="gemma:2b")

# optionally be explicit about the server:
# llm = Ollama(base_url="http://localhost:11434", model="gemma3:4b")

output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# Run the chain
if input_text:
    st.write(chain.invoke({"question": input_text}))
