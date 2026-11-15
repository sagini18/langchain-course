from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

load_dotenv()

def triple(number:float):
    """
    param: a number to triple
    returns: the triple of the input number
    """
    return float(number) * 3

tools = [TavilySearch(max_results=1), triple]

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

