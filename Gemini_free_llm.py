from dotenv import load_dotenv
import os
from crewai import LLM

load_dotenv()

gemini_free_llm = LLM(
    model="gemini/gemini-3.1-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2,
)