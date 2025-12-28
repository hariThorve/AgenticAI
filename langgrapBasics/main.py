# defining tools and models
import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.chat_models import init_chat_model
load_dotenv()



model=init_chat_model(
    "gemini-2.0-flash",
    model_provider="google_genai",
    api_key=os.getenv("GOOGLE_GENERATIVE_AI")
),



