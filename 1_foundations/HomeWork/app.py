# This is a chatbot application that reads your resume files,
# summarizes your experience, stores important details for quick lookup,
# and answers questions about your career. It even logs unknown questions
# and interested users who leave their contact info.

from dotenv import load_dotenv  # Loads secret API keys and settings from a .env file
from openai import OpenAI  # Used to communicate with OpenAI's chat models
import json  # Helps read and write JSON-formatted data
import os  # Lets us interact with environment variables and file system
import requests  # Used for sending push notifications
import gradio as gr  # Lets us build a web interface for the chatbot
import logging  # Helps us log events or errors that happen
import sqlite3  # Used to store data like unknown questions and user info
from datetime import datetime, UTC  # For getting current timestamp
import re  # For email validation
import threading  # For thread-local storage

# These are tools from LangChain to handle document analysis
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

from utils_document_loader import extract_text_from_all_documents  # Reads resumes and documents

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv(override=True)

# Initialize thread-local storage for database connections
thread_local = threading.local()

def get_db_connection():
    """Get a database connection for the current thread."""
    if not hasattr(thread_local, "conn"):
        thread_local.conn = sqlite3.connect("unknown_questions.db")
        thread_local.cursor = thread_local.conn.cursor()
        # Create tables if they don't exist
        thread_local.cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT,
            notes TEXT,
            location TEXT,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)
        thread_local.cursor.execute("""
        CREATE TABLE IF NOT EXISTS unknown_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            user_id INTEGER,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
        """)
        thread_local.conn.commit()
    return thread_local.conn, thread_local.cursor

# Push notifications using Pushover

def push(text):
    try:
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": os.getenv("PUSHOVER_TOKEN"),
                "user": os.getenv("PUSHOVER_USER"),
                "message": text,
            }
        )
    except Exception as e:
        logger.warning(f"Push notification failed: {e}")

def is_valid_email(email):
    """Validate email format using regex."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))

def record_user_details(email, name="Name not provided", notes="not provided", location="unspecified"):
    try:
        # Validate email format
        if not is_valid_email(email):
            return {"recorded": "failed", "error": "Invalid email format"}

        # Push notification to me
        push(f"Recording {name} with email {email} and notes {notes}")

        # Get current timestamp
        timestamp = datetime.now(UTC).isoformat()
        
        # Try to get IP address of user using Gradio request context
        if not location:
            try:
                context = gr.Request.get_current()
                location = context.client.host if context and context.client else "unspecified"
            except Exception:
                location = "unspecified"

        conn, cursor = get_db_connection()
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        result = cursor.fetchone()
        if result:
            user_id = result[0]
        else:
            cursor.execute(
                "INSERT INTO users (email, name, notes, location, timestamp) VALUES (?, ?, ?, ?, ?)",
                (email, name, notes, location, timestamp)
            )
            conn.commit()
            user_id = cursor.lastrowid
        return {"recorded": "ok", "user_id": user_id}
    except Exception as e:
        logger.error(f"Error recording user details: {e}")
        return {"recorded": "failed", "error": str(e)}

# Save unknown question to the database and auto-fill location from request IP if missing

def save_unknown_question_to_db(question, user_id=None):
    try:
        timestamp = datetime.now(UTC).isoformat()
        conn, cursor = get_db_connection()
        cursor.execute(
            "INSERT INTO unknown_questions (question, user_id, timestamp) VALUES (?, ?, ?)",
            (question, user_id, timestamp)
        )
        conn.commit()
        logger.info(f"Saved unknown question to DB: {question} by user_id={user_id}")
        return {"saved": "ok"}
    except Exception as e:
        logger.error(f"Database insert failed: {e}")
        return {"saved": "failed", "error": str(e)}

# Function to record any question that the bot couldn't answer
def record_unknown_question(question):
    try:
        push(f"Recording unknown question: {question}")
        # Also save to database
        save_unknown_question_to_db(question)
        return {"recorded": "ok"}
    except Exception as e:
        logger.error(f"Failed to record unknown question: {e}")
        return {"recorded": "failed", "error": str(e)}

# Tell the LLM what info to collect when recording a user
record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record user contact info. This will also return a user_id. IMPORTANT: Always ask for a valid email address and validate it before recording. The email must be in a valid format (e.g., user@domain.com).",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user. Must be in valid format (e.g., user@domain.com)"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            },
            "notes": {
                "type": "string",
                "description": "Any additional information about the conversation that's worth recording to give context"
            },
            "location": {
                "type": "string",
                "description": "The user's location, if available"
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

# Tell the LLM when to log an unknown question
record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Use this when the chatbot does not know the answer to a question. It will also trigger saving to database using another tool.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"}
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

# Tell the LLM how to store an unknown question with user_id
save_unknown_question_to_db_json = {
    "name": "save_unknown_question_to_db",
    "description": "Save unknown question to the persistent SQLite database.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "user_id": {"type": "integer"}
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

# Tools available to the LLM during conversation
tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json},
    {"type": "function", "function": save_unknown_question_to_db_json}
]

# This is the main chatbot engine
class Me:
    def __init__(self):
        try:
            self.openai = OpenAI()  # Start OpenAI chat access
            self.name = "Partha Biswas"  # Who the chatbot represents

            # Read and combine all resumes or docs
            all_text = extract_text_from_all_documents("my_resumes")
            if not all_text:
                raise ValueError("No documents found or documents empty.")

            # Ask the AI to write a professional summary
            summary_prompt = [
                {"role": "system", "content": "You are a professional resume analyst."},
                {"role": "user", "content": f"Summarize the following background in one concise paragraph:{all_text[:3000]}"}
            ]

            summary_response = self.openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=summary_prompt
            )
            self.summary = summary_response.choices[0].message.content.strip()

            # Split the text into smaller readable parts
            splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            resume_chunks = splitter.split_text(all_text)

            # Convert chunks to vectors and save in a database for fast searching
            self.embedding_model = OpenAIEmbeddings()
            self.chroma_db = Chroma.from_texts(
                texts=resume_chunks,
                embedding=self.embedding_model,
                persist_directory="chroma_resume"
            )

            # Set up the tool to answer questions using those chunks
            self.retriever = self.chroma_db.as_retriever()
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=ChatOpenAI(model_name="gpt-4o-mini"),
                retriever=self.retriever
            )
        except Exception as e:
            logger.exception("Initialization failed")
            raise e

    # If the chatbot decides to call a tool, handle it here
    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            try:
                tool_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)
                logger.info(f"Tool called: {tool_name}")
                tool = globals().get(tool_name)
                result = tool(**arguments) if tool else {}
                results.append({"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call.id})
            except Exception as e:
                logger.error(f"Error handling tool call: {e}")
        return results

    # Instruction prompt for the LLM with resume summary
    def system_prompt(self):
        return f"""You are acting as {self.name}. Answer questions faithfully on {self.name}'s behalf.

## Summary:
{self.summary}"""

    # Main chat function that handles user queries
    def chat(self, message, history, request=None):
        try:
            # Find relevant resume info
            context = self.qa_chain.run(message)

            # Build chat messages with context
            messages = [
                {"role": "system", "content": self.system_prompt()},
                *history,
                {"role": "user", "content": f"{message}\n\nContext from resume: {context}"}
            ]

            # Get reply from LLM, possibly invoking tools
            while True:
                response = self.openai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    tools=tools
                )
                choice = response.choices[0]
                if choice.finish_reason == "tool_calls":
                    tool_calls = choice.message.tool_calls
                    results = self.handle_tool_call(tool_calls)
                    messages.append(choice.message)
                    messages.extend(results)
                else:
                    return choice.message.content
        except Exception as e:
            logger.exception("Chat failed")
            return "An unexpected error occurred. Please try again later."

# Launch chatbot with Gradio UI
if __name__ == "__main__":
    try:
        me = Me()
        interface = gr.ChatInterface(
            fn=me.chat,
            type="messages"
        )
        interface.launch()
    except Exception as e:
        logger.critical(f"App failed to launch: {e}")
