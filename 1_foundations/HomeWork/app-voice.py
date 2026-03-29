# === app.py ===
# A voice-enabled chatbot that reads resume files, answers questions about your career,
# and stores unknown questions and user data. It uses caching to avoid reprocessing unchanged resumes.

# === 1. IMPORTS ===
import os
import json
import re
import sqlite3
import hashlib
import tempfile
import threading
import logging
import requests
from datetime import datetime, UTC

# Voice and audio
import pyttsx3  # Text-to-speech
import speech_recognition as sr  # Speech-to-text

# Web interface
import gradio as gr

# Environment variables
from dotenv import load_dotenv

# OpenAI API and LangChain
from openai import OpenAI
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from utils_document_loader import extract_text_from_all_documents

# === 2. SETUP ===
load_dotenv(override=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# === 3. TEXT-TO-SPEECH CONFIGURATION ===
engine = pyttsx3.init()
voices = engine.getProperty('voices')
# Limit to first 6 voices
voices = voices[:6] if len(voices) > 6 else voices
logger.info(f"Available voices: {[voice.name for voice in voices]}")

def get_voice_name(voice):
    try:
        return voice.name if hasattr(voice, 'name') else "Unknown Voice"
    except Exception as e:
        logger.error(f"Error getting voice name: {e}")
        return "Unknown Voice"

def speak_text(text, voice_id=1, rate=160, volume=0.9):
    try:
        engine = pyttsx3.init()
        if not voices or voice_id >= len(voices):
            logger.error(f"Invalid voice_id: {voice_id}, available voices: {len(voices)}")
            voice_id = 0
        
        engine.setProperty('voice', voices[voice_id].id)
        engine.setProperty('rate', rate)
        engine.setProperty('volume', volume)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            engine.save_to_file(text, fp.name)
            engine.runAndWait()
            return fp.name
    except Exception as e:
        logger.error(f"Error in speak_text: {e}")
        return None

def play_voice_sample(voice_id, rate, volume):
    try:
        # Convert inputs to appropriate types and provide defaults
        voice_id = int(voice_id) if voice_id is not None else 0
        rate = int(rate) if rate is not None else 160
        volume = float(volume) if volume is not None else 0.9
        
        # Ensure values are within valid ranges
        voice_id = max(0, min(voice_id, len(voices) - 1))
        rate = max(100, min(rate, 200))
        volume = max(0.1, min(volume, 1.0))
        
        if not voices:
            logger.error("No voices available")
            return None
            
        voice_name = get_voice_name(voices[voice_id])
        sample_text = f"This is a sample of {voice_name}. How does it sound?"
        return speak_text(sample_text, voice_id, rate, volume)
    except Exception as e:
        logger.error(f"Error playing voice sample: {e}")
        return None

# === 4. SPEECH-TO-TEXT ===
def transcribe_audio(audio):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio) as source:
        audio_data = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio_data)
        except:
            return ""

# === 5. RESUME CHANGE DETECTION ===
CACHE_FILE = "resume_cache.json"

def hash_file(filepath):
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_cache(data):
    with open(CACHE_FILE, 'w') as f:
        json.dump(data, f)

def has_resume_changed(directory="my_resumes"):
    current_cache = load_cache()
    new_cache = {}
    changed = False
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        if os.path.isfile(filepath):
            file_hash = hash_file(filepath)
            new_cache[filename] = file_hash
            if filename not in current_cache or current_cache[filename] != file_hash:
                changed = True
    if changed:
        save_cache(new_cache)
    return changed

# === 6. DATABASE SETUP ===
thread_local = threading.local()

def get_db_connection():
    if not hasattr(thread_local, "conn"):
        thread_local.conn = sqlite3.connect("unknown_questions.db")
        thread_local.cursor = thread_local.conn.cursor()
        thread_local.cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT,
                notes TEXT,
                location TEXT,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )""")
        thread_local.cursor.execute("""
            CREATE TABLE IF NOT EXISTS unknown_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                user_id INTEGER,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )""")
        thread_local.conn.commit()
    return thread_local.conn, thread_local.cursor

# === 7. UTILITIES ===
def is_valid_email(email):
    return bool(re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email))

def push(text):
    try:
        requests.post("https://api.pushover.net/1/messages.json", data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text
        })
    except Exception as e:
        logger.warning(f"Push failed: {e}")

def record_user_details(email, name="Name not provided", notes="not provided", location="unspecified"):
    try:
        if not is_valid_email(email):
            return {"recorded": "failed", "error": "Invalid email"}
        push(f"New user: {email} ({name})")
        timestamp = datetime.now(UTC).isoformat()
        conn, cursor = get_db_connection()
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        result = cursor.fetchone()
        if result:
            return {"recorded": "ok", "user_id": result[0]}
        cursor.execute("INSERT INTO users (email, name, notes, location, timestamp) VALUES (?, ?, ?, ?, ?)",
                       (email, name, notes, location, timestamp))
        conn.commit()
        return {"recorded": "ok", "user_id": cursor.lastrowid}
    except Exception as e:
        return {"recorded": "failed", "error": str(e)}

def save_unknown_question_to_db(question, user_id=None):
    try:
        timestamp = datetime.now(UTC).isoformat()
        conn, cursor = get_db_connection()
        cursor.execute("INSERT INTO unknown_questions (question, user_id, timestamp) VALUES (?, ?, ?)",
                       (question, user_id, timestamp))
        conn.commit()
        return {"saved": "ok"}
    except Exception as e:
        return {"saved": "failed", "error": str(e)}

# === 8. TOOL DEFINITIONS FOR LLM ===
record_user_details_json = {
    "name": "record_user_details",
    "description": "Record user info.",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string"},
            "name": {"type": "string"},
            "notes": {"type": "string"},
            "location": {"type": "string"}
        },
        "required": ["email"]
    }
}
record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Log unknown question.",
    "parameters": {
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"]
    }
}
save_unknown_question_to_db_json = {
    "name": "save_unknown_question_to_db",
    "description": "Save unknown question to DB.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "user_id": {"type": "integer"}
        },
        "required": ["question"]
    }
}

# === 9. MAIN CHATBOT CLASS ===
class Me:
    def __init__(self):
        self.openai = OpenAI()
        self.name = "Partha Biswas"
        self.embedding_model = OpenAIEmbeddings()

        if has_resume_changed("my_resumes") or not os.path.exists("chroma_resume/index"):
            all_text = extract_text_from_all_documents("my_resumes")
            summary_prompt = [
                {"role": "system", "content": "You are a professional resume analyst."},
                {"role": "user", "content": f"Summarize this resume: {all_text[:3000]}"}
            ]
            response = self.openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=summary_prompt
            )
            self.summary = response.choices[0].message.content.strip()
            chunks = CharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_text(all_text)
            self.chroma_db = Chroma.from_texts(texts=chunks, embedding=self.embedding_model, persist_directory="chroma_resume")
        else:
            self.chroma_db = Chroma(persist_directory="chroma_resume", embedding_function=self.embedding_model)
            self.summary = "Resume summary previously generated."

        self.retriever = self.chroma_db.as_retriever()
        self.qa_chain = RetrievalQA.from_chain_type(llm=ChatOpenAI(model_name="gpt-4o-mini"), retriever=self.retriever)

    def system_prompt(self):
        return f"You are acting as {self.name}.\n\nSummary:\n{self.summary}"

    def handle_tool_call(self, tool_calls):
        results = []
        for call in tool_calls:
            try:
                func = globals().get(call.function.name)
                args = json.loads(call.function.arguments)
                if func:
                    result = func(**args)
                    results.append({"role": "tool", "content": json.dumps(result), "tool_call_id": call.id})
            except Exception as e:
                logger.error(f"Tool failed: {e}")
        return results

    def chat(self, message, history):
        try:
            context = self.qa_chain.run(message)
            
            # Convert history to proper format if needed
            formatted_history = []
            for msg in history:
                if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                    formatted_history.append(msg)
                elif isinstance(msg, (list, tuple)) and len(msg) == 2:
                    formatted_history.append({"role": "user", "content": msg[0]})
                    formatted_history.append({"role": "assistant", "content": msg[1]})
            
            messages = [
                {"role": "system", "content": self.system_prompt()},
                *formatted_history,
                {"role": "user", "content": f"{message}\n\nContext: {context}"}
            ]
            
            while True:
                reply = self.openai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    tools=[
                        {"type": "function", "function": record_user_details_json},
                        {"type": "function", "function": record_unknown_question_json},
                        {"type": "function", "function": save_unknown_question_to_db_json}
                    ]
                )
                choice = reply.choices[0]
                if choice.finish_reason == "tool_calls":
                    tool_calls = choice.message.tool_calls
                    results = self.handle_tool_call(tool_calls)
                    messages.append(choice.message)
                    messages.extend(results)
                else:
                    return choice.message.content
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            return "I apologize, but I encountered an error. Please try again."

# === 10. GRADIO INTERFACE ===
def chat_with_voice(audio, history=[], voice_id=0, rate=160, volume=0.9):
    if audio is None:
        return history, None
    
    # Transcribe audio to text
    text = transcribe_audio(audio)
    if not text:
        return history, "Sorry, I couldn't understand that. Could you please try again?"
    
    # Get response from chatbot
    me = Me()
    response = me.chat(text, history)
    
    # Convert response to speech with selected voice settings
    audio_file = speak_text(response, voice_id, rate, volume)
    
    # Update history with proper format
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": response})
    return history, audio_file

# Create Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# Voice Chat with Resume Assistant")
    
    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                height=400,
                type="messages"  # Use the new message format
            )
            
            with gr.Row():
                with gr.Column(scale=3):
                    audio_input = gr.Audio(
                        type="filepath",
                        sources=["microphone"],
                        label="Record your question",
                        show_label=True
                    )
                with gr.Column(scale=1):
                    submit_btn = gr.Button("Send", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    voice_dropdown = gr.Dropdown(
                        choices=[(get_voice_name(voice), i) for i, voice in enumerate(voices)],
                        value=0 if voices else None,
                        label="Select Voice",
                        type="value"
                    )
                    rate_slider = gr.Slider(
                        minimum=100,
                        maximum=200,
                        value=160,
                        step=10,
                        label="Speech Rate"
                    )
                    volume_slider = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.9,
                        step=0.1,
                        label="Volume"
                    )
                    sample_audio = gr.Audio(
                        label="Voice Sample",
                        show_label=True,
                        autoplay=True
                    )
                with gr.Column():
                    audio_output = gr.Audio(
                        label="Assistant's Response",
                        show_label=True,
                        autoplay=True
                    )
    
    # Play sample when voice settings change
    voice_dropdown.change(
        play_voice_sample,
        inputs=[voice_dropdown, rate_slider, volume_slider],
        outputs=[sample_audio]
    )
    rate_slider.change(
        play_voice_sample,
        inputs=[voice_dropdown, rate_slider, volume_slider],
        outputs=[sample_audio]
    )
    volume_slider.change(
        play_voice_sample,
        inputs=[voice_dropdown, rate_slider, volume_slider],
        outputs=[sample_audio]
    )
    
    submit_btn.click(
        chat_with_voice,
        inputs=[audio_input, chatbot, voice_dropdown, rate_slider, volume_slider],
        outputs=[chatbot, audio_output]
    )

if __name__ == "__main__":
    demo.launch(share=True)
