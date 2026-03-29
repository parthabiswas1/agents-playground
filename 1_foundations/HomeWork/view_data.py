# chroma_db_viewer.py
# A simple Gradio app to view, add, and delete documents from Chroma DB

import gradio as gr
import sqlite3
import threading
from datetime import datetime

# Thread-local storage for database connections
thread_local = threading.local()

def get_db_connection():
    """Get a database connection for the current thread."""
    if not hasattr(thread_local, "conn"):
        thread_local.conn = sqlite3.connect("unknown_questions.db")
        thread_local.cursor = thread_local.conn.cursor()
    return thread_local.conn, thread_local.cursor

# Users CRUD Operations
def get_all_users():
    try:
        conn, cursor = get_db_connection()
        cursor.execute("SELECT * FROM users")
        users = cursor.fetchall()
        if not users:
            return "No users found in the database."
        return "\n\n".join([f"ID: {user[0]}\nEmail: {user[1]}\nName: {user[2]}\nNotes: {user[3]}\nLocation: {user[4]}\nTimestamp: {user[5]}" for user in users])
    except Exception as e:
        return f"Error retrieving users: {str(e)}"

def add_user(email, name, notes, location):
    try:
        conn, cursor = get_db_connection()
        cursor.execute("INSERT INTO users (email, name, notes, location) VALUES (?, ?, ?, ?)",
                      (email, name, notes, location))
        conn.commit()
        return "User added successfully."
    except sqlite3.IntegrityError:
        return "Error: Email already exists."
    except Exception as e:
        return f"Error adding user: {str(e)}"

def update_user(user_id, email, name, notes, location):
    try:
        conn, cursor = get_db_connection()
        cursor.execute("UPDATE users SET email=?, name=?, notes=?, location=? WHERE id=?",
                      (email, name, notes, location, user_id))
        conn.commit()
        return "User updated successfully."
    except Exception as e:
        return f"Error updating user: {str(e)}"

def delete_user(user_id):
    try:
        conn, cursor = get_db_connection()
        cursor.execute("DELETE FROM users WHERE id=?", (user_id,))
        conn.commit()
        return "User deleted successfully."
    except Exception as e:
        return f"Error deleting user: {str(e)}"

# Unknown Questions CRUD Operations
def get_all_questions():
    try:
        conn, cursor = get_db_connection()
        cursor.execute("""
            SELECT q.id, q.question, q.timestamp, u.email 
            FROM unknown_questions q 
            LEFT JOIN users u ON q.user_id = u.id
        """)
        questions = cursor.fetchall()
        if not questions:
            return "No questions found in the database."
        return "\n\n".join([f"ID: {q[0]}\nQuestion: {q[1]}\nTimestamp: {q[2]}\nUser: {q[3] or 'Anonymous'}" for q in questions])
    except Exception as e:
        return f"Error retrieving questions: {str(e)}"

def add_question(question, user_id):
    try:
        conn, cursor = get_db_connection()
        cursor.execute("INSERT INTO unknown_questions (question, user_id) VALUES (?, ?)",
                      (question, user_id if user_id else None))
        conn.commit()
        return "Question added successfully."
    except Exception as e:
        return f"Error adding question: {str(e)}"

def update_question(question_id, question, user_id):
    try:
        conn, cursor = get_db_connection()
        cursor.execute("UPDATE unknown_questions SET question=?, user_id=? WHERE id=?",
                      (question, user_id if user_id else None, question_id))
        conn.commit()
        return "Question updated successfully."
    except Exception as e:
        return f"Error updating question: {str(e)}"

def delete_question(question_id):
    try:
        conn, cursor = get_db_connection()
        cursor.execute("DELETE FROM unknown_questions WHERE id=?", (question_id,))
        conn.commit()
        return "Question deleted successfully."
    except Exception as e:
        return f"Error deleting question: {str(e)}"

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("""# Database Management Interface\nManage users and unknown questions in the database.""")

    with gr.Tab("Users Management"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### View Users")
                view_users_btn = gr.Button("Refresh Users List")
                users_output = gr.Textbox(label="Users List", lines=10)
                view_users_btn.click(get_all_users, outputs=users_output)

            with gr.Column():
                gr.Markdown("### Add New User")
                new_user_email = gr.Textbox(label="Email")
                new_user_name = gr.Textbox(label="Name")
                new_user_notes = gr.Textbox(label="Notes")
                new_user_location = gr.Textbox(label="Location")
                add_user_btn = gr.Button("Add User")
                add_user_status = gr.Textbox(label="Status")
                add_user_btn.click(add_user, 
                                 inputs=[new_user_email, new_user_name, new_user_notes, new_user_location],
                                 outputs=add_user_status)

            with gr.Column():
                gr.Markdown("### Update User")
                update_user_id = gr.Number(label="User ID")
                update_user_email = gr.Textbox(label="Email")
                update_user_name = gr.Textbox(label="Name")
                update_user_notes = gr.Textbox(label="Notes")
                update_user_location = gr.Textbox(label="Location")
                update_user_btn = gr.Button("Update User")
                update_user_status = gr.Textbox(label="Status")
                update_user_btn.click(update_user,
                                    inputs=[update_user_id, update_user_email, update_user_name, 
                                           update_user_notes, update_user_location],
                                    outputs=update_user_status)

            with gr.Column():
                gr.Markdown("### Delete User")
                delete_user_id = gr.Number(label="User ID")
                delete_user_btn = gr.Button("Delete User")
                delete_user_status = gr.Textbox(label="Status")
                delete_user_btn.click(delete_user, inputs=delete_user_id, outputs=delete_user_status)

    with gr.Tab("Questions Management"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### View Questions")
                view_questions_btn = gr.Button("Refresh Questions List")
                questions_output = gr.Textbox(label="Questions List", lines=10)
                view_questions_btn.click(get_all_questions, outputs=questions_output)

            with gr.Column():
                gr.Markdown("### Add New Question")
                new_question = gr.Textbox(label="Question")
                new_question_user_id = gr.Number(label="User ID (optional)")
                add_question_btn = gr.Button("Add Question")
                add_question_status = gr.Textbox(label="Status")
                add_question_btn.click(add_question,
                                     inputs=[new_question, new_question_user_id],
                                     outputs=add_question_status)

            with gr.Column():
                gr.Markdown("### Update Question")
                update_question_id = gr.Number(label="Question ID")
                update_question_text = gr.Textbox(label="Question")
                update_question_user_id = gr.Number(label="User ID (optional)")
                update_question_btn = gr.Button("Update Question")
                update_question_status = gr.Textbox(label="Status")
                update_question_btn.click(update_question,
                                        inputs=[update_question_id, update_question_text, update_question_user_id],
                                        outputs=update_question_status)

            with gr.Column():
                gr.Markdown("### Delete Question")
                delete_question_id = gr.Number(label="Question ID")
                delete_question_btn = gr.Button("Delete Question")
                delete_question_status = gr.Textbox(label="Status")
                delete_question_btn.click(delete_question,
                                        inputs=delete_question_id,
                                        outputs=delete_question_status)

if __name__ == "__main__":
    demo.launch()
