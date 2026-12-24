
import os
import gradio as gr
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_openai import ChatOpenAI

# Load Groq API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

# Connect to Groq AI
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

# Read uploaded PDF and answer questions

def answer_hr(pdf_file, question, history=None):

    if pdf_file is None:
        return "Please upload an HR policy PDF."

    if not question.strip():
        return "Please enter your question."

    try:
        reader = PdfReader(pdf_file)
        hr_policy = ""

        for page in reader.pages:
            hr_policy += page.extract_text() or ""

        if not hr_policy.strip():
            return "No readable text found in this PDF."

        conversation = ""

        if history:
            for item in history[-6:]:
                if isinstance(item, dict):
                    role = item.get("role", "user")
                    content = item.get("content", "")
                    if isinstance(content, str):
                        conversation += f"{role}: {content}\n"

                elif isinstance(item, (list, tuple)):
                    if len(item) >= 2:
                        conversation += f"Employee: {item[0]}\n"
                        conversation += f"HR Assistant: {item[1]}\n"

        prompt = f"""
        You are a professional HR Assistant.

        Answer the employee using ONLY the HR policy below.

        Use the previous conversation to understand follow-up questions.
        Do not invent information.
        If the answer is unavailable, say:
        This information is not available in the HR policy.

        PREVIOUS CONVERSATION:
        {conversation}

        HR POLICY:
        {hr_policy}

        EMPLOYEE QUESTION:
        {question}
        """

        response = llm.invoke(prompt)
        return response.content

    except Exception as e:
        return f"Error: {str(e)}"

# Create Gradio chatbot interface

def chat_with_hr(message, history):
    pdf_file = "HR-Policy.pdf"
    return answer_hr(pdf_file, message, history)


app = gr.ChatInterface(
    fn=chat_with_hr,
    title="AI-Powered HR Assistant",
    description="""
    Welcome to your company's HR Helpdesk!
    Ask questions about leave policies, working hours,
    attendance, holidays and other HR-related topics.
    """,
    examples=[
        "How many annual leave days are available?",
        "What is the sick leave policy?",
        "Who is the company CEO?",
        "What are the working hours?",
        "What is the attendance policy?"
    ],
    chatbot=gr.Chatbot(height=450),
    textbox=gr.Textbox(
        placeholder="Type your HR-related question here...",
        lines=1,
        max_lines=3
    )
)
app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
