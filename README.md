Advance_RAG – PDF Question Answering System
An AI-powered document question-answering project that lets users upload a PDF and ask questions about its contents. The application uses a Retrieval-Augmented Generation (RAG) workflow and Google's Gemini API to generate answers grounded in the uploaded document.
Project note: This README describes the intended end-to-end RAG workflow based on the project name and the Gemini model initialization shared by the author (genai.GenerativeModel(...)). The actual Python source files were not included with the uploaded .env and .gitignore, so verify the implementation-specific details (framework, PDF parser, chunking method, embedding model, vector database, and exact run command) against your code before publishing this README.

1. What does this project do?
Advance_RAG allows a user to:
1. Start the application.
2. Upload a PDF document.
3. Extract readable text from the PDF.
4. Split the extracted text into smaller sections (chunks).
5. Convert those sections into numerical representations (embeddings).
6. Store the embeddings in a searchable vector index.
7. Ask questions in natural language.
8. Retrieve the document sections most relevant to each question.
9. Send the question and retrieved context to Gemini.
10. Display an answer based on the available document context.
The main goal is to make long PDF documents easier to understand without manually searching every page.
2. What is RAG?
RAG stands for Retrieval-Augmented Generation.

A normal language model generates an answer from the information it learned during training. A RAG application first searches an external knowledge source—in this project, the uploaded PDF—and then provides the most relevant information to the language model.


# How to run:-

Step 1 – Clone the repository
git clone YOUR_GITHUB_REPOSITORY_URL
Move into the project directory:
cd Advance_RAG

Step 2 – Create a virtual environment
On Windows:
python -m venv Environment
Activate it:
Environment\Scripts\activate

Step 3 – Install dependencies
If your project contains a requirements.txt file:
pip install -r requirements.txt
If it does not, create one from the actual dependencies used in your project. Do not install arbitrary packages based only on this README.

Step 4 – Configure the Gemini API key
Create a .env file in the root project directory:
GEMINI_API_KEY=YOUR_GEMINI_API_KEY

Step 5 – Run the application
If the project is a Streamlit application, use:
streamlit run app.py

