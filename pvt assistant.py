from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import ollama
import chromadb

#crating pdf reader
def read_pdf():    #add file path in parenthesis when document is there
    reader=PdfReader()   #add file path in parenthesis when document is there
    text = ""   #creates an empty string to store all the content of PDF
    
    #loop to store all the pdf document
    for page in reader.pages:
        text = text + page.extract_text()
    
    return text

#loading the uploaded pdf
notes = read_pdf()    #add file path in parenthesis when document is there
solution = read_pdf()

#now we will split the content of the pdf into small chunks that is readable by AI
split = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
solution_chunk= split.split_text(solution)
notes_chunk= split.split_text(notes)

#creating embedding model (idk wtf is this I just copied pasted this line)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

#create vector database
client = chromadb.Client()
collection_solution = client.create_collection(name="solution_db")

for i,chunk in enumerate(solution_chunk):
    collection_solution.add(
        documents=[chunk],
        ids=[str(i)]
    )

collection_notes = client.create_collection(name="notes_db")

for i,chunk in enumerate(notes_chunk):
    collection_notes.add(
        documents=[chunk],
        ids =[str(i)]
    )

#ask the question or upload the question file (pdf)
querry = input("Enter your Question:") #if the question is of one line.
question_text = read_pdf()#add the file path for questions pdf 

#split the questions inside question pdf so the python reads one question at a time and answer that
questions=question_text.split("/n")

questions = [q.strip() for q in questions if len(q.strip()) > 10] 
# basically this will clean the question remove spaces from front and back and then if the length of question becomes less than 10 it will ignore it we can also choose a smaller number.

for q,query in enumerate(questions,start=1):
    
    #first searching in solutions database:
    solution_result = collection_solution.query(
        query_texts=[query],
        n_results=3
    )
    
    solution_content = "/n" .join(solution_result["documents"][0])
    
    #next we search for answer in notes database:
    notes_result = collection_notes.query(
        query_texts=[query],
        n_results=2
    )
    
    notes_content = "/n".join(notes_result["documents"][0])
    
#send this to OLLAMA for AI processing
prompt = f"""
    You are an exam assistant.

    RULES:
    1. Prefer answers from SOLUTION content.
    2. Use NOTES content only if solution is incomplete.
    3. Do NOT add outside knowledge.

    QUESTION:
    {query}

    SOLUTION CONTENT:
    {solution_content}

    NOTES CONTENT:
    {notes_content}

    Write a clear, exam-ready answer.
    """

#sending the prompt pe gave to ollama AI in the system and retreving the answer:
respons = ollama.chat(
    model="mistral",
    messages=[{"role": "user", "content": prompt}],
    options={"num_ctx": 2048})

#getting the information printed which we extracted from the AI
print(f"\nQUESTION {q}: {query}")
print("ANSWER:")
print(respons["message"]["content"])
print("-" * 60)