
import streamlit as st
import numpy as np
import random
import io

from openai import OpenAI
from pypdf import PdfReader
from docx import Document
from pptx import Presentation


# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="StudyLM AI",
    page_icon="🍓",
    layout="wide"
)

# =====================================
# CUTE DESIGN
# =====================================

st.markdown("""
<style>

.stApp {
    background: #fff7fc;
}

h1, h2, h3 {
    color: #754778;
}

section[data-testid="stSidebar"] {
    background: #fce8f3;
}

.stButton button {
    background: #edb9d5;
    color: #633c67;
    border-radius: 15px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background: #e99bc5;
    color: white;
}

div[data-testid="stChatMessage"] {
    background: white;
    border-radius: 15px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# API CONNECTION
# =====================================

def get_client():

    try:
        key = st.secrets["OPENAI_API_KEY"]

        return OpenAI(api_key=key)

    except Exception:

        st.error(
            "API key missing! Add OPENAI_API_KEY "
            "to your Streamlit secrets."
        )

        st.stop()


client = get_client()

MODEL = st.secrets.get(
    "OPENAI_MODEL",
    "gpt-6.2-astra"
)


# =====================================
# SESSION STORAGE
# =====================================

if "documents" not in st.session_state:
    st.session_state.documents = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "notes" not in st.session_state:
    st.session_state.notes = []


# =====================================
# CUTE LOADING ANIMATION
# =====================================

def cute_loading(message):

    food = random.choice([
        "🍓", "🧁", "🍩", "🍰",
        "🍒", "🍪", "🍭", "🍦"
    ])

    st.markdown(f"""
    <div style="
        background:linear-gradient(
            135deg,#ffe3f1,#f0e3ff
        );
        padding:30px;
        border-radius:25px;
        text-align:center;
    ">

        <div style="
            font-size:65px;
            animation:bounce 0.8s infinite alternate;
        ">
            {food}
        </div>

        <h3>{message}</h3>

        <p>Something sweet is cooking! 💗</p>

    </div>

    <style>

    @keyframes bounce {{
        from {{transform:translateY(0px);}}
        to {{transform:translateY(-15px);}}
    }}

    </style>
    """, unsafe_allow_html=True)


# =====================================
# TEXT EXTRACTION
# =====================================

def extract_text(file):

    name = file.name.lower()
    data = file.getvalue()

    pages = []

    if name.endswith(".pdf"):

        reader = PdfReader(io.BytesIO(data))

        for i, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():

                pages.append((
                    text,
                    f"Page {i + 1}"
                ))

    elif name.endswith(".docx"):

        doc = Document(io.BytesIO(data))

        text = "\n".join(
            p.text for p in doc.paragraphs
        )

        pages.append((text, "Document"))

    elif name.endswith(".pptx"):

        presentation = Presentation(
            io.BytesIO(data)
        )

        for i, slide in enumerate(
            presentation.slides
        ):

            text = "\n".join(
                shape.text
                for shape in slide.shapes
                if hasattr(shape, "text")
            )

            pages.append((
                text,
                f"Slide {i + 1}"
            ))

    elif name.endswith(".txt"):

        text = data.decode(
            "utf-8",
            errors="ignore"
        )

        pages.append((text, "Text file"))

    return pages


# =====================================
# TEXT CHUNKING
# =====================================

def make_chunks(text, size=650, overlap=100):

    words = text.split()

    chunks = []

    for start in range(
        0,
        len(words),
        size - overlap
    ):

        chunk = " ".join(
            words[start:start + size]
        )

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# =====================================
# EMBEDDINGS
# =====================================

def create_embeddings(texts):

    response = client.embeddings.create(

        model="text-embedding-3-small",

        input=texts

    )

    return [
        item.embedding
        for item in response.data
    ]


# =====================================
# PROCESS DOCUMENTS
# =====================================

def process_documents(files):

    documents = []

    for file in files:

        pages = extract_text(file)

        for page_text, location in pages:

            chunks = make_chunks(page_text)

            for i, chunk in enumerate(chunks):

                documents.append({

                    "source": file.name,

                    "location": location,

                    "chunk": i + 1,

                    "text": chunk

                })

    if not documents:

        raise ValueError(
            "No readable text found in your files."
        )

    if len(documents) > 80:

        documents = documents[:80]

    for start in range(
        0,
        len(documents),
        32
    ):

        batch = documents[start:start + 32]

        vectors = create_embeddings([
            item["text"]
            for item in batch
        ])

        for item, vector in zip(batch, vectors):

            item["embedding"] = vector

    return documents


# =====================================
# DOCUMENT SEARCH
# =====================================

def search_documents(question):

    docs = st.session_state.documents

    if not docs:
        return []

    query_vector = create_embeddings([
        question
    ])[0]

    results = []

    for doc in docs:

        vector = np.array(doc["embedding"])

        query = np.array(query_vector)

        similarity = np.dot(
            vector,
            query
        ) / (
            np.linalg.norm(vector)
            * np.linalg.norm(query)
            + 1e-10
        )

        results.append((
            float(similarity),
            doc
        ))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return [
        doc for score, doc in results[:5]
    ]


# =====================================
# AI RESPONSE
# =====================================

def ask_ai(prompt, context):

    response = client.responses.create(

        model=MODEL,

        instructions="""
        You are StudyLM AI.

        You are a friendly academic research assistant.

        Answer clearly and helpfully.

        Use the provided document context.

        Never invent citations.

        If the documents do not contain the answer,
        say so clearly.

        Explain difficult concepts simply.
        """,

        input=f"""
        DOCUMENT CONTEXT:

        {context}

        USER REQUEST:

        {prompt}
        """

    )

    return response.output_text


# =====================================
# CONTEXT
# =====================================

def build_context(results):

    context = ""

    for item in results:

        context += f"""

SOURCE: {item['source']}

LOCATION: {item['location']}

CONTENT:

{item['text']}

"""

    return context


# =====================================
# HEADER
# =====================================

st.title("🍓 StudyLM AI")

st.markdown(
    "### Your little AI-powered learning world 🎀"
)

st.write(
    "Upload your sources, ask questions, "
    "and discover knowledge with AI."
)

st.divider()


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("📚 My Notebook")

    st.write("Your knowledge collection 💗")

    files = st.file_uploader(

        "Upload your sources",

        type=[
            "pdf",
            "docx",
            "pptx",
            "txt"
        ],

        accept_multiple_files=True

    )

    if st.button(
        "✨ Process My Sources",
        use_container_width=True
    ):

        if files:

            try:

                with st.spinner(
                    "🍓 Reading your documents..."
                ):

                    st.session_state.documents = (
                        process_documents(files)
                    )

                    st.session_state.messages = []

                st.success(
                    "Your notebook is ready! 🎉"
                )

            except Exception as error:

                st.error(str(error))

        else:

            st.warning(
                "Please upload some documents first."
            )

    st.divider()

    if st.session_state.documents:

        st.success(
            f"{len(st.session_state.documents)} "
            "sections indexed"
        )

        sources = set(
            d["source"]
            for d in st.session_state.documents
        )

        for source in sources:

            st.write("📄", source)

    if st.button("🗑️ Clear Notebook"):

        st.session_state.documents = []

        st.session_state.messages = []

        st.rerun()


# =====================================
# MAIN TABS
# =====================================

chat, summary, studio, notes = st.tabs([

    "💬 AI Chat",

    "📝 Summary",

    "✨ Study Studio",

    "📒 Notes"

])


# =====================================
# CHAT
# =====================================

with chat:

    st.header("💬 Chat with your sources")

    if not st.session_state.documents:

        st.info(
            "Upload documents to start chatting! 🍓"
        )

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(message["content"])

    question = st.chat_input(
        "Ask your notebook anything..."
    )

    if question:

        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "🧁 Thinking..."
                ):

                    results = search_documents(
                        question
                    )

                    context = build_context(results)

                    answer = ask_ai(
                        question,
                        context
                    )

                    citations = "\n\n**📚 Sources:**\n"

                    for item in results:

                        citations += (
                            f"- {item['source']} "
                            f"({item['location']})\n"
                        )

                    final_answer = answer + citations

                    st.markdown(final_answer)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": final_answer

                })

            except Exception as error:

                st.error(str(error))


# =====================================
# SUMMARY
# =====================================

with summary:

    st.header("📝 AI Document Summary")

    if st.button("🍓 Generate Summary"):

        if st.session_state.documents:

            try:

                with st.spinner(
                    "🍰 Preparing your summary..."
                ):

                    results = search_documents(
                        "Main topics, important ideas, "
                        "key facts and conclusions"
                    )

                    context = build_context(results)

                    result = ask_ai(

                        """
                        Create a detailed summary.

                        Include:
                        - Introduction
                        - Main ideas
                        - Important facts
                        - Key concepts
                        - Conclusions
                        """,

                        context

                    )

                    st.markdown(result)

            except Exception as error:

                st.error(str(error))

        else:

            st.warning("Upload documents first!")


# =====================================
# STUDY STUDIO
# =====================================

with studio:

    st.header("✨ Your AI Study Studio")

    task = st.selectbox(

        "Choose your study tool",

        [

            "Study Guide",

            "Flashcards",

            "Quiz",

            "FAQs",

            "Mind Map",

            "Audio Overview Script",

            "Timeline"

        ]

    )

    if st.button("✨ Generate"):

        if st.session_state.documents:

            try:

                prompts = {

                    "Study Guide": """
                    Create a comprehensive study guide
                    with headings, definitions, examples
                    and important revision points.
                    """,

                    "Flashcards": """
                    Create 15 educational flashcards.
                    Include a question and answer for each.
                    """,

                    "Quiz": """
                    Create 10 multiple choice questions.
                    Include four options, correct answers
                    and explanations.
                    """,

                    "FAQs": """
                    Create 15 frequently asked questions
                    with answers.
                    """,

                    "Mind Map": """
                    Create a hierarchical text-based mind map
                    with main topics and subtopics.
                    """,

                    "Audio Overview Script": """
                    Create an engaging educational podcast
                    script featuring two hosts discussing
                    the important concepts.
                    """,

                    "Timeline": """
                    Extract important dates and events.
                    Present them chronologically.
                    Do not invent dates.
                    """

                }

                with st.spinner(
                    "🍓 Creating something wonderful..."
                ):

                    results = search_documents(
                        task + " important concepts"
                    )

                    context = build_context(results)

                    result = ask_ai(
                        prompts[task],
                        context
                    )

                    st.markdown(result)

            except Exception as error:

                st.error(str(error))

        else:

            st.warning(
                "Upload documents before using Study Studio."
            )


# =====================================
# NOTES
# =====================================

with notes:

    st.header("📒 My Personal Notes")

    note = st.text_area(
        "Write your thoughts here...",
        height=150
    )

    if st.button("💗 Save Note"):

        if note.strip():

            st.session_state.notes.append(note)

            st.success("Note saved!")

    st.divider()

    for i, saved in enumerate(
        st.session_state.notes
    ):

        st.markdown(
            f"### 📝 Note {i + 1}"
        )

        st.write(saved)


# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <center>
    🍓 StudyLM AI 🎀

    <br>

    Your knowledge, your notebook, your world.

    <br>

    Made with 💗
    </center>
    """,

    unsafe_allow_html=True
)
