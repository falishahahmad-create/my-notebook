import requests
import streamlit as st
from bs4 import BeautifulSoup
from pypdf import PdfReader

st.set_page_config(page_title="My Notebook", page_icon="📓", layout="wide")


def read_pdf(file):
    """Get the text from a PDF, with page numbers (useful for citations later)."""
    reader = PdfReader(file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": number, "text": text})
    return pages


def read_website(url):
    """Get the readable text from a web page."""
    response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return [{"page": 1, "text": text}] if text else []


def add_source(name, pages):
    """Save a source in the app's short-term memory."""
    if not pages:
        st.sidebar.error(f"No text found in {name}.")
    elif name in st.session_state.sources:
        st.sidebar.info(f"{name} is already added.")
    else:
        st.session_state.sources[name] = pages
        st.sidebar.success(f"Added {name}")


if "sources" not in st.session_state:
    st.session_state.sources = {}

# ---------- Left side: add sources ----------
st.sidebar.title("📚 Sources")
kind = st.sidebar.radio("What do you want to add?", ["PDF", "Text", "Website"])

if kind == "PDF":
    files = st.sidebar.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)
    if st.sidebar.button("Add PDF") and files:
        for file in files:
            try:
                add_source(file.name, read_pdf(file))
            except Exception:
                st.sidebar.error(f"Could not read {file.name}.")

elif kind == "Text":
    title = st.sidebar.text_input("Title")
    text = st.sidebar.text_area("Paste your notes", height=200)
    if st.sidebar.button("Add text"):
        if title.strip() and text.strip():
            add_source(title.strip(), [{"page": 1, "text": text.strip()}])
        else:
            st.sidebar.warning("Write a title and some notes first.")

else:
    url = st.sidebar.text_input("Website link (starts with https://)")
    if st.sidebar.button("Add website"):
        if url.startswith(("http://", "https://")):
            try:
                add_source(url, read_website(url))
            except requests.RequestException:
                st.sidebar.error("Could not open that website. Try another link.")
        else:
            st.sidebar.warning("The link must start with http:// or https://")

# ---------- Main page: show sources ----------
st.title("📓 My Notebook")

if not st.session_state.sources:
    st.info("Add a source from the sidebar to begin.")
else:
    st.subheader("Your sources")
    for name, pages in list(st.session_state.sources.items()):
        words = sum(len(p["text"].split()) for p in pages)
        with st.expander(f"{name} ({words} words)"):
            st.text(pages[0]["text"][:1000])
            if st.button("Remove", key=f"remove_{name}"):
                del st.session_state.sources[name]
                st.rerun()
