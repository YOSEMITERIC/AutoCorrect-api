from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware

import nltk
from nltk.corpus import words
import textdistance

# --- setup ---
app = FastAPI()

# allow frontend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for demo: allow everything
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# download corpus if not already available
nltk.download("words")
word_list = words.words()

class Body(BaseModel):
    text: str

def autocorrect_word(input_word: str) -> str:
    # find closest word in dictionary
    closest = min(word_list, key=lambda w: textdistance.levenshtein(input_word.lower(), w.lower()))
    return closest

def autocorrect_text(text: str) -> str:
    tokens = text.split()
    corrected = [autocorrect_word(t) for t in tokens]
    return " ".join(corrected)

@app.get("/")
def health():
    return {"ok": True}

@app.post("/correct")
def correct(b: Body):
    return {"original": b.text, "corrected": autocorrect_text(b.text)}
