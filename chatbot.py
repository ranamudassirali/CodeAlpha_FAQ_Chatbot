import nltk
import tkinter as tk
from tkinter import scrolledtext, messagebox
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer

# NLTK Resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

# 1. FAQ Data
faq_data = {
    "What is Python?": "Python is a high-level, interpreted programming language known for its readability.",
    "How to install libraries?": "You can install libraries using the 'pip install library_name' command in your terminal.",
    "What is an API?": "An API (Application Programming Interface) allows two applications to talk to each other.",
    "How to use this chatbot?": "Just type your question in the box below and press Send!",
    "What is CodeAlpha?": "CodeAlpha is an internship platform providing hands-on experience in tech domains."
}

questions = list(faq_data.keys())
answers = list(faq_data.values())
lemmatizer = WordNetLemmatizer()

# 2. NLP Logic
def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    return " ".join([lemmatizer.lemmatize(token) for token in tokens if token.isalnum()])

def get_response(user_input):
    processed_input = preprocess(user_input)
    processed_questions = [preprocess(q) for q in questions]
    
    vectorizer = TfidfVectorizer()
    all_texts = processed_questions + [processed_input]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    index = np.argmax(similarities)
    
    if similarities[0][index] < 0.2:
        return "I'm sorry, I couldn't find an answer to that in my FAQs."
    else:
        return answers[index]

# 3. GUI Setup
class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CodeAlpha FAQ Chatbot")
        self.root.geometry("500x600")
        self.root.configure(bg="#f0f2f5")

        # Chat Window
        self.chat_window = scrolledtext.ScrolledText(root, state='disabled', wrap=tk.WORD, font=("Arial", 11))
        self.chat_window.place(x=10, y=10, width=480, height=500)
        self.chat_window.configure(bg="white", fg="black")

        # Entry Box
        self.entry_box = tk.Entry(root, font=("Arial", 12))
        self.entry_box.place(x=10, y=520, width=380, height=40)
        self.entry_box.bind("<Return>", lambda event: self.send_message()) # Enter key support

        # Send Button
        self.send_button = tk.Button(root, text="Send", command=self.send_message, bg="#0084ff", fg="white", font=("Arial", 10, "bold"))
        self.send_button.place(x=400, y=520, width=90, height=40)

        # Welcome Message
        self.display_message("Bot: Hello! I am your FAQ assistant. How can I help you today?")

    def send_message(self):
        msg = self.entry_box.get().strip()
        self.entry_box.delete(0, tk.END)

        if msg:
            self.display_message(f"You: {msg}")
            response = get_response(msg)
            self.display_message(f"Bot: {response}")

    def display_message(self, message):
        self.chat_window.configure(state='normal')
        self.chat_window.insert(tk.END, message + "\n\n")
        self.chat_window.configure(state='disabled')
        self.chat_window.yview(tk.END)

if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()