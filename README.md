# CodeAlpha_FAQ_Chatbot

## Project Overview
This is a GUI-based FAQ Chatbot developed as part of the CodeAlpha Internship. The chatbot uses Natural Language Processing (NLP) techniques to understand user queries and match them with the most relevant answers from a predefined FAQ database.

## Features
- **Graphical User Interface (GUI)**: A clean and simple chat window built with Tkinter.
- **NLP Processing**: Uses NLTK for tokenization and lemmatization to clean user input.
- **Smart Matching**: Employs TF-IDF Vectorization and Cosine Similarity to find the best matching FAQ, even if the user's wording is slightly different.
- **Real-time Interaction**: Interactive chat window with support for the "Enter" key to send messages.

## Technologies Used
- **Python 3.x**
- **Tkinter**: For the graphical user interface.
- **NLTK**: For text preprocessing (Tokenization, Lemmatization).
- **Scikit-learn**: For TF-IDF Vectorization and Cosine Similarity.
- **NumPy**: For mathematical operations.

## How to Run
1. Clone this repository to your local machine.
2. Ensure you have Python installed.
3. Install the required libraries:
   ```bash
   pip install nltk scikit-learn numpy