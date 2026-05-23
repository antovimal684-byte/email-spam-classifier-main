from flask import Flask, render_template, request, jsonify
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords')

app = Flask(__name__)

ps = PorterStemmer()

try:
    model = pickle.load(open('model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
except:
    model = None
    vectorizer = None

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stopwords.words('english')
    ]

    return " ".join(words)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    if model is None or vectorizer is None:
        return jsonify({
            'prediction': 'Model not trained',
            'confidence': 0
        })

    message = request.form['message']

    cleaned_message = preprocess_text(message)

    vector_input = vectorizer.transform([cleaned_message])

    prediction = model.predict(vector_input)[0]

    probability = model.predict_proba(vector_input)

    confidence = round(max(probability[0]) * 100, 2)

    result = "Spam" if prediction == 1 else "Ham"

    return jsonify({
        'prediction': result,
        'confidence': confidence
    })

if __name__ == '__main__':
    app.run(debug=True)