from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load the trained Random Forest model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Label Encoding for categorical columns
le_cut = LabelEncoder()
le_color = LabelEncoder()
le_clarity = LabelEncoder()

# Fitting label encoders (Use same categories from training data)
cut_classes = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_classes = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
clarity_classes = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

le_cut.fit(cut_classes)
le_color.fit(color_classes)
le_clarity.fit(clarity_classes)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input
        carat = float(request.form['carat'])
        cut = request.form['cut']
        color = request.form['color']
        clarity = request.form['clarity']
        depth = float(request.form['depth'])
        table = float(request.form['table'])

        # Encode categorical values
        cut_encoded = le_cut.transform([cut])[0]
        color_encoded = le_color.transform([color])[0]
        clarity_encoded = le_clarity.transform([clarity])[0]

        # Create input array for model
        input_data = np.array([[carat, cut_encoded, color_encoded, clarity_encoded, depth, table]])

        # Predict price
        predicted_price = model.predict(input_data)[0]

        return render_template('result.html', price=predicted_price)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)
