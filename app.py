from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and columns
model = joblib.load("house_price_model.pkl")
model_columns = joblib.load("model_columns.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form inputs
    area = float(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    location = request.form['location']
    age = int(request.form['age'])

    # Prepare base input dictionary with all possible location dummies
    input_dict = {
        'Area': [area],
        'Bedrooms': [bedrooms],
        'Age': [age],
        'Location_Countryside': [0],
        'Location_Downtown': [0],
        'Location_Suburb': [0]
    }

    # Set the location flag
    if location == 'Countryside':
        input_dict['Location_Countryside'] = [1]
    elif location == 'Downtown':
        input_dict['Location_Downtown'] = [1]
    elif location == 'Suburb':
        input_dict['Location_Suburb'] = [1]

    # Convert to DataFrame
    input_df = pd.DataFrame(input_dict)

    # 🔧 Ensure all model columns exist and are in the correct order
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = 0  # add missing column with default 0
    input_df = input_df[model_columns]  # reorder columns to match model training

    # Predict price
    prediction = model.predict(input_df)[0]

    return render_template(
        'index.html',
        prediction_text=f'Estimated House Price: ${prediction:,.2f}'
    )

if __name__ == "__main__":
    app.run(debug=True)
