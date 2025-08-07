from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
import joblib
import numpy as np
import math
import winsound
import google.generativeai as genai
import os
import traceback


app = Flask(__name__)

# Get the current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the AI model using relative path
model = joblib.load(os.path.join(BASE_DIR, "models", "aqi_model.pkl"))

# Configure Gemini API
API_KEY = "AIzaSyCOsX0pfe8yLqgL2laGDE-ia6VSGcdTMRs"
genai.configure(api_key=API_KEY)

# Initialize Gemini model
model = genai.GenerativeModel('gemini-1.5-flash')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/sample_data', methods=['POST'])
def sample_data():
    try:
        location = request.form.get('location')
        date_str = request.form.get('date')

        if not location or not date_str:
            return jsonify({"error": "Missing required fields: location and date"}), 400

        # Load the dataset using relative path
        df = pd.read_csv(os.path.join(BASE_DIR, "data", "sample_aqi_data.csv"))

        # Filter data for location & date
        filtered = df[(df['station_name'].str.lower() == location.lower()) & (df['date'] == date_str)]

        if not filtered.empty:
            # Convert to HTML table
            table_html = filtered.to_html(classes="aqi-table", index=False)
            data_for_js = filtered.to_dict(orient='records')
            
            # Convert values to standard Python types for JSON serialization
            aqi_value = float(filtered['aqi'].iloc[0])
            pm25_value = float(filtered['pm25'].iloc[0])
            pm10_value = float(filtered['pm10'].iloc[0])
            o3_value = float(filtered['o3'].iloc[0])
            no2_value = float(filtered['no2'].iloc[0])
            so2_value = float(filtered['so2'].iloc[0])
            co_value = float(filtered['co'].iloc[0])

            # Extract AQI metrics
            aqi_metrics = {
                "aqi": aqi_value,
                "pm25": pm25_value,
                "pm10": pm10_value,
                "o3": o3_value,
                "no2": no2_value,
                "so2": so2_value,
                "co": co_value
            }

            # Store AQI metrics in a JSON file using relative path
            metrics_path = os.path.join(BASE_DIR, "data", "aqi_metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(aqi_metrics, f)

            return render_template(
                'sample_data.html',
                location=location,
                date=date_str,
                tables=[table_html],
                aqi_data=json.dumps(data_for_js),
                predicted_aqi=None,
                aqi_value=aqi_value,
                message=None
            )

        return jsonify({"error": "No data available for selected location and date"}), 404

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_input = request.form.get('user_input')
    if not user_input:
        return jsonify({"error": "No input provided"}), 400

    try:
        # Check if AQI metrics file exists
        metrics_path = os.path.join(BASE_DIR, "data", "aqi_metrics.json")
        if not os.path.exists(metrics_path):
            # If no AQI data is available, use a general context
            pre_prompt = """
            You are an AI assistant specialized in air quality and environmental science.
            Please provide helpful information about air quality, pollution, and environmental health.
            """
        else:
            # Load AQI metrics for context
            with open(metrics_path, "r") as f:
                aqi_metrics = json.load(f)

            # Pre-prompt for Gemini API with AQI data
            pre_prompt = f"""
            You are an AI assistant specialized in air quality and environmental science.
            Based on the following AQI data:
            - AQI: {aqi_metrics['aqi']}
            - PM2.5: {aqi_metrics['pm25']}
            - PM10: {aqi_metrics['pm10']}
            - O3: {aqi_metrics['o3']}
            - NO2: {aqi_metrics['no2']}
            - SO2: {aqi_metrics['so2']}
            - CO: {aqi_metrics['co']}

            Please analyze and provide insights about:
            1. The current air quality situation
            2. Potential health impacts
            3. Recommendations for improvement
            4. Answer any specific questions about the data
            """

        # Generate response using Gemini
        response = model.generate_content(pre_prompt + "\nUser Query: " + user_input)
        
        if response.text:
            chat_response = response.text
        else:
            chat_response = "I apologize, but I couldn't generate a response at this time. Please try again."

    except Exception as e:
        print("Error in chat endpoint:")
        traceback.print_exc()
        chat_response = f"Error: {str(e)}"

    return jsonify({"reply": chat_response})

if __name__ == "__main__":
    app.run(debug=True)
