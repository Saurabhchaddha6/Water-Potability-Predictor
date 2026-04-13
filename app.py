from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the input values from the form
    ph = float(request.form['ph'])
    hardness = float(request.form['hardness'])
    solids = float(request.form['solids'])
    chloramines = float(request.form['chloramines'])
    sulfate = float(request.form['sulfate'])
    conductivity = float(request.form['conductivity'])
    organic_carbon = float(request.form['organic_carbon'])
    trihalomethanes = float(request.form['trihalomethanes'])
    turbidity = float(request.form['turbidity'])
    
    # Prepare the input data for prediction
    input_data = np.array([[ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]])
    
    # Print the input data for debugging
    print("Input data:", input_data)
    
    # Scale the input data using the scaler
    input_data_scaled = scaler.transform(input_data)
    
    # Print the scaled input data for debugging
    print("Scaled input data:", input_data_scaled)
    
    # Make prediction
    prediction = model.predict(input_data_scaled)
    
    # Print the prediction for debugging
    print("Prediction:", prediction)
    
    # Return the result
    result = 'Safe' if prediction[0] == 1 else 'Unsafe'
    return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
