from flask import Flask, request, jsonify   #some ML engg prefer flask for lightweight APIs, & will cover FASTAPI later   
import joblib
import os
from pathlib import Path

app = Flask(__name__)
MODEL_PATH = Path("artifacts/model.pkl")  #path of the trained model

if not MODEL_PATH.exists():
    # convenience: train if model missing
    import train as _train
    _train.main()                           #verify if model exists, else train & store the training model in artifacts folder

model = joblib.load(MODEL_PATH)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})           #health check endpoint of the API

@app.route("/predict", methods=["POST"]) #-------------- most important part---- API is available on location/predict & API accepts POST requests. Most of the model use post or put requests to send data to the model with input features.
def predict():                                                  
    data = request.get_json()            #input feature are read in JSON format (reuest.get_json())  
    if not data or "features" not in data:
        return jsonify({"error": "send JSON with key 'features'"}), 400   #the feature are verified if input feature are in expected format
    features = data["features"]
    try:
        pred = model.predict([features])        #ML engg. runs the model wit the input feature model.predict followed by the feature which are in JSON format   
        return jsonify({"prediction": int(pred[0])})
    except Exception as e:                      #if any error occurs during prediction, it is caught and returned as a JSON response with a 500 status code.
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":                          # this line is actually running the API 
    app.run(host="0.0.0.0", port=5001)              #the API is hosted on all available IP addresses of the machine 
