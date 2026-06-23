from flask import Flask,request,jsonify
import joblib


app=Flask(__name__)


model=joblib.load("model/crop_model.pkl")


@app.route("/predict",methods=["POST"])
def predict():

    data=request.json

    result=model.predict([[
        data["Nitrogen"],
        data["Phosphorus"],
        data["Potassium"],
        data["Rainfall"]
    ]])


    return jsonify({
        "recommended_crop":result[0]
    })


app.run(debug=True)