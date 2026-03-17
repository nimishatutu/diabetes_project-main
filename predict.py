import pandas as pd

def make_prediction(model, scaler, input_data):
    columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    ]

    input_df = pd.DataFrame([input_data], columns=columns)

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        return "Diabetic"
    else:
        return "Not Diabetic"