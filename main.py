from preprocessing import load_data, preprocess_data
from train_model import train_model, save_model
from evaluate import evaluate_model
from predict import make_prediction

def main():
    # Step 1: Load data
    data = load_data("data/diabetes.csv")

    # Step 2: Preprocess
    X, y, scaler = preprocess_data(data)

    # Step 3: Train model
    model, X_test, y_test = train_model(X, y)

    # Step 4: Evaluate
    evaluate_model(model, X_test, y_test)

    # Step 5: Save model (IMPORTANT)
    save_model(model, scaler)

if __name__ == "__main__":
    main()