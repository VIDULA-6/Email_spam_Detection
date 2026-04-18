from src.predict import predict_email

email = input("Enter email message: ")

result = predict_email(email)

print("Prediction:", result)