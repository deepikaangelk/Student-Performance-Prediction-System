from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("C:\\Users\\deepi\\Music\\Machine learning projects\\Student performance evaluator\\studentmodel.pkl", "rb"))

FEATURES = ['Attendance', 'Previous_Marks', 'Assignments', 'Internal_Marks']

# Grade function
def get_grade(marks):
    if marks >= 85:
        return "A"
    elif marks >= 60:
        return "B"
    else:
        return "C"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    attendance = float(request.form['attendance'])
    internal = float(request.form['internal'])
    previous = float(request.form['previous'])
    assignment = float(request.form['assignment'])

    new_student = pd.DataFrame(
        [[attendance, previous, assignment, internal]],
        columns=FEATURES
    )

    prediction = model.predict(new_student)
    result = "Pass" if prediction[0] == 1 else "Fail"
    grade = get_grade(previous)

    return render_template('index.html', result=result, grade=grade)

if __name__ == "__main__":
    app.run(debug=True)