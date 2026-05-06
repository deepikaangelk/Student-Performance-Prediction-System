import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import pickle

# Sample data - replace with your actual data
data = {
    'Attendance': [85, 90, 75, 95, 80, 70, 88, 92, 65, 78],
    'Previous_Marks': [78, 85, 60, 92, 75, 55, 80, 88, 50, 70],
    'Assignments': [80, 90, 70, 95, 85, 60, 88, 92, 55, 75],
    'Internal_Marks': [82, 87, 65, 94, 78, 58, 85, 90, 52, 72],
    'Pass': [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]  # 1 for Pass, 0 for Fail
}

df = pd.DataFrame(data)

# Features and target
X = df[['Attendance', 'Previous_Marks', 'Assignments', 'Internal_Marks']]
y = df['Pass']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model
with open('studentmodel.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")