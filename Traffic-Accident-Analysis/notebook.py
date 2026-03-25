# ===============================
# IMPORT LIBRARIES
# ===============================
import pandas as pd
import matplotlib.pyplot as plt

# ===============================
# LOAD DATASET
# ===============================
df = pd.read_csv(r"C:\Users\Server\Downloads\accident.csv")

# ===============================
# DATA UNDERSTANDING
# ===============================
print("Columns:\n", df.columns)
print("\nInfo:\n")
print(df.info())

print("\nMissing Values:\n", df.isnull().sum())
print("\nSummary:\n", df.describe())

# ===============================
# DATA CLEANING
# ===============================
# Fill missing categorical values
df['Traffic Control Presence'].fillna('Unknown', inplace=True)
df['Driver License Status'].fillna('Unknown', inplace=True)

# ===============================
# DATA VISUALIZATION
# ===============================

# Weather Conditions
df['Weather Conditions'].value_counts().plot(kind='bar')
plt.title("Accidents by Weather Conditions")
plt.xticks(rotation=45)
plt.show()

# Road Condition
df['Road Condition'].value_counts().plot(kind='bar')
plt.title("Accidents by Road Condition")
plt.xticks(rotation=45)
plt.show()

# Time of Day
df['Time of Day'].value_counts().plot(kind='bar')
plt.title("Accidents by Time of Day")
plt.xticks(rotation=45)
plt.show()

# Accident Severity
df['Accident Severity'].value_counts().plot(kind='bar')
plt.title("Accident Severity Distribution")
plt.show()

# ===============================
# MACHINE LEARNING MODEL
# ===============================
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Select features
X = df[['Number of Vehicles Involved',
        'Number of Casualties',
        'Speed Limit (km/h)',
        'Driver Age',
        'Weather Conditions',
        'Road Condition',
        'Lighting Conditions',
        'Alcohol Involvement']]

# Target variable
y = df['Accident Severity']

# Convert categorical to numeric
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Accuracy
print("\nModel Accuracy:", accuracy_score(y_test, pred))

# Show sample predictions
print("\nSample Predictions:\n", pred[:10])