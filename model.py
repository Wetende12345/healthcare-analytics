import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib
from dotenv import load_dotenv
import os

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

def train_model():
    print("Loading data from PostgreSQL...")
    df = pd.read_sql("SELECT * FROM patients", engine)
    print(f"Original shape: {df.shape}")
    
    # === Better Feature Engineering ===
    df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])
    df['Discharge Date'] = pd.to_datetime(df['Discharge Date'])
    
    df['Length of Stay (days)'] = (df['Discharge Date'] - df['Date of Admission']).dt.days
    df['Admission Year'] = df['Date of Admission'].dt.year
    df['Admission Month'] = df['Date of Admission'].dt.month
    df = df.drop(columns=['Date of Admission', 'Discharge Date'])
    
    # Features and target
    X = df.drop(columns=['Test Results'])
    y = df['Test Results']
    
    categorical_features = ['Gender', 'Blood Type', 'Medical Condition', 
                            'Admission Type', 'Insurance Provider', 'Medication']
    
    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)],
        remainder='passthrough'
    )
    
    # Use Gradient Boosting (usually better than RandomForest on this data)
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(n_estimators=200, random_state=42))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training improved model... (this may take 20-40 seconds)")
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    print(f"\n✅ Improved Model Trained!")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Detailed report
    y_pred = model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    joblib.dump(model, "model.pkl")
    print("✅ Model saved as 'model.pkl'")
    
    return model

if __name__ == "__main__":
    train_model()
