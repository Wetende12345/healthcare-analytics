import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

df = pd.read_csv("healthcare_dataset.csv")

# Basic cleaning
df = df.drop(columns=['Name', 'Doctor', 'Hospital'], errors='ignore')  # identifiers not useful for prediction
df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])
df['Discharge Date'] = pd.to_datetime(df['Discharge Date'])
df = df.dropna()  # or handle missing values as needed

# Create table and load data
df.to_sql('patients', engine, if_exists='replace', index=False)
print("✅ Data cleaned and stored in PostgreSQL!")
