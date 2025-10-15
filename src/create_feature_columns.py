import pandas as pd
import pickle

# Load your training CSV
df = pd.read_csv('./data/train.csv')

# Add 'Premium Amount' column if missing
if 'Premium Amount' not in df.columns:
    df['Premium Amount'] = 0  # or set to appropriate default values

# Extract feature columns (drop your target column)
feature_columns = df.drop('Premium Amount', axis=1).columns.tolist()

# Save the feature columns to a pickle file
with open('./src/feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

print("feature_columns.pkl has been created successfully!")