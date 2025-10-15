import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def clean_data(df):
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    obj_cols = df.select_dtypes(include='object').columns

    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[obj_cols] = df[obj_cols].fillna(df[obj_cols].mode().iloc[0])

    for col in ['Policy Start Date', 'Customer Feedback']:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    for col in df.select_dtypes(include='object').columns:
        df[col] = LabelEncoder().fit_transform(df[col])

    return df

def preprocess():
    train_df = pd.read_csv('./data/train.csv')
    test_df = pd.read_csv('./data/test.csv')

    train_df = clean_data(train_df)
    test_df = clean_data(test_df)

    X = train_df.drop('Premium Amount', axis=1)
    y = train_df['Premium Amount']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(test_df)

    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    return X_train, X_val, y_train, y_val, X_test_scaled

if __name__ == '__main__':
    X_train, X_val, y_train, y_val, X_test_scaled = preprocess()
    print(f"Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test_scaled.shape}")
