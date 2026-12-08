import pandas as pd
import numpy as np

df = pd.read_csv('data/raw/data.csv')

print('=' * 60)
print('1. ПРОПУСКИ')
print('=' * 60)
missing = df.isnull().sum()
print(missing[missing > 0])
print()

print('=' * 60)
print('2. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ: Price')
print('=' * 60)
print('Descriptive stats:')
print(df['Price'].describe())
print('Min:', df['Price'].min())
print('Max:', df['Price'].max())
print('Unique values:', df['Price'].nunique())
print('Values <= 0:', (df['Price'] <= 0).sum())
print('Values == 1:', (df['Price'] == 1).sum())
print()

print('=' * 60)
print('3. ЧИСЛОВЫЕ ПРИЗНАКИ — describe')
print('=' * 60)
print(df.describe())
