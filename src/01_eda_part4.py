import pandas as pd
import numpy as np

df = pd.read_csv('data/raw/data.csv')

print('=' * 60)
print('13. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ')
print('=' * 60)
numeric_cols = ['Price', 'Minutes to metro', 'Number of rooms', 'Area',
                'Living area', 'Kitchen area', 'Floor', 'Number of floors']
corr = df[numeric_cols].corr()
print('Correlation with Price:')
print(corr['Price'].sort_values(ascending=False))
print()

print('=' * 60)
print('14. RENOVATION — порядок')
print('=' * 60)
print('Значения:', df['Renovation'].unique())
print()

print('=' * 60)
print('15. ОБЗОР ДАННЫХ — первые 5 строк')
print('=' * 60)
print(df.head())
print()

print('=' * 60)
print('16. ТИПЫ ДАННЫХ')
print('=' * 60)
print(df.dtypes)
print()

print('=' * 60)
print('17. СТАТИСТИКА ПО REGION')
print('=' * 60)
print('Price by Region:')
print(df.groupby('Region')['Price'].describe())
print()

print('=' * 60)
print('18. СТАТИСТИКА ПО NUMBER OF ROOMS')
print('=' * 60)
print('Price by Number of rooms:')
print(df.groupby('Number of rooms')['Price'].describe())
print()

print('=' * 60)
print('19. СТАТИСТИКА ПО APARTMENT TYPE')
print('=' * 60)
print('Price by Apartment type:')
print(df.groupby('Apartment type')['Price'].describe())
